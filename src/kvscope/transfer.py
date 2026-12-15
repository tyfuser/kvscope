"""Carry a twin calibrated for one model on one GPU over to another model or GPU (roofline ratios).

A calibration measures one model on one GPU. To answer "what about the 14B?" or "what about
an H100?" without one, this rescales each part of the calibrated step time by how its
roofline bound changes, and keeps what does not depend on the model or the GPU:
- decode, weights part: max(weight bytes / bandwidth, 2 x compute params x batch / FLOP/s);
- decode, fixed part (launches, sampling, scheduling): kept, estimated as the calibrated
  batch-1 step minus its weight read at 88% of peak bandwidth (the fit across Qwen2.5-0.5B,
  1.5B, 7B and Llama-3-8B calibrations on an A800);
- context cost per cached token: KV bytes per token / bandwidth;
- prefill: compute params / FLOP/s, and attention by layers x query width / FLOP/s;
- KV cache size: what the calibrated server had for weights plus KV, minus the new weights,
  plus any difference in GPU memory;
- API-server and CPU costs: kept (same host and engine).
Ratios cancel most of each GPU's real efficiency, so a nearby source (similar size, same GPU)
transfers best. A different GPU is the least certain case: its numbers are datasheet peaks.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

# Dense BF16 tensor TFLOP/s, HBM TB/s, memory GB, from vendor datasheets. Only the A800 has
# been checked against measurements in this repository.
GPUS: Dict[str, Tuple[float, float, float]] = {
    "A800": (312.0, 2.039, 80.0),
    "A100": (312.0, 2.039, 80.0),  # 80 GB SXM
    "A100-40G": (312.0, 1.555, 40.0),
    "H100": (989.0, 3.35, 80.0),  # SXM
    "H800": (989.0, 3.35, 80.0),
    "H100-PCIE": (756.0, 2.0, 80.0),
    "H200": (989.0, 4.8, 141.0),
    "H20": (148.0, 4.0, 96.0),
    "L40S": (362.0, 0.864, 48.0),
    "A10": (125.0, 0.6, 24.0),
    "B200": (2250.0, 8.0, 180.0),
}
BW_EFFICIENCY = 0.88  # decode weight reads, A800 fit (see module docstring)
_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "float8": 1, "fp8": 1, "int8": 1}


@dataclass
class ModelShape:
    name: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    tied: bool
    dtype_bytes: int = 2
    experts: int = 0  # MoE: total experts
    experts_active: int = 0  # experts per token

    @classmethod
    def from_config(cls, path: str) -> "ModelShape":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d = d.get("text_config", d)  # multimodal wrappers
        h, heads = int(d["hidden_size"]), int(d["num_attention_heads"])
        hd = int(d.get("head_dim") or h // heads)
        dt = str(d.get("torch_dtype") or d.get("dtype") or "bfloat16").replace("torch.", "")
        return cls(
            name=Path(path).parent.name if Path(path).name == "config.json" else Path(path).stem,
            layers=int(d["num_hidden_layers"]),
            hidden=h,
            heads=heads,
            kv_heads=int(d.get("num_key_value_heads") or heads),
            head_dim=hd,
            intermediate=int(d.get("moe_intermediate_size") or d["intermediate_size"]),
            vocab=int(d["vocab_size"]),
            tied=bool(d.get("tie_word_embeddings", False)),
            dtype_bytes=_DTYPE_BYTES.get(dt, 2),
            experts=int(d.get("num_experts") or d.get("num_local_experts") or d.get("n_routed_experts") or 0),
            experts_active=int(d.get("num_experts_per_tok") or 0),
        )

    def _layer(self, active: bool) -> float:
        attn = self.hidden * (self.heads + 2 * self.kv_heads) * self.head_dim + self.heads * self.head_dim * self.hidden
        n = (self.experts_active if active else self.experts) if self.experts else 1
        return attn + 3 * self.hidden * self.intermediate * n

    @property
    def params(self) -> float:  # all weights, embeddings included
        emb = self.vocab * self.hidden * (1 if self.tied else 2)
        return self.layers * self._layer(False) + emb

    @property
    def compute_params(self) -> float:  # multiplied per token: active layers and the LM head
        return self.layers * self._layer(True) + self.vocab * self.hidden

    @property
    def weight_bytes(self) -> float:
        return self.params * self.dtype_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        return 2.0 * self.layers * self.kv_heads * self.head_dim * self.dtype_bytes

    @property
    def attn_width(self) -> float:  # attention FLOPs per (token x context token) / 4
        return float(self.layers * self.heads * self.head_dim)


def gpu(name_or_spec: str) -> Tuple[float, float, float]:
    """A name from GPUS, or 'TFLOPS,TB/s,GB' for any other GPU."""
    key = name_or_spec.strip().upper()
    for k, v in GPUS.items():
        if k.upper() == key:
            return v
    parts = name_or_spec.split(",")
    if len(parts) == 3:
        return float(parts[0]), float(parts[1]), float(parts[2])
    raise ValueError(f"unknown GPU {name_or_spec!r}: one of {', '.join(GPUS)}, or 'TFLOPS,TB/s,GB'")


def _roof(m: ModelShape, g: Tuple[float, float, float], b: float) -> float:
    flops, bw, _mem = g
    return max(m.weight_bytes / (bw * 1e12), 2.0 * m.compute_params * b / (flops * 1e12))


def transfer(model, src: ModelShape, dst: ModelShape, src_gpu: str = "A800", dst_gpu: Optional[str] = None,
             mem_util: float = 0.9):  # fmt: skip
    """A TwinModel for `dst` on `dst_gpu`, from one calibrated for `src` on `src_gpu`."""
    gs, gd = gpu(src_gpu), gpu(dst_gpu or src_gpu)
    t = model.decode_table
    fixed = max(0.0, min(s for _b, s in t) - src.weight_bytes / (BW_EFFICIENCY * gs[1] * 1e12))

    def step(b: float, s: float) -> float:
        return fixed + max(0.0, s - fixed) * _roof(dst, gd, b) / _roof(src, gs, b)

    table = [(b, step(b, s)) for b, s in t]
    tail = model.decode_tail
    if tail[1] > 0:
        b_last = t[-1][0]
        r = _roof(dst, gd, b_last) / _roof(src, gs, b_last)
        tail = (fixed + (tail[0] - fixed) * r, tail[1] * r)
    kv = (dst.kv_bytes_per_token / gd[1]) / (src.kv_bytes_per_token / gs[1])
    pf = (dst.compute_params / gd[0]) / (src.compute_params / gs[0])
    at = (dst.attn_width / gd[0]) / (src.attn_width / gs[0])
    budget = model.kv_tokens * src.kv_bytes_per_token + src.weight_bytes + (gd[2] - gs[2]) * 1e9 * mem_util
    kv_tokens = (budget - dst.weight_bytes) / dst.kv_bytes_per_token
    if kv_tokens < 4096:
        raise ValueError(
            f"{dst.name} ({dst.weight_bytes / 1e9:.1f} GB of weights) leaves no room for a KV cache on "
            f"{dst_gpu or src_gpu} with one GPU per server"
        )
    return dataclasses.replace(
        model,
        decode_table=table,
        decode_tail=tail,
        ctx_cost=model.ctx_cost * kv,
        ctx_cost_table=[(b, c * kv) for b, c in model.ctx_cost_table],
        ctx_mixed=model.ctx_mixed * kv,
        prefill_cost=model.prefill_cost * pf,
        prefill_table=[(n, s * pf) for n, s in model.prefill_table],
        attn_cost=model.attn_cost * at,
        kv_tokens=kv_tokens,
    )
