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

# Dense BF16 tensor TFLOP/s, memory TB/s, memory GB, from vendor datasheets. Checked against
# measurements in this repository: A800 and RTX 5090 (docs/validation/rtx5090).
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
    # Dense BF16 tensor rate with FP32 accumulate (what PyTorch matmuls use), from the RTX
    # Blackwell architecture whitepaper, appendix A. (Until 2026-12-16 these two held the
    # non-tensor FP32 rate, half of it; the RTX 5090 round showed the error.)
    "RTX5090": (209.5, 1.792, 32.0),
    "RTX4090": (165.2, 1.008, 24.0),
    # Workstation cards: FP32 accumulate runs at the full rate. RTX PRO 5000 Blackwell: 2064
    # FP4 AI TOPS (sparse) / 8, as for the RTX PRO 6000 in the RTX Blackwell PRO whitepaper;
    # 1.344 TB/s (384-bit, 28 Gbps). RTX 5880 Ada: 1108.4 FP8 TFLOPS (sparse) / 4; 960 GB/s.
    "RTXPRO5000": (258.0, 1.344, 72.0),
    "RTX5880ADA": (277.1, 0.96, 48.0),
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
    kv_dtype_bytes: int = 0  # 0 = same as the weights; 1 = an fp8 KV cache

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
        return 2.0 * self.layers * self.kv_heads * self.head_dim * (self.kv_dtype_bytes or self.dtype_bytes)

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


@dataclass
class Link:
    """Tensor-parallel cost per decode or prefill step, beyond splitting the work.

    vLLM all-reduces each layer's output twice (after attention and after the MLP), and its
    multiprocess executor hands every step to the workers:
        step overhead = tau + 2 x layers x (alpha + tokens x hidden x 2 bytes x 2(tp-1)/tp / busbw)
    Fitted from two calibrations of one model, TP=1 and TP=N (`fit_link`); the defaults are
    placeholders until fitted.
    """

    alpha: float = 10e-6  # s per all-reduce (latency)
    busbw: float = 150e9  # bytes/s per GPU (bandwidth part)
    tau: float = 0.3e-3  # s per step (executor broadcast, extra launches)
    fitted: bool = False

    def step(self, m: ModelShape, tp: int, tokens: float) -> float:
        if tp <= 1:
            return 0.0
        per_ar = self.alpha + tokens * m.hidden * 2.0 * 2.0 * (tp - 1) / tp / self.busbw
        return self.tau + 2.0 * m.layers * per_ar

    def per_token(self, m: ModelShape, tp: int) -> float:  # bandwidth part only, for prefill
        if tp <= 1:
            return 0.0
        return 2.0 * m.layers * m.hidden * 2.0 * 2.0 * (tp - 1) / tp / self.busbw


LINKS: Dict[str, Link] = {
    "default": Link(),
    # Fitted on 8x A800 SXM (NVLink), vLLM 0.32, from Llama-3-8B TP=1 and TP=2 calibrations
    # (docs/validation/tp/link_a800.json).
    "A800": Link(alpha=6.32e-6, busbw=40.09e9, tau=8.44e-5, fitted=True),
}


def default_link(gpu_name: Optional[str]) -> Link:
    """The measured link for this GPU if there is one, else the placeholder."""
    return LINKS.get((gpu_name or "").upper(), LINKS["default"])


def _per_gpu(m: ModelShape, tp: int) -> Tuple[float, float, float, float]:
    """(weight bytes, compute params, KV bytes per token, attention width) on one GPU of tp."""
    kv_heads_here = -(-m.kv_heads // tp)  # ceil: vLLM replicates KV heads when tp > kv_heads
    kvb = m.kv_bytes_per_token * kv_heads_here / m.kv_heads
    return m.weight_bytes / tp, m.compute_params / tp, kvb, m.attn_width / tp


def _roof(m: ModelShape, g: Tuple[float, float, float], b: float, tp: int = 1) -> float:
    flops, bw, _mem = g
    w, pc, _kv, _at = _per_gpu(m, tp)
    return max(w / (bw * 1e12), 2.0 * pc * b / (flops * 1e12))


def transfer(model, src: ModelShape, dst: ModelShape, src_gpu: str = "A800", dst_gpu: Optional[str] = None,
             mem_util: float = 0.9, src_tp: int = 1, dst_tp: int = 1, link: Optional[Link] = None):  # fmt: skip
    """A TwinModel for `dst` on `dst_gpu` x `dst_tp`, from one calibrated for `src` on `src_gpu` x `src_tp`."""
    gs, gd = gpu(src_gpu), gpu(dst_gpu or src_gpu)
    lk = link or default_link(dst_gpu or src_gpu)
    ws, _pcs, kvs, ats = _per_gpu(src, src_tp)
    wd, _pcd, kvd, atd = _per_gpu(dst, dst_tp)
    kv = (kvd / gd[1]) / (kvs / gs[1])

    # The measured steps also read each sequence's own context (TwinModel.ctx_ref): that part
    # scales with KV bytes, not with the weight roofline.
    def own_ctx(b: float) -> float:
        cc = model.ctx_cost_at(b) if model.ctx_cost_table else model.ctx_cost
        return cc * b * model.ref_ctx(b)

    t = [(b, s - own_ctx(b)) for b, s in model.decode_table]
    b0 = min(b for b, _s in t)
    fixed = max(0.0, min(s for _b, s in t) - lk.step(src, src_tp, b0) - ws / (BW_EFFICIENCY * gs[1] * 1e12))

    def step(b: float, s: float) -> float:
        core = max(0.0, s - fixed - lk.step(src, src_tp, b))
        return fixed + core * _roof(dst, gd, b, dst_tp) / _roof(src, gs, b, src_tp) + lk.step(dst, dst_tp, b)

    table = [(b, step(b, s) + own_ctx(b) * kv) for b, s in t]
    tail = model.decode_tail
    if tail[1] > 0:
        b_last = t[-1][0]
        r = _roof(dst, gd, b_last, dst_tp) / _roof(src, gs, b_last, src_tp)
        tail = (fixed + (tail[0] - fixed) * r, tail[1] * r)  # comm grows ~linearly; folded into the ratio
    pf = (dst.compute_params / dst_tp / gd[0]) / (src.compute_params / src_tp / gs[0])
    at = (atd / gd[0]) / (ats / gs[0])
    dcomm = lk.per_token(dst, dst_tp) - lk.per_token(src, src_tp) * pf
    budget = model.kv_tokens * kvs + ws + (gd[2] - gs[2]) * 1e9 * mem_util
    kv_tokens = (budget - wd) / kvd
    if kv_tokens < 4096:
        raise ValueError(
            f"{dst.name} ({dst.weight_bytes / 1e9:.1f} GB of weights) leaves no room for a KV cache on "
            f"{dst_gpu or src_gpu} x {dst_tp}"
        )
    return dataclasses.replace(
        model,
        decode_table=table,
        decode_tail=tail,
        ctx_cost=model.ctx_cost * kv,
        ctx_cost_table=[(b, c * kv) for b, c in model.ctx_cost_table],
        ctx_mixed=model.ctx_mixed * kv,
        prefill_cost=max(0.0, model.prefill_cost * pf + dcomm),
        prefill_table=[(n, max(0.0, s * pf + n * dcomm)) for n, s in model.prefill_table],
        attn_cost=model.attn_cost * at,
        kv_tokens=kv_tokens,
    )


def fit_link(tp1, tpn, shape: ModelShape, tp: int, gpu_name: str = "A800",
             comm_small_batch: Optional[float] = None) -> Link:  # fmt: skip
    """Fit a Link from two calibrations of one model on one GPU type: TP=1 (`tp1`) and TP=`tp` (`tpn`).

    The TP=1 decode table, split by the roofline, says what a TP=`tp` step would take without
    communication; what the TP=`tp` table measures beyond that is fitted as a line in batch,
    intercept + slope x batch. The slope gives the bus bandwidth. The intercept is per-step
    overhead plus 2 x layers all-reduce latencies, which decode timings alone cannot tell
    apart; `comm_small_batch` (s per step of all-reduce kernels at batch 1, from `kvscope
    profile` on the TP server) splits it. Without it, all of the intercept is per-step.
    """
    nolink = Link(alpha=0.0, busbw=1e30, tau=0.0)
    split = transfer(tp1, shape, shape, gpu_name, gpu_name, src_tp=1, dst_tp=tp, link=nolink)
    xs = [b for b, _s in tpn.decode_table]
    ys = [s - split.decode(b) for b, s in tpn.decode_table]
    if len(xs) < 2:
        raise ValueError("need decode tables with at least two batch sizes")
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    icpt = max(0.0, my - slope * mx)
    per_tok = 2.0 * shape.layers * shape.hidden * 2.0 * 2.0 * (tp - 1) / tp
    busbw = per_tok / slope if slope > 0 else 1e30
    alpha = 0.0
    if comm_small_batch is not None:
        alpha = min(icpt, comm_small_batch) / (2.0 * shape.layers)
    return Link(alpha=alpha, busbw=busbw, tau=icpt - 2.0 * shape.layers * alpha, fitted=True)


def levers(shape: ModelShape, gpu_name: str, gpus=("H100", "H200", "H20", "L40S")):
    """(label, target shape, target GPU, note) for each optimisation the roofline can price.

    fp8 weights here means weight-only fp8 (W8A16, Marlin on Ampere): half the bytes to read,
    the same math. On Hopper and later, fp8 also doubles tensor-core FLOP/s, which this
    leaves out, so it under-states the gain there for compute-bound prefill.
    """
    out = []
    if shape.dtype_bytes > 1:
        w8 = dataclasses.replace(shape, dtype_bytes=1, kv_dtype_bytes=shape.kv_dtype_bytes or shape.dtype_bytes)
        out.append(("fp8 weights (--quantization fp8)", w8, gpu_name, "weight reads halved, KV cache grows"))
    if (shape.kv_dtype_bytes or shape.dtype_bytes) > 1:
        kv8 = dataclasses.replace(shape, kv_dtype_bytes=1)
        out.append(("fp8 KV cache (--kv-cache-dtype fp8)", kv8, gpu_name, "KV reads halved, twice the tokens fit"))
        if shape.dtype_bytes > 1:
            both = dataclasses.replace(shape, dtype_bytes=1, kv_dtype_bytes=1)
            out.append(("fp8 weights + fp8 KV cache", both, gpu_name, ""))
    for g in gpus:
        if g.upper() != gpu_name.upper() and gpu(g) != gpu(gpu_name):
            out.append((f"move to {g}", shape, g, "datasheet peaks; host CPU assumed the same"))
    return out
