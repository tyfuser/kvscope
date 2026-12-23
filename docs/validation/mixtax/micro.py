"""FA2 kernel time: all-decode call, mixed call, and the mixed batch split in two calls.
Paged KV, block 16, one layer, context 730. Usage: python3 micro.py OUT"""

import json
import sys

import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func

D, BS, CTX = 128, 16, 730
dev = "cuda"


def run(B, H, HK, q_len, P=2, reps=15):
    n = B + P
    nb = (CTX + BS - 1) // BS + 1
    torch.manual_seed(0)
    k = torch.randn(n * nb, BS, HK, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.randperm(n * nb, device=dev).int().view(n, nb)
    lens = [1] * B + [q_len] * P
    q = torch.randn(sum(lens), H, D, device=dev, dtype=torch.bfloat16)
    cu = torch.tensor([0] + lens, device=dev).cumsum(0).int()
    used = torch.tensor([CTX] * B + [q_len] * P, device=dev).int()

    def fa(a, b, qmax):
        qs = slice(int(cu[a]), int(cu[b]))
        c, u, t = cu[a : b + 1] - cu[a], used[a:b], table[a:b]
        out = torch.empty_like(q[qs])
        return lambda: flash_attn_varlen_func(
            q=q[qs], k=k, v=v, max_seqlen_q=qmax, cu_seqlens_q=c, max_seqlen_k=CTX, seqused_k=u,
            causal=True, block_table=t, fa_version=2, out=out)  # fmt: skip

    dec, pre, mix = fa(0, B, 1), fa(B, n, q_len), fa(0, n, q_len)
    arms = {"decode": dec, "mixed": mix, "split": lambda: (dec(), pre())}

    def ms(f):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        f()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e)

    for f in arms.values():
        ms(f), ms(f)
    t = {a: [] for a in arms}
    for _ in range(reps):  # interleaved
        for a, f in arms.items():
            t[a].append(ms(f))
    med = {a: sorted(x)[len(x) // 2] for a, x in t.items()}
    m, (d, p) = mix(), (dec(), pre())
    m = m[0] if isinstance(m, tuple) else m
    s = torch.cat([x[0] if isinstance(x, tuple) else x for x in (d, p)])
    return med | {"max_abs_diff": float((m.float() - s.float()).abs().max()), "max_abs": float(s.float().abs().max())}


res = []
SHAPES = {"q15": (12, 2, 28), "q7": (28, 4, 28), "l3": (32, 8, 32)}
cases = [(m, h, hk, L, b, q) for m, (h, hk, L) in SHAPES.items() for b in (128, 256, 512) for q in (62, 286)]
cases += [(f"2kv_{h}q", h, 2, 28, 512, 62) for h in (2, 4, 8, 12)]  # same KV bytes, more query heads
for name, h, hk, L, b, q in cases:
    r = {"shape": name, "heads": h, "kv_heads": hk, "layers": L, "batch": b, "q_len": q, **run(b, h, hk, q)}
    r["tax_ms_all_layers"] = L * (r["mixed"] - r["split"])
    r["removed"] = (r["mixed"] - r["split"]) / max(1e-9, r["mixed"] - r["decode"])
    res.append(r)
    print({k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()}, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
