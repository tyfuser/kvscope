"""../mixtax/crossover.py with Gemma-3-1B's attention: 4 query heads, 1 KV head, head dim 256.
22 of its 26 layers use a 512-token sliding window, 4 do not.
Usage: python3 gemma.py OUT"""

import json
import sys

import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func

H, HK, D, BS, TOT = 4, 1, 256, 16, 4096
WIN = (-1, -1)
dev, res = "cuda", []


def ms(f):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    f()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)


def case(ctx, share, reps=11):
    B = round(TOT * share)
    P = TOT - B
    lens = [1] * B + ([P] if P else [])
    klen = [ctx] * B + ([P] if P else [])
    nb = [(x + BS - 1) // BS for x in klen]
    perm = torch.randperm(sum(nb), device=dev).int()
    k = torch.randn(sum(nb), BS, HK, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.zeros(len(lens), max(nb), dtype=torch.int32, device=dev)
    c = (ctx + BS - 1) // BS
    if B:
        table[:B, :c] = perm[: B * c].view(B, c)
    if P:
        table[B, : nb[-1]] = perm[B * c :]
    q = torch.randn(TOT, H, D, device=dev, dtype=torch.bfloat16)
    cu = torch.tensor([0] + lens, device=dev).cumsum(0).int()
    used = torch.tensor(klen, device=dev).int()

    def fa(a, b, t0, t1, qmax, kmax):
        qq, cc, u, t, o = q[t0:t1], cu[a : b + 1] - cu[a], used[a:b], table[a:b], torch.empty_like(q[t0:t1])
        return lambda: flash_attn_varlen_func(
            q=qq, k=k, v=v, max_seqlen_q=qmax, cu_seqlens_q=cc, max_seqlen_k=kmax, seqused_k=u,
            causal=True, window_size=WIN, block_table=t, fa_version=2, out=o)  # fmt: skip

    n, kmax = len(lens), max(klen)
    one = fa(0, n, 0, TOT, max(lens), kmax)
    two = one
    if B and P:
        d, p = fa(0, B, 0, B, 1, kmax), fa(B, n, B, TOT, P, kmax)
        two = lambda: (d(), p())  # noqa: E731
    for f in (one, two):
        ms(f), ms(f)
    t = [(ms(one), ms(two)) for _ in range(reps)]
    return [sorted(x)[reps // 2] for x in zip(*t)]


for WIN in ((511, 0), (-1, -1)):
    for ctx in (512, 2048):
        base = case(ctx, 1.0)[0]
        for share in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            a, b = case(ctx, share)
            res.append({"window": WIN[0], "ctx": ctx, "decode_share": share, "one_call_ms": a,
                        "split_ms": b, "pure_decode_ms": base})  # fmt: skip
            print({k: round(x, 3) for k, x in res[-1].items()}, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
