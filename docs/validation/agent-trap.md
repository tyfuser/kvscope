# The surge-recovery test (`kvscope agent`), first on a fake engine (2026-12-14)

Agent sessions resend their whole context each turn; prefix caching makes a turn cost only
its new tokens while the session stays cached. Three 2026 papers report that this makes
serving metastable: a finite surge can leave the engine thrashing well below its steady
overload point (Lu et al., arXiv 2611.02543; arXiv 2611.13412; arXiv 2611.08902). Load
tests with independent Poisson requests cannot show it. `kvscope agent` runs sessions at a
steady rate, a surge, and the steady rate again, and compares the end with the start.

## On the fake engine

`tests/fake_engine.py` with an LRU prefix cache of 16-word blocks, 0.4 ms prefill per
missed token, batch cap 4. Sessions: 160-token shared prefix, +96 tokens and 16 out per
turn, ~12 turns, 0.5 s between turns; 1 session/s, x3 for 8 s; SLO TTFT 0.5 s.
Reproduce with `docs/validation/trap_demo.py`.

| run | before: SLO met / prefix hits | last half after the surge | verdict |
|---|---|---|---|
| 600 blocks, surge x3 | 100% / 90% | 1% / 16%, p90 TTFT 2.4 s | **trapped** |
| 600 blocks, no surge (control) | 100% / 90% | 99% / 89% | recovered |
| 3000 blocks, surge x3 (control) | 100% / 93% | 100% / 93% | recovered |

Same load before and after; the only difference between the first two rows is 8 seconds of
x3 sessions. With five times the cache the same surge does no lasting harm. This is the
mechanism, in a toy: it shows that the test and the live detector work, not that a real
vLLM server traps. That needs a GPU run (queued: Qwen2.5-1.5B on an A800 with a small KV
cache, the same three rows).

## Live detection

The dashboard now flags the signature while it happens: the prefix hit rate fell below half
of its level in the last five minutes and stayed there for 30 s, while KV usage is at least
90% and requests wait. A brief dip that recovers, or a falling hit rate with room in the
cache (new traffic, not thrashing), is not flagged.
