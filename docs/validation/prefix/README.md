# Prefix caching in the twin (pre-registered, written 2026-12-15 before any measurement)

Production traffic shares prompt prefixes: system prompts, few-shot blocks, the earlier turns
of a chat. vLLM's prefix cache skips their prefill and stores their KV once. A capacity model
that ignores this under-predicts such traffic badly. As far as I know, no public simulator of
vLLM models it.

**What the twin now does** (`simulate`, vLLM v1's design). A prompt's leading units are
looked up by content: Mooncake `hash_ids`, or the synthetic `--prefix-len/--prefix-groups`
prefixes.
- **Hits** skip prefill. vLLM always recomputes the last prompt token, and so does the twin.
  Hits share their KV blocks by reference.
- **Cache entries** with no references go back to the free pool but stay cached. They are
  evicted least recently used first when blocks run short.
- **A finished prefill** hands its prompt's units to the cache.

Non-prefix workloads are unchanged, bit for bit (fingerprint 2bb4593abf12be22).

**Load side.** `kvscope tune`, `validate run` and the others send prompts that begin with one
of `prefix_groups` fixed texts of `prefix_len` tokens, followed by the request's own text.
They are counted in `input_len`.

**Calibrations.** Llama-3-8B on A800, made today with the context-cost fix:
[l3cal1-3](.), copied from `docs/validation/profile/recal`. Server: vLLM 0.32 defaults, with
the prefix cache on.

**Scenarios and predictions** ([plan.json](plan.json), predictions sha256 e2f77f9ef5ac):

| key | workload | SLO TTFT / TPOT | twin [80% interval] | twin without prefix caching |
|---|---|---|---|---|
| P1 | 2048 / 128 fixed, 1536-token prefix, 4 of them | 1 s / 50 ms | 8.91 [7.64-10.40] | 3.86 |
| P2 | 1024 / 256 lognormal, 512-token prefix, 1 | 1 s / 40 ms | 7.56 [6.48-8.82] | 5.78 |
| P3 | 4096 / 256 fixed, 3072-token prefix, 16 of them | 2 s / 60 ms | 3.27 [2.80-3.82] | 1.71 |
| P4 | 768 / 96 fixed, 256-token prefix, 64 of them | 0.4 s / 30 ms | 11.42 [9.78-13.32] | 8.40 |

The last column comes from [plan_naive.json](plan_naive.json): the same twin, told the
prompts share nothing. That is what a prefix-blind model predicts.

**Truth.** `kvscope validate run plan.json`, seed 1 (one seed, for GPU time), one scenario
per GPU. The truth is the midpoint between the highest passing and the lowest failing rate.

**Criteria, fixed now:**
- **H1.** The MAE over P1-P4 is at most 12%.
- **H2.** On every scenario the prefix-aware twin is closer to the truth than the
  prefix-blind one.
- **H3.** At least 3 of the 4 truths fall inside the 80% interval.

## Result (2026-12-15, scored against the criteria above)

Llama-3-8B, TP=1, truths from `runs/`, 1 seed per scenario.

| scenario | truth | prefix-aware twin | prefix-blind twin |
|---|---|---|---|
| P1 | 10.42 | 8.91 (−14.5%) ✗ | 3.86 (−62.9%) |
| P2 | 7.50 | 7.56 (+0.8%) | 5.78 (−22.9%) |
| P3 | 4.18 | 3.27 (−21.7%) ✗ | 1.71 (−59.0%) |
| P4 | 12.09 | 11.42 (−5.6%) | 8.40 (−30.5%) |
| **MAE** | | **10.6%** | 43.8% |

✗ = outside the 80% interval.

- **H1 passes**: MAE 10.6% (≤ 12%).
- **H2 passes**: the prefix-aware twin is closer on all 4 scenarios; it cuts the error by
  a factor of four.
- **H3 fails**: 2 of 4 truths inside the interval. Both misses are under-predictions on
  the scenarios with the longest shared prefix relative to the prompt (P1, P3): the likely
  cause, not yet tested, is that the twin still charges per-step context cost for cached
  prefix tokens that the server's attention reads more cheaply.

**What changes.** Prefix-aware simulation stays on (H1, H2). The interval for workloads with
a shared prefix is reported as not yet calibrated until a follow-up passes.
