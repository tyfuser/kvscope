# Validating `kvscope tune` and `autotune`

A diagnosis tool is only useful if its diagnoses are right. This page checks that in three ways:

1. **Known bottlenecks.** Configure a server so that its limit is known in advance, and check
   that `tune` names it.
2. **Interventions.** Apply the change `tune` suggests, and check that the max sustainable rate
   goes up.
3. **Measurement accuracy.** Compare `tune`'s latency numbers with vLLM's own benchmark at
   the same load.

Each experiment below is a single run, so treat the numbers as indicative rather than final.
Every finding that changed `kvscope` along the way is listed at the end.

**Setup.** One NVIDIA A800-SXM4-80GB. vLLM 0.32.0 and SGLang 0.5.6.post2 (official Docker
images), Qwen2.5-0.5B-Instruct. Defaults: 512 prompt / 128 output tokens (fixed, no shared
prefixes), SLO TTFT ≤ 2 s and TPOT ≤ 100 ms for 90% of requests, 20 s measured per rate after
3 s of warm-up. Commands and raw JSON reports are kept for every run.

## 1. Known bottlenecks

| # | Engine and configuration | Workload / SLO | Expected | `tune` says | Max sustainable |
|---|---|---|---|---|---|
| E1 | vLLM, `--max-num-seqs 8` | defaults | batch cap | **batch cap**: 8 running, queue grows, KV 0.1% | 23.3 req/s |
| E2 | vLLM, KV cut to 128 blocks (2,048 tokens) | 256 in / 512 out | KV memory | **KV memory**: 82 preemptions, KV 100% | 2.94 req/s |
| E3 | vLLM, defaults | TPOT ≤ 4 ms | decode compute | **decode compute**: TPOT misses with no queue | 49.4 req/s |
| E4 | vLLM, `--max-num-batched-tokens 1024` | 6000 in / 16 out, TTFT ≤ 0.3 s | prefill | **prefill compute**: queue, KV empty, prompt-heavy | 10.1 req/s |
| E5 | SGLang, defaults | defaults | (unknown) | prefill compute (TTFT misses, no queue) | 56.6 req/s |

For E5 there is no ground truth. The interesting part is what the self-checks reported (see
below).

## 2. Interventions: does the suggested change help?

| From | `tune`'s suggestion | Change applied | Max sustainable | Gain |
|---|---|---|---|---|
| E1 (23.3 req/s) | raise `--max-num-seqs` | 8 → 64 | **86.5 req/s** | 3.7× |
| E2 (2.94 req/s) | give the KV cache more memory | 128 → 2,048 blocks | **32.4 req/s** | 11× |

`autotune` does this loop by itself. Starting from `--max-num-seqs 8` (5 trials, 12 s per rate):

| Trial | Change | Max sustainable | Bottleneck | Decision |
|---|---|---|---|---|
| 1 | (starting command) | 23.4 req/s | batch cap | baseline |
| 2 | `--max-num-seqs 16` | 41.0 req/s | batch cap | kept (+75%) |
| 3 | `--max-num-seqs 32` | 63.3 req/s | batch cap | kept (+55%) |
| 4 | `--max-num-seqs 64` | 101.4 req/s | batch cap | kept (+60%) |
| 5 | `--max-num-seqs 128` | 137.6 req/s | prefill compute | kept (+36%) |

That is 5.9× the starting command in five server launches. Each step changed only the flag
behind the bottleneck. The run stopped at the trial limit, with the bottleneck already moved
from the batch cap to compute.

### A 7B model on vLLM defaults

Qwen2.5-7B-Instruct, vLLM 0.32 defaults, 1,024 / 256 tokens (log-normal), TTFT ≤ 1 s,
TPOT ≤ 40 ms. `tune` says **decode compute**: no queue, KV under 10% full, and TPOT is the
first SLO to fail (7.58 req/s sustainable, 20 s per rate).

A first `autotune` run (one measurement per configuration) kept `--max-num-batched-tokens
4096` for "+7%". The same default command had measured 7.58 req/s in `tune` and 8.09 req/s
as the `autotune` baseline, so +7% was inside the run-to-run spread. It also tried
`--max-num-seqs 48` and `40`, which `tune` had suggested for decode-bound servers: both lost
about 10% (7.21 and 7.26 req/s), because a lower cap protects TPOT only by making requests
queue.

Two changes followed. `autotune` re-measures any gain under 25% on fresh servers and keeps
it only if every run of the change beats every run of the incumbent, and decode-bound
servers no longer get a lower batch cap (suggested or tried). The rerun:

| Trial | Change | Runs (req/s) | Decision |
|---|---|---|---|
| 1 | (default command) | 6.63, 8.42 | baseline |
| 2 | `--max-num-batched-tokens 4096` | 6.90, 7.26 | rejected (did not repeat) |

Result: the vLLM defaults are already the best flags for this model and SLO, and `autotune`
says so instead of claiming a gain. The capacity probe repeats within 1% (8.16 / 8.12 req/s
at 256 in flight), but the knee of the open-loop sweep does not: the same server passed
8.12 req/s in one run and failed 6.93 req/s in another. See the open observation below.

## 3. Repeatability

The same experiment, run as independent fresh servers: Qwen2.5-7B-Instruct, vLLM 0.32
defaults, 1,024 / 256 tokens (log-normal), TTFT ≤ 1 s, TPOT ≤ 40 ms, one A800 each.

| Method | Runs | Max sustainable (req/s) | Mean | Spread (CV) | Time per `tune` |
|---|---|---|---|---|---|
| Fixed 20 s windows, 3 s warm-up (0.4.0) | 4 | 7.58, 8.09, 6.63, 8.42 | 7.68 | 10.2% | ~5 min |
| Adaptive windows, no confirmation | 6 | 6.98, 7.19, 6.59, 6.89, 7.29, 8.03 | 7.16 | 6.9% | ~12 min |
| Adaptive windows + confirmation (default) | 3 | 6.98, 7.36, 6.83 | 7.06 | **3.9%** | ~14 min |

An earlier batch of six confirmed runs (CV 2.9%) is withdrawn: the confirmation run re-sent the
prompts of the run it confirmed, so the server's prefix cache served them and the deciding run
was easier than real traffic (TTFT p50 0.07 s for 1,024-token prompts). The three runs above
use fresh prompts for every measurement. Re-measuring ten scenarios without the replay moved
reported capacity by -16% to +79% (C, 4k-token prompts: 2.32 req/s with replay, 1.08–1.42
without); part of that spread is run-to-run noise near a cliff.

Three things changed, and each shows up in the data:

- **The fixed method was biased upward, not just noisy.** Its warm-up (3 s) was shorter than a
  request's lifetime (~9 s), so each window started under-loaded. One fixed run passed 8.12
  req/s with 99% attainment. With the warm-up stretched to two lifetimes, 8.0–8.2 req/s failed
  in 11 of 12 adaptive runs, mostly with 10–40% attainment, and the mean dropped from
  7.7 to 7.1 req/s.
- **The one outlier was a bistable server.** In the run without confirmation, one server
  passed 8.03 req/s in 28 s with ~50 sequences running, while the others ran 100+ sequences
  and failed. The confirmation run catches this case. In the confirmed batch, one server's
  bisection passed 7.56 req/s early (the server collapsed right after the decision; the full
  window had 69%). Its 44 s confirmation failed it (47%), and 6.95 req/s was confirmed
  instead. That run also led to the rule that the full window overrules an early pass.
- **It costs time.** On this 7B workload a `tune` now takes ~14 min instead of ~5. Easy rates
  still finish in 15–25 s, but each rate near capacity runs 50–90 s, plus a warm-up of two
  request lifetimes. `--duration` restores fixed windows when speed matters more than
  precision. `--quick` caps each rate at 30 s.

## 4. Measurement accuracy vs. `vllm bench serve`

Same server (`--max-num-seqs 64`), same open-loop Poisson rates, same lengths. The server
reported exactly 512 prompt tokens per request for both tools.

| Rate | Metric | `kvscope tune` | `vllm bench serve` |
|---|---|---|---|
| 40 req/s | TTFT p90 | 70 ms | 63 ms |
| 40 req/s | TPOT p90 | 3.5 ms | 3.7 ms |
| 70 req/s | TTFT p90 | 80 ms | 73 ms |
| 70 req/s | TPOT p90 | 4.6 ms | 4.9 ms |

TPOT agrees within 6%. TTFT is about 7 ms higher with `kvscope`, consistently. That is
expected: `kvscope` measures from the *scheduled* arrival, so the client's own dispatch delay
counts against the server, and it uses a Python client. The difference is constant rather than
load-dependent, and small next to SLOs in the hundreds of milliseconds. If your TTFT target is
under ~50 ms, keep it in mind.

## What the experiments changed in `kvscope`

Running against real servers found five problems the unit tests had not. All are fixed and
covered by tests:

1. **Short windows overstate capacity.** Just above capacity, an open-loop queue grows for a
   while before latency breaks. At 24.3 req/s in E1, attainment was still 100% over the
   window, but the queue had grown by 27 requests and TTFT had risen 3.7× from start to end.
   `tune` now rejects rates whose queue keeps growing (the steady-state check).
2. **Long prompts looked like a batch cap.** In E4, running stayed at 4 of a 1,024 cap
   because each 6,000-token prompt needs several prefill steps. The first version said "raise
   `--max-num-seqs`", which would have changed nothing. Queueing with prompt-heavy requests is
   now attributed to prefill, and `autotune` also refuses a batch-cap move when running is far
   below the configured cap.
3. **The capacity probe can stop early.** On SGLang the closed-loop probe plateaued at 64,
   while open-loop arrivals sustained more. `tune` now keeps raising the rate while every rate
   passes.
4. **The client ran out of file descriptors** at ~600 requests in flight, which showed up as
   failed requests. `tune` now raises its own descriptor limit.
5. **Non-monotonic attainment.** SGLang failed at 68.75 req/s (45%) but passed at 80.88 (98%).
   A pass above a failure no longer counts as capacity, and the report says so.

## Open observations

- **SGLang and Little's law.** At high load the client counts ~2× more requests in flight than
  SGLang's `num_running_reqs + num_queue_reqs` (224 vs. 111). vLLM agrees within 10% in every
  run. This fits requests waiting in SGLang's tokenizer / HTTP layer, outside the scheduler, or
  gauges that update every few decode steps. `tune` flags it instead of hiding it. Until it is
  understood, SGLang attributions at very high load carry that caveat.
- **Rates within ~5% of capacity stay uncertain.** Some rates are still undecided after 90 s
  (attainment 88–93% against a 90% target). This reflects the server rather than the method:
  attainment there really is close to the target. The confirmation step keeps those rates out
  of the reported number, but a finer answer would need many minutes per rate.
