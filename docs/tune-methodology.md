# How `kvscope tune` measures a server

`kvscope tune` answers two questions about a running vLLM or SGLang server:

1. **How much load does it sustain while meeting your latency targets?**
2. **What stops it from sustaining more, and which flag moves that limit?**

This page describes the method and why each step is there. Every number in the report can be
traced back to one of these steps, and the full measurements are in the `--out` JSON.

## Definitions

| Term | Meaning |
|---|---|
| TTFT | Time to first token, measured from the request's **scheduled** arrival (see below). |
| TPOT | Mean time per output token after the first: `(latency - TTFT) / (output_tokens - 1)`. |
| SLO | A request meets the SLO when `TTFT <= --slo-ttft` **and** `TPOT <= --slo-tpot` (defaults 2 s and 100 ms). |
| Attainment | Share of arriving requests that met the SLO. Failed requests count as misses. |
| Goodput | Offered rate × attainment: SLO-meeting requests per second. |
| Max sustainable rate | Highest tested rate with attainment ≥ `--target` (default 90%) **and** a steady-state queue. |

The SLO and goodput definitions follow DistServe (Zhong et al., OSDI 2024). Two latency SLOs
matter because prefill-heavy limits show up in TTFT and decode-heavy limits in TPOT, and the
attribution step uses which one failed.

## Step 1: capacity probe (closed loop)

The probe keeps exactly `c` requests in flight for `c = 1, 2, 4, …` and records request
throughput, latency and the scheduler state at each level. It stops when throughput has not
grown by 5% for two levels in a row, or when more than half the requests fail.

The probe gives:

- **The peak request rate** `X_max`, which sets the rates for step 2.
- **A concurrency recommendation** for closed-loop clients (agents, batch jobs): the
  highest-throughput level whose median TTFT and TPOT meet the SLO.

A closed loop alone cannot tell you the sustainable *arrival rate*. When the server slows down,
a closed-loop client slows down with it and sends less, so latency looks better than real
traffic would see. That is why step 2 exists.

## Step 2: goodput sweep (open loop, Poisson arrivals)

For each rate `λ` (by default `{0.3, 0.5, 0.7, 0.85, 1.0, 1.15} × X_max`) the client draws
Poisson arrival times from a seeded generator, independent of how the server responds, and
dispatches each request at its scheduled time, whether or not earlier requests have finished.
How long each rate runs is decided by the adaptive rule below (or fixed with `--duration`).

- **Latency is measured from the scheduled arrival time.** If the client falls behind, the
  delay is charged to the request rather than hidden. This avoids *coordinated omission*:
  measuring only the requests a struggling system let you send.
- **Warm-up exclusion.** Requests that arrive during the warm-up are sent but not measured,
  so the window starts with a loaded server rather than an empty one. In an open loop the
  number of requests in flight takes about one request lifetime to reach its steady value
  (Little's law), so the warm-up is `max(--warmup, 2 × median request latency)`, capped at
  twice the lifetime of a request that just meets both SLOs. A fixed 3 s warm-up was too short
  for Qwen2.5-7B, whose requests live about 9 s: the start of every window was under-loaded,
  which biased results toward passing.
- **Drain.** Every request that arrives in the measured window is waited for, including ones
  that finish after the window ends. Dropping slow late requests would bias the tail.
- **Client cap.** If more than 2048 requests are in flight, new arrivals are dropped and
  counted. The report flags any rate where this happened as a lower bound.
- **No shared prefixes.** Synthetic prompts start with random numbers, so the prefix cache
  cannot make the server look faster than it is for your traffic. Use `--dataset` to measure
  with your real prompts, shared prefixes included.
- **Fixed output length.** Requests set `ignore_eos`, so every rate generates the same amount
  of work. If the engine rejects the field, `tune` falls back to natural stops and continues.

### Adaptive windows (default)

A fixed window is too long far from capacity, where the answer is obvious after a few
seconds, and too short near it, where it matters. Four 20 s runs of the same 7B server gave
max sustainable rates from 6.6 to 8.4 req/s. `tune` therefore decides each rate sequentially:

1. **Batch means.** Requests that overlap in time share decode batches, so their SLO outcomes
   are correlated, and an interval that treats them as independent (such as a bootstrap over
   requests) is too narrow. Arrivals are grouped into blocks of `max(2 s, median latency)`.
   Each block counts as one observation. Attainment is the pooled ratio; its standard error is
   the ratio estimator's, computed from the spread of the block means, with a Student-t
   critical value. This is the batch-means method from simulation output analysis.
2. **Settled prefix only.** While a rate runs, only arrivals whose outcome is known are used:
   finished requests, and requests still running after `TTFT_SLO + TPOT_SLO × (n − 1)`, which
   can no longer meet both SLOs. The prefix stops at the first undecided request, so slow
   requests are never left out.
3. **Stopping rule.** Once at least 10 s and 3 blocks are measured, `tune` checks every second.
   It stops with **pass** when the 99% interval lies entirely above the target and the queue
   is not growing, and with **fail** when the interval lies entirely below the target or the
   queue grows while attainment is below it. The 99% level is stricter than the 95% that is
   reported. This is a simple guard against the extra false decisions that come from checking
   repeatedly.
4. **Upper limit.** A rate still undecided after `--max-duration` (90 s) is judged by its point
   estimate and marked *undecided* in the report. Its attainment really is close to the
   target.

5. **The full window has the last word.** The early decision sees only the settled prefix.
   Requests still running are drained and counted afterwards, and if they turn an early pass
   into attainment below the target, the rate fails.
6. **Confirmation.** After bisection, the rate about to be reported is re-run with a long
   minimum window, `max(3 × 10 s, 6 × median latency)`. If it fails, the next lower passing
   rate is confirmed the same way (at most twice). Near capacity a decode-bound server can be
   bistable: a lightly loaded state that meets the SLO, and a congested one where more
   running sequences make every step slower, which admits more running sequences. A short
   window can land in the good state at a rate that will not hold. This happened in practice:
   one server passed 8.03 req/s in 28 s with 50 sequences running, while five identical
   servers ran 100+ sequences and failed at 8.1 req/s.

The report shows each rate's window, so you can see where the time went.

## Step 3: max sustainable rate

A rate *passes* when both hold:

1. **Attainment ≥ target.**
2. **The queue is in steady state.** Just above capacity, an open-loop queue grows without
   bound. Over a short window, attainment can still look fine because the backlog has not yet
   reached the SLO. `tune` fails a rate when the server-reported queue's least-squares growth
   over the window is at least `max(4, mean running)` requests **and** the median TTFT of the
   last third of arrivals is more than 1.5× that of the first third. Without `/metrics`, it
   uses the TTFT trend alone, with a stricter 2.5× threshold.

After the grid, `tune` bisects between the highest passing rate and the lowest failing rate
above it (two steps by default), stopping when the bracket is within 5%.

**Confidence.** Attainment carries a 95% batch-means interval (adaptive mode), or a 95%
percentile-bootstrap interval over requests (fixed `--duration`, kept for comparison; it
ignores correlation between overlapping requests, so it is too narrow). In adaptive mode a
pass or fail is decided by the 99% interval, not by the point estimate.

## Step 4: attribution

Throughout steps 1 and 2, a background thread scrapes `/metrics` every 250 ms and records
running, waiting, KV-cache usage and the preemption counter. At the *knee* (the first rate
above the max sustainable one), the rules below run in order and the first match names the
bottleneck:

| Observation at the knee | Bottleneck | What to change |
|---|---|---|
| Preemptions > 0 | **KV memory**: running sequences outgrew the cache and work is recomputed | More KV memory (`--gpu-memory-utilization` / `--mem-fraction-static`, shorter `--max-model-len`, fp8 KV), or cap the batch so requests queue instead |
| Queue non-empty ≥ 20% of the time, KV ≥ 80% | **KV memory**: admission is blocked by free blocks | More KV memory |
| Queue non-empty ≥ 20% of the time, running at its observed maximum, KV < 80% | **Batch cap**: the engine's sequence limit, not memory | Raise `--max-num-seqs` / `--max-running-requests` (unless TPOT already fails) |
| Only TPOT fails, no queue | **Decode compute**: the batch is too large for the TPOT target | Add GPUs or use a smaller or quantized model. Capping the batch lowers TPOT only by queueing requests, which costs capacity (−10% on Qwen2.5-7B) |
| TTFT fails, no queue | **Prefill compute**: new prompts take too long | Tune `--max-num-batched-tokens` / `--chunked-prefill-size`, use prefix caching, add GPUs |

The rules use only metrics both vLLM and SGLang export. SGLang *retractions* count as
preemptions.

## Step 5: self-check (Little's law)

For a stable system, the mean number of requests in the system is `L = λ · W`. `tune` compares:

- **client side:** `λ × mean end-to-end latency` at the max sustainable rate, and
- **server side:** mean `running + waiting` from `/metrics` over the same window.

They should agree within a factor of 1.5. A mismatch means other traffic on the server,
metrics that lag or aggregate differently than expected, or a proxy in the path that queues
requests. When the report says MISMATCH, do not trust the attribution until you know why.

## What `tune` does not do

- **It does not restart the server.** It measures the configuration that is running. To
  compare settings, restart with the suggested flag and run `tune` again; the JSON makes
  before/after diffs easy.
- **It only models your traffic if you give it your traffic.** Fixed lengths are comparable
  and reproducible; `--dist lognormal` is closer to chat; `--dataset` is closest to you.
- **It is a single client process.** Python threads comfortably drive hundreds of concurrent
  streams. For thousands of requests per second, check the dropped counter and the Little's
  law line.
- **Run it on a server you own.** It deliberately pushes the server past its capacity.

## Reproducing

```bash
kvscope tune http://localhost:8000 --seed 0 --out run.json
```

The JSON records the kvscope version, server version, model, workload, every configuration
value, each level's latency percentiles and scheduler summary, and the findings. The same seed
produces the same arrival times and prompts.
