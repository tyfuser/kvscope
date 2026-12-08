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
Poisson arrival times for `warmup + duration` seconds **before sending anything**. It then
dispatches each request at its scheduled time, whether or not earlier requests have finished.

- **Latency is measured from the scheduled arrival time.** If the client falls behind, the
  delay is charged to the request rather than hidden. This avoids *coordinated omission*:
  measuring only the requests a struggling system let you send.
- **Warm-up exclusion.** Requests that arrive during the first `--warmup` seconds are sent but
  not measured, so the window starts with a loaded server rather than an empty one.
- **Drain.** Every request that arrives in the measured window is waited for, including ones
  that finish after the window ends. Dropping slow late requests would bias the tail.
- **Client cap.** If more than 2048 requests are in flight, new arrivals are dropped and
  counted. The report flags any rate where this happened as a lower bound.
- **No shared prefixes.** Synthetic prompts start with random numbers, so the prefix cache
  cannot make the server look faster than it is for your traffic. Use `--dataset` to measure
  with your real prompts, shared prefixes included.
- **Fixed output length.** Requests set `ignore_eos`, so every rate generates the same amount
  of work. If the engine rejects the field, `tune` falls back to natural stops and continues.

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

**Confidence.** Attainment carries a 95% percentile-bootstrap interval over the requests at
that rate (1000 resamples). The interval narrows with a longer `--duration`. If it crosses your
target, measure longer before relying on that rate.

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
