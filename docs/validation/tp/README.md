# Tensor parallelism in the twin (pre-registered, written 2026-12-15 before the truth runs)

**The model.** On TP=N, `kvscope.transfer` splits across GPUs the weights, the compute and
the KV heads (KV heads are replicated when N > KV heads). It adds a link cost per step:
`tau + 2 x layers x (alpha + tokens x hidden x 2 B x 2(N-1)/N / busbw)`.

## Phase 1: fit (2026-12-15, 18:15-18:29, done)

[run_tp_fit.sh](run_tp_fit.sh), outputs in [fit/](fit/).
- **Llama-3-8B at TP=2** on GPUs 0-1: three calibrations and a `kvscope profile`.
- **Qwen2.5-7B at TP=1** on GPU 2: three fresh calibrations.

**Measured decode step, Llama-3-8B** (TP=1 from `profile/recal/l3cal1`, TP=2 from `l3tp2cal1`):

| batch | 1 | 8 | 32 | 128 | 256 |
|---|---|---|---|---|---|
| TP=1, ms | 10.69 | 10.81 | 12.23 | 17.78 | 26.75 |
| TP=2, ms | 6.81 | 7.25 | 7.95 | 11.18 | 18.61 |
| TP=2 by splitting the work alone, ms | 6.18 | 6.24 | 6.95 | 9.72 | 14.21 |
| extra, ms | +0.63 | +1.01 | +1.00 | +1.46 | +4.40 |

**What the profile of the TP=2 server shows** ([fit/l3tp2_profile.txt](fit/l3tp2_profile.txt)):
- The all-reduce kernels (NCCL ring, LL protocol) take 0.40 / 0.48 / 0.65 ms per step at
  batch 1 / 8 / 32. With 64 all-reduces per step, that is 6.3 us each.
- The batch-128 point of that profile is unusable: only 91 requests were decoding. It is
  left out.

**The fitted link** (`kvscope twin link`, each pair of calibrations):

| | tau, ms per step | alpha, us per all-reduce | busbw, GB/s |
|---|---|---|---|
| fit 1 / 2 / 3 | 0.08 / 0.08 / 0.09 | 6.3 | 39 / 40 / 41 |

[link_a800.json](link_a800.json) holds fit 2. The 40 GB/s is not a real link bandwidth (NVLink
is far faster). It soaks up everything that grows with batch at TP=2, including the GEMMs
running less efficiently on half-width matrices. That is fine for prediction but must not be
read as a measurement of NVLink.

**A check that came for free.** Carried to TP=2 by the memory formula, Llama-3-8B's KV cache
is predicted at 1,035,328 tokens; the TP=2 server reports 1,044,048 (-0.8%). The formula was
written before the TP=2 servers ran, but this comparison was made after. Treat it as a
consistency check, not a test.

## Phase 2: predictions, fixed now

Scenarios R2, R4, R6, R8 of the rematch ([scenarios.jsonl](scenarios.jsonl)). vLLM 0.32
defaults plus `--tensor-parallel-size 2`. Truth: `kvscope validate run`, seed 1.

| key | workload | SLO | Llama-3-8B TP=2, own calibrations ([plan_l3tp2](plan_l3tp2.json), sha a87b0ea2fbfc) | Qwen2.5-7B TP=2 from TP=1 ([plan_q7tp2](plan_q7tp2.json), sha 745d97bae557) |
|---|---|---|---|---|
| R2 | 2048 / 128 fixed | 2 s / 50 ms | 7.71 [6.60-8.99] | 8.08 [6.93-9.43] |
| R4 | 384 / 192 lognormal | 0.5 s / 25 ms | 23.20 [19.89-27.07] | 27.20 [23.32-31.74] |
| R6 | 256 / 768 lognormal | 1 s / 35 ms | 10.06 [8.62-11.74] | 15.03 [12.88-17.53] |
| R8 | 768 / 96 fixed | 0.4 s / 30 ms | 17.97 [15.40-20.96] | 19.05 [16.33-22.23] |

**The Qwen column is the real test.** Qwen2.5-7B has never run at TP=2 here. Its prediction
uses its own TP=1 calibrations and a link fitted on Llama-3-8B alone. Qwen has a different
depth (28 layers), width (3584), KV layout (4 KV heads) and vocabulary.

**For reference only** ([plan_l3tp2_from_tp1](plan_l3tp2_from_tp1.json)): Llama-3-8B TP=2
carried from its TP=1 calibrations gives 6.65 / 20.87 / 10.80 / 15.41. This is in-sample,
because the link was fitted on these servers.

**Criteria:**
- **T1.** Llama-3-8B TP=2, own calibrations: MAE at most 12%. The twin needs no change to
  calibrate a TP server.
- **T2.** Qwen2.5-7B TP=2, carried from TP=1: MAE at most 15%, and at least 3 of the 4
  truths inside the 80% interval.
- **T3, TP2 or two replicas.** The question is whether one TP=2 server or two TP=1 servers
  give more capacity per GPU. Llama-3-8B's TP=1 truths are those of the rematch, measured
  on 2026-12-14. Wherever the twin puts the per-GPU difference beyond +-5%, the measured
  difference must have the same sign.

## Result

Not run yet.
