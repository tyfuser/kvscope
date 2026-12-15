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

## Result (2026-12-15, scored against the criteria above)

Truths from `runs_l3/` and `runs_q7/`, 1 seed per scenario. Three servers (Llama R2, R6 and
Qwen R2) did not come up within the first script's wait; they were re-run unchanged with
`run_truth_redo.sh` on the same evening. No prediction was changed.

| scenario | Llama TP2 truth | own cals | from TP1 | Qwen-7B TP2 truth | from TP1 |
|---|---|---|---|---|---|
| R2 | 8.33 | 7.71 (−7.5%) | 6.65 (−20.1%) ✗ | 10.11 | 8.08 (−20.0%) ✗ |
| R4 | 23.96 | 23.20 (−3.2%) | 20.87 (−12.9%) | 27.58 | 27.20 (−1.4%) |
| R6 | 9.85 | 10.06 (+2.1%) | 10.80 (+9.6%) | 12.89 | 15.03 (+16.6%) |
| R8 | 19.07 | 17.97 (−5.8%) | 15.41 (−19.2%) ✗ | 22.47 | 19.05 (−15.2%) ✗ |
| **MAE / inside 80%** | | **4.6% / 4 of 4** | 15.5% / 2 of 4 | | **13.3% / 2 of 4** |

✗ = outside the 80% interval.

- **T1 passes.** Calibrating a TP=2 server directly needs no change: MAE 4.6%, all 4 inside.
- **T2 fails.** Carried from TP=1, Qwen-7B TP=2 has MAE 13.3% (≤ 15%) but only 2 of 4
  truths inside the interval (needs 3). The in-sample Llama transfer (link fitted on these
  very servers) is no better, 15.5%: the error is in the transfer, not in the link fit.
  The miss pattern is the same on both models: the low-concurrency long-prompt scenario R2
  and the high-load R8 are under-predicted by 15-20%. The roofline split overstates the
  fixed per-step cost at TP=2.
- **T3 fails.**

  | | own cals: twin / measured | from TP1: twin / measured |
  |---|---|---|
  | R2 | +0.4% / −7.2% (not scored) | −13.3% / −7.2% agree |
  | R4 | +11.1% / +16.7% agree | −0.1% (not scored) |
  | R6 | +6.1% / −6.2% **disagree** | +13.9% / −6.2% **disagree** |
  | R8 | +4.7% (not scored) / +10.5% | −10.2% / +10.5% **disagree** |

  Per-GPU difference of one TP=2 server against two TP=1 replicas. Measured: TP=2 wins on
  R4 and R8 (+17%, +11%) and loses on R2 and R6 (−7%, −6%). The twin calls R6 the wrong way
  with either calibration.

**What changes.** TP servers should be calibrated directly (T1 passes). `--from-tp` transfer
and the TP row of `twin advise` stay experimental and are documented as such; fixing the
fixed-cost split needs a new pre-registered test.
