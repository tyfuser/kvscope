# Pre-registration: the twin on a second GPU, RTX 5090 (2026-12-16)

**Why.** Every accuracy claim so far comes from one A800 machine. An outside review named
that the biggest credibility risk. This round repeats the method on different hardware: a
consumer Blackwell GPU (RTX 5090, 32 GB, sm_120), another host CPU and another machine.

**Setup.**
- 8x RTX 5090, driver 580 (CUDA 13.0), shared host (192 cores). Other users' jobs may run on
  other GPUs and the CPU; each calibration records the load average and GPU use
  ([cal/load.log](cal/load.log)), and so does each measurement.
- vLLM 0.32.0 and torch 2.13.0+cu130 from PyPI (the A800 ran the docker image of the same
  versions), plus the image's prebuilt FlashInfer kernels for sm_120 (`flashinfer-jit-cache`,
  copied from the image, so the sampler is the same code).
- Models: Llama-3-8B-Instruct (weights byte-identical to the A800 copy, sha256 checked),
  Qwen2.5-7B-Instruct and Qwen2.5-1.5B-Instruct. Default flags, TP=1.
- Calibrations: three per model, each on a freshly started server
  ([run_cal.sh](run_cal.sh)), with this repository's code as of this commit.

**Scenarios.** The Vidur rematch scenarios, so the numbers compare with the A800 rounds:
Llama-3-8B R1-R8, Qwen2.5-7B R2/R4/R6/R8, Qwen2.5-1.5B R1/R3/R5/R7: 16 in all.
Truth: `kvscope validate run`, 1 seed, the midpoint between the highest passing and lowest
failing rate, with today's `tune` defaults (confirmation windows of 150 arrivals).

**Predictions.** [make_plans.py](make_plans.py) writes them before any truth is measured:
- primary: from each model's three 5090 calibrations (`plan_l3.json`, `plan_q7.json`,
  `plan_q15.json`);
- secondary (experimental `--gpu`): from the A800 calibrations, carried to the 5090 by
  roofline ratios with datasheet figures (104.8 TFLOPS dense BF16 with FP32 accumulate,
  1.792 TB/s, 32 GB): `plan_*_from_a800.json`.

**Criteria, fixed now.**
- **G1.** Primary, all 16: mean absolute error at most 10% (the A800 record: 6.9%).
- **G2.** Primary: at least 12 of 16 truths inside the 80% interval (the A800 backtest: 75%).
- **G3.** Primary, per model: mean absolute error at most 15%.
- **G4 (secondary, reported either way).** The A800 -> 5090 transfer's mean absolute error.
  If it is at most 15%, `--gpu` leaves experimental for models of 7-8B; otherwise it stays.

**What changes.**
- G1 and G2 hold: the README's accuracy table gains a second GPU, and the "tested setup"
  line names both.
- G1 fails: the twin is documented as validated on A800 only, with this round's errors, and
  the cause is looked for before any change is claimed to fix it.

## Predictions

Written by `make_plans.py` from the calibrations in [cal/](cal/), committed before any truth
was measured (req/s; l3 = Llama-3-8B, q7 = Qwen2.5-7B, q15 = Qwen2.5-1.5B):

| model | scenario | predicted (5090 calibrations) | 80% interval | from A800 (experimental) |
|---|---|---|---|---|
| l3 | R1 | 3.00 | 2.62-3.43 | 1.83 |
| l3 | R2 | 3.68 | 3.22-4.20 | 1.22 |
| l3 | R3 | 3.78 | 3.31-4.32 | 1.58 |
| l3 | R4 | 12.62 | 11.04-14.42 | 4.44 |
| l3 | R5 | 1.03 | 0.90-1.17 | 0.34 |
| l3 | R6 | 5.79 | 5.06-6.61 | 2.84 |
| l3 | R7 | 3.60 | 3.15-4.11 | 1.48 |
| l3 | R8 | 8.91 | 7.79-10.18 | 2.12 |
| q7 | R2 | 4.59 | 4.01-5.24 | 1.42 |
| q7 | R4 | 16.03 | 14.02-18.32 | 5.65 |
| q7 | R6 | 8.55 | 7.48-9.77 | 4.00 |
| q7 | R8 | 10.64 | 9.31-12.16 | 2.57 |
| q15 | R1 | 13.81 | 12.08-15.78 | 9.20 |
| q15 | R3 | 18.60 | 16.28-21.26 | 8.78 |
| q15 | R5 | 5.80 | 5.07-6.62 | 2.13 |
| q15 | R7 | 16.85 | 14.74-19.26 | 8.43 |

Plan files (sha256, first 12): plan_l3 b8529627ba23, plan_q7 3b4dd6cd5293, plan_q15
fa5be0a13373; from A800: plan_l3_from_a800 93e879bc4ed6, plan_q7_from_a800 cbf580600b47,
plan_q15_from_a800 5146d30fbdf7.

The A800 transfer predicts 2-3x less than the 5090's own calibrations, mostly because the
datasheet compute figure makes prefill three times slower than on the A800. It is left as
written.

## Result (2026-12-16)

**G1, G2 and G3 pass; G4 fails.** Scored from the committed plans with
`kvscope validate score` (req/s, error = predicted / measured - 1):

| model | scenario | predicted | measured | error | inside 80% | from A800 | error |
|---|---|---|---|---|---|---|---|
| l3 | R1 | 3.00 | 3.12 | -3.9% | yes | 1.83 | -41.5% |
| l3 | R2 | 3.68 | 3.73 | -1.5% | yes | 1.22 | -67.3% |
| l3 | R3 | 3.78 | 4.82 | -21.5% | no | 1.58 | -67.1% |
| l3 | R4 | 12.62 | 11.61 | +8.7% | yes | 4.44 | -61.8% |
| l3 | R5 | 1.03 | 1.13 | -9.0% | yes | 0.34 | -70.0% |
| l3 | R6 | 5.79 | 6.23 | -7.1% | yes | 2.84 | -54.3% |
| l3 | R7 | 3.60 | 3.35 | +7.2% | yes | 1.48 | -55.8% |
| l3 | R8 | 8.91 | 8.53 | +4.5% | yes | 2.12 | -75.2% |
| q7 | R2 | 4.59 | 4.10 | +11.9% | yes | 1.42 | -65.4% |
| q7 | R4 | 16.03 | 13.71 | +16.9% | no | 5.65 | -58.8% |
| q7 | R6 | 8.55 | 8.09 | +5.7% | yes | 4.00 | -50.5% |
| q7 | R8 | 10.64 | 10.09 | +5.4% | yes | 2.57 | -74.5% |
| q15 | R1 | 13.81 | 13.43 | +2.8% | yes | 9.20 | -31.5% |
| q15 | R3 | 18.60 | 17.32 | +7.4% | yes | 8.78 | -49.3% |
| q15 | R5 | 5.80 | 5.35 | +8.3% | yes | 2.13 | -60.1% |
| q15 | R7 | 16.85 | 14.66 | +14.9% | no | 8.43 | -42.5% |

- **G1 passes:** mean absolute error 8.5% over 16 (bias +3.2%; 14 of 16 within 15%).
- **G2 passes:** 13 of 16 inside the 80% interval (81%).
- **G3 passes:** Llama-3-8B 7.9% (bias -2.8%), Qwen2.5-7B 10.0% (+10.0%), Qwen2.5-1.5B
  8.4% (+8.4%). Both Qwen models are over-predicted on all 8 of their scenarios, Llama-3-8B
  is not. Not explained yet.
- **G4 fails:** the A800 -> 5090 transfer is off by 57.9% (all 16 too low). `--gpu` stays
  experimental. The cause is visible in the calibrations: the transfer used the datasheet's
  104.8 TFLOPS (BF16 with FP32 accumulate), so it made prefill three times slower than on the
  A800, but the 5090 calibrations measure prefill at 0.88x the A800's speed (Llama-3-8B, 2056
  tokens: 162 ms vs 143 ms, about 200 TFLOPS achieved) and batch-1 decode slightly faster
  (10.0 vs 10.9 ms). Measured capacities of Llama-3-8B on the two GPUs are within 15% of each
  other on all 8 scenarios. The datasheet figure is not changed here: a new figure needs its
  own pre-registered check. The RTX 4090 figure in `transfer.py` may have the same problem.

**What went wrong in the measurement, and was redone unchanged.**
- l3 R2: its server ran out of GPU memory at start-up because the previous server on the same
  GPU had not released it yet ([runs/run_l3_R2_oom.log](runs/run_l3_R2_oom.log)). Rerun with
  [run_truth_redo.sh](run_truth_redo.sh).
- q15 R1: its server stalled; 7 of 8 probe requests timed out at concurrency 1 while the
  engine reported nothing running, so it measured 0 req/s
  ([runs/run_q15_R1_stall.log](runs/run_q15_R1_stall.log)). Rerun with
  [run_truth_redo2.sh](run_truth_redo2.sh).

**A mismatch in the plan hashes, explained.** `plan_q7.json` as committed hashes to
7e1860aec6f9, not the 3b4dd6cd5293 listed above. A second run of `make_plans.py` rewrote it
between hashing and committing; it changed only the `created` time (20:56:36 -0800). The
predictions are the same: the file's own `predictions_sha256` (22ca75522647) covers them, and
they equal the table above. The commit (20:56:36 -0800) precedes the first truth measurement
(12:57:43 +0800 = 20:57:43 -0800, [run_truth.log](run_truth.log)). The other five plan files
hash as listed.

**Load during measurement.** The truths were measured six at a time
([runs/load.log](runs/load.log)). The machine owner's render jobs (Blender, on the CPU) started at 13:26, part-way through, and ran on and off: the load average rose from 4 to 36,
and to 45 during the redos. The calibrations were taken on an idle host. Split by time,
the six scenarios finished before 13:26 (l3 R4/R7, q7 R2/R4/R6, q15 R3) have a mean error of
9.6% (bias +9.6%), the ten measured alongside the render jobs 7.9% (bias -0.7%). So the load
did not cause the Qwen over-prediction. A planned post-hoc check, re-measuring q7 R4 and
q15 R7 on an idle host ([run_truth_iso.sh](run_truth_iso.sh)), could not run: the render
jobs had by then taken GPU 0 and the server failed to start. It is not part of the score.

**What changes (as pre-registered).** G1 and G2 hold, so the README's accuracy table gains
this round, and the tested setup names both GPUs. The 16 points join the built-in set
(`validation.BUILTIN`, now 56) from which the 80% interval is built; with them it stays at
+-14.3%. In the time-ordered backtest
([intervals](../intervals/README.md)) this round, scored with the interval it was predicted
with, held 13 of 16; all rounds together 37 of 48 (77%).
