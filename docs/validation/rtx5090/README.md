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

## Result

Not run yet.
