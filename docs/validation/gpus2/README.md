# Pre-registration: two GPUs kvscope has never seen (2026-12-16)

**Why.** `--gpu` answers "what would this server do on a GPU I have not rented?" from a
calibration on another GPU, by datasheet roofline ratios. On the RTX 5090 it failed (58% too
low), partly because the table held the wrong compute figure. With the whitepaper figure
(209.5 TFLOPS) the same transfer is still 26.7% too low, while simply assuming the 5090 runs
like the A800 is off by 8.3% ([posthoc_5090.py](posthoc_5090.py), post-hoc, not a test). This
round tests that on two GPUs no calibration has run on, with every prediction committed first.

**Targets.** RTX PRO 5000 Blackwell 72 GB (passthrough, driver 595, CUDA 13) and RTX 5880 Ada
48 GB (an Alibaba Cloud vGPU, full-card 48Q profile, driver 570, CUDA 12.8). One GPU each,
otherwise idle hosts. vLLM 0.32.0: the PyPI build (cu130) on the PRO 5000, the release's
cu129 build on the 5880 (its driver cannot run cu130). Weights byte-identical to the A800 and
RTX 5090 copies (sha256 checked). Default flags, TP=1.

**Datasheet figures** (src/kvscope/transfer.py, fixed in this commit, before any measurement):
RTX 5090 209.5 TFLOPS dense BF16 / 1.792 TB/s (RTX Blackwell whitepaper, appendix A; was
104.8, the non-tensor FP32 rate); RTX 4090 165.2 (same table; was 82.6); RTX PRO 5000 258.0 /
1.344 TB/s / 72 GB (2064 FP4 AI TOPS sparse / 8, the ratio of the PRO 6000's table; NVIDIA's
launch blog says 2142, 4% more); RTX 5880 Ada 277.1 / 0.96 TB/s / 48 GB (1108.4 FP8 TFLOPS
sparse / 4).

**Scenarios.** The same 16 as the RTX 5090 round: Llama-3-8B R1-R8, Qwen2.5-7B R2/R4/R6/R8,
Qwen2.5-1.5B R1/R3/R5/R7 (`../rtx5090/scenarios_*.jsonl`). Truth as there: `kvscope validate
run`, one seed, confirmation windows of 150 arrivals, one fresh server per scenario, run one
at a time, load average logged.

**Stage 1, now: predictions without calibrating the targets**
([make_transfer_plans.py](make_transfer_plans.py), `plans/`), from each source GPU's three
calibrations per model (A800, RTX 5090):
- **m0**, the source's prediction unchanged;
- **m1**, `transfer` with datasheet roofline ratios (what `--gpu` does);
- **m2**, speed as on the source, the target's memory (only the KV cache size changes).

**Stage 2, unattended** ([night.sh](night.sh), from 03:00 +0800 on 2026-12-17, once the host
has been idle for 10 minutes): three calibrations per model on each target; the twin's own
predictions written on the host by [make_own_plans.py](make_own_plans.py) and their sha256
logged before any truth is measured (they are committed here afterwards, with that log); then
the 16 truths. The hosts are shared with another benchmark: every server start waits until it
is not running, and the log records load and its processes for each step.

**Criteria, fixed now.** Per target GPU, over its 16 scenarios:
- **T1.** m1 from the RTX 5090 (the nearer source: same generation for the PRO 5000, GDDR
  memory and workstation clocks for both): mean absolute error at most 15%.
- **T2.** m2 from the RTX 5090: mean absolute error at most 15%.
- **G1-G3** (stage 2, as on the RTX 5090): own calibrations, mean absolute error at most 10%;
  at least 12 of 16 inside the 80% interval; at most 15% per model.
- Reported either way: every method from the A800 as well, bias and per-model errors.

**What changes.**
- T1 holds on both: `--gpu` leaves experimental, with this round's error as its stated accuracy.
- T1 fails and T2 holds on both: `--gpu` stays experimental, and the docs say so plainly:
  for sizing a GPU kvscope has not calibrated, its datasheet ratios did worse than assuming
  the calibrated GPU's speed. No new default method on one round's evidence.
- G1 and G2 hold on a target: the README's accuracy table and tested setup add it.

**Expectation, written down now.** m2 beats m1 on both targets, as on the RTX 5090. The
two disagree most where decode bandwidth matters: on the 5880 Ada, m1 from the 5090 predicts
Llama-3-8B R4 at 3.26 req/s, m2 at 12.62.

## Predictions (req/s)

| plan | predictions |
|---|---|
| l3_5090_m0 | R1 3.00 R2 3.68 R3 3.78 R4 12.62 R5 1.03 R6 5.79 R7 3.60 R8 8.91 |
| l3_5090_m1_5880 | R1 1.59 R2 2.92 R3 2.58 R4 3.26 R5 0.80 R6 2.55 R7 2.24 R8 4.22 |
| l3_5090_m1_pro5000 | R1 2.64 R2 3.67 R3 3.74 R4 9.43 R5 1.02 R6 4.44 R7 3.28 R8 7.48 |
| l3_5090_m2_5880 | R1 3.71 R2 3.68 R3 4.29 R4 12.62 R5 1.04 R6 6.27 R7 3.78 R8 8.91 |
| l3_5090_m2_pro5000 | R1 3.73 R2 3.68 R3 4.29 R4 12.62 R5 1.04 R6 6.27 R7 3.78 R8 8.91 |
| l3_a800_m0 | R1 3.40 R2 3.86 R3 4.22 R4 10.75 R5 1.10 R6 5.53 R7 3.51 R8 8.40 |
| l3_a800_m1_5880 | R1 0.95 R2 2.02 R3 1.51 R4 2.14 R5 0.56 R6 1.39 R7 1.47 R8 2.88 |
| l3_a800_m1_pro5000 | R1 1.74 R2 2.52 R3 2.26 R4 5.17 R5 0.72 R6 2.75 R7 2.16 R8 5.10 |
| l3_a800_m2_5880 | R1 3.40 R2 3.86 R3 4.22 R4 10.75 R5 1.10 R6 5.53 R7 3.51 R8 8.40 |
| l3_a800_m2_pro5000 | R1 3.40 R2 3.86 R3 4.22 R4 10.75 R5 1.10 R6 5.53 R7 3.51 R8 8.40 |
| q15_5090_m0 | R1 13.81 R3 18.60 R5 5.80 R7 16.85 |
| q15_5090_m1_5880 | R1 10.21 R3 15.10 R5 4.88 R7 12.78 |
| q15_5090_m1_pro5000 | R1 12.65 R3 18.06 R5 5.73 R7 15.86 |
| q15_5090_m2_5880 | R1 13.81 R3 18.60 R5 5.80 R7 16.85 |
| q15_5090_m2_pro5000 | R1 13.81 R3 18.60 R5 5.80 R7 16.85 |
| q15_a800_m0 | R1 15.66 R3 21.56 R5 5.45 R7 16.88 |
| q15_a800_m1_5880 | R1 7.64 R3 12.01 R5 3.79 R7 10.47 |
| q15_a800_m1_pro5000 | R1 10.28 R3 12.35 R5 4.33 R7 12.59 |
| q15_a800_m2_5880 | R1 15.66 R3 21.56 R5 5.45 R7 16.88 |
| q15_a800_m2_pro5000 | R1 15.66 R3 21.56 R5 5.45 R7 16.88 |
| q7_5090_m0 | R2 4.59 R4 16.03 R6 8.55 R8 10.64 |
| q7_5090_m1_5880 | R2 3.87 R4 6.14 R6 3.94 R8 6.25 |
| q7_5090_m1_pro5000 | R2 4.80 R4 13.01 R6 8.14 R8 9.96 |
| q7_5090_m2_5880 | R2 4.59 R4 16.03 R6 8.55 R8 10.64 |
| q7_5090_m2_pro5000 | R2 4.59 R4 16.03 R6 8.55 R8 10.64 |
| q7_a800_m0 | R2 4.61 R4 14.49 R6 7.88 R8 10.30 |
| q7_a800_m1_5880 | R2 2.74 R4 3.64 R6 2.81 R8 3.90 |
| q7_a800_m1_pro5000 | R2 3.27 R4 7.99 R6 4.91 R8 5.99 |
| q7_a800_m2_5880 | R2 4.61 R4 14.49 R6 7.88 R8 10.30 |
| q7_a800_m2_pro5000 | R2 4.61 R4 14.49 R6 7.88 R8 10.30 |

Plan files (sha256, first 12):
- plan_l3_5090_m0 47b9bac6ef19
- plan_l3_5090_m1_5880 c4ddcfb25e36
- plan_l3_5090_m1_pro5000 76d0e1da9865
- plan_l3_5090_m2_5880 3bef38875a6a
- plan_l3_5090_m2_pro5000 0ae5a897b2df
- plan_l3_a800_m0 9fc997fc23ad
- plan_l3_a800_m1_5880 c61f1f6385cb
- plan_l3_a800_m1_pro5000 d9fa7234496e
- plan_l3_a800_m2_5880 6c7985c8c27d
- plan_l3_a800_m2_pro5000 2724bbe331b6
- plan_q15_5090_m0 06ba593f295a
- plan_q15_5090_m1_5880 aaf6e23187e6
- plan_q15_5090_m1_pro5000 e882c2417d30
- plan_q15_5090_m2_5880 cd4bda15cf2a
- plan_q15_5090_m2_pro5000 ad5d3e6a0463
- plan_q15_a800_m0 ce0cf49008ec
- plan_q15_a800_m1_5880 ed34a31c6f3d
- plan_q15_a800_m1_pro5000 e99913874043
- plan_q15_a800_m2_5880 6b7c96b516d6
- plan_q15_a800_m2_pro5000 7381dac06b9f
- plan_q7_5090_m0 d7b16bcfaa7a
- plan_q7_5090_m1_5880 a4f75bbc3d0a
- plan_q7_5090_m1_pro5000 3dc55089fc0f
- plan_q7_5090_m2_5880 48566ee023f8
- plan_q7_5090_m2_pro5000 bd74eb3ac3a8
- plan_q7_a800_m0 98576c4751db
- plan_q7_a800_m1_5880 944daaf5fa81
- plan_q7_a800_m1_pro5000 6af9152908dd
- plan_q7_a800_m2_5880 5a622cb9fe60
- plan_q7_a800_m2_pro5000 eb07c08b4b08

## Result

Measured 2026-12-17 03:10-10:39 +0800, unattended ([night.sh](night.sh); logs
[pro5000/night.log](pro5000/night.log), [5880/night.log](5880/night.log)). Both hosts idle the whole time: no other benchmark
process at any step, load average under 3 (the run's own client). All 9 calibrations per host
succeeded first time; all 32 truths measured a capacity first time. The own predictions were
written at 03:40 (PRO 5000) and 03:54 (5880), before the first truth; their sha256 in the logs
match the committed files (PRO 5000: l3 ebe467ee5f5b, q7 e54fe826e8ab, q15 3808d7435b5b; 5880: l3
25b542538249, q7 1b7915ccacda, q15 76ed5d222c64). Scored by [score.py](score.py) ([score.json](score.json)).

| target | method | MAE | bias | per model (L3 / Q7 / Q1.5) | inside 80% |
|---|---|---|---|---|---|
| RTX PRO 5000 | own calibrations (stage 2) | 13.5% | +3.1% | 8.5% / 14.2% / 22.7% | 7/16 |
| RTX PRO 5000 | m1 from 5090 (`--gpu`, T1) | 16.5% | +14.1% | 11.5% / 29.5% / 13.5% | |
| RTX PRO 5000 | m2 from 5090 (T2) | 28.6% | +28.6% | 27.7% / 39.7% / 19.1% | |
| RTX PRO 5000 | m0 from 5090 | 25.3% | +25.1% | 21.2% / 39.7% / 19.1% | |
| RTX PRO 5000 | m1 from A800 | 23.6% | -23.6% | 30.9% / 19.2% / 13.6% | |
| RTX PRO 5000 | m0 from A800 | 25.1% | +25.1% | 20.9% / 32.3% / 26.5% | |
| RTX PRO 5000 | m2 from A800 | 25.1% | +25.1% | 20.9% / 32.3% / 26.5% | |
| RTX 5880 Ada | own calibrations (stage 2) | 12.2% | +6.9% | 10.0% / 14.6% / 14.3% | 12/16 |
| RTX 5880 Ada | m1 from 5090 (`--gpu`, T1) | 72.5% | +72.3% | 61.3% / 111.2% / 56.4% | |
| RTX 5880 Ada | m2 from 5090 (T2) | 201.8% | +201.8% | 215.4% / 279.0% / 97.4% | |
| RTX 5880 Ada | m0 from 5090 | 194.9% | +194.9% | 201.6% / 279.0% / 97.4% | |
| RTX 5880 Ada | m1 from A800 | 32.2% | +18.0% | 32.1% / 40.6% / 23.9% | |
| RTX 5880 Ada | m0 from A800 | 189.9% | +189.9% | 196.7% / 259.2% / 107.0% | |
| RTX 5880 Ada | m2 from A800 | 189.9% | +189.9% | 196.7% / 259.2% / 107.0% | |

| criterion | RTX PRO 5000 | RTX 5880 Ada |
|---|---|---|
| T1, m1 from 5090 ≤ 15% | 16.5%, **fail** | 72.5%, **fail** |
| T2, m2 from 5090 ≤ 15% | 28.6%, **fail** | 201.8%, **fail** |
| G1, own MAE ≤ 10% | 13.5%, **fail** | 12.2%, **fail** |
| G2, ≥ 12/16 inside | 7/16, **fail** | 12/16, pass |
| G3, each model ≤ 15% | Q1.5 22.7%, **fail** | 10.0 / 14.6 / 14.3%, pass |

Per scenario (req/s measured; error of the own prediction and of `--gpu` from the 5090):

| scenario | PRO 5000 measured | own | m1 | 5880 measured | own | m1 |
|---|---|---|---|---|---|---|
| l3 R1 | 3.04 | -13.7% | -13.1% | 1.60 | -8.1% | -0.5% |
| l3 R2 | 3.18 | -10.1% | +15.6% | 1.35 | -6.0% | +115.1% |
| l3 R3 | 3.80 | -13.2% | -1.6% | 1.74 | -6.3% | +48.3% |
| l3 R4 | 9.00 | -2.8% | +4.8% | 2.35 | +22.7% | +39.0% |
| l3 R5 | 0.89 | -14.5% | +14.5% | 0.40 | -9.6% | +98.6% |
| l3 R6 | 4.64 | -4.7% | -4.3% | 2.59 | -7.8% | -1.5% |
| l3 R7 | 2.81 | -3.4% | +16.7% | 1.19 | +12.1% | +87.7% |
| l3 R8 | 6.18 | +5.3% | +21.1% | 2.12 | +7.2% | +99.4% |
| q7 R2 | 4.01 | -14.3% | +19.7% | 1.40 | +6.9% | +177.3% |
| q7 R4 | 9.95 | +20.5% | +30.8% | 3.71 | +11.6% | +65.6% |
| q7 R6 | 6.76 | -4.7% | +20.4% | 2.60 | +18.4% | +51.7% |
| q7 R8 | 6.78 | +17.2% | +46.9% | 2.50 | +21.6% | +150.3% |
| q15 R1 | 11.51 | +23.7% | +10.0% | 7.83 | +13.9% | +30.4% |
| q15 R3 | 15.67 | +37.3% | +15.2% | 10.28 | -4.8% | +47.0% |
| q15 R5 | 5.46 | -1.1% | +4.8% | 2.41 | +26.5% | +102.3% |
| q15 R7 | 12.79 | +28.8% | +24.0% | 8.76 | +11.8% | +45.9% |

**What this means.**

- **`--gpu` fails again, and stays experimental.** Neither branch of "What changes" applies:
  T2 failed worse than T1, so the expectation written above (m2 beats m1) was wrong. On these
  two cards the datasheet ratio did better than assuming the source's speed, the reverse of the
  RTX 5090. One method that wins on one GPU and loses on the next is not something to size
  hardware with.
- **Why, from the calibrations.** Memory bandwidth from the datasheet holds up: Llama-3-8B
  decode at batch 1 takes 13.2 ms on the PRO 5000 (16 GB of weights: 1.21 TB/s, datasheet 1.344)
  and 17.0 ms on the 5880 (0.94 TB/s, datasheet 0.96). Compute does not: a 2056-token prefill
  beside 16 decodes takes 162 ms on the PRO 5000 (as on the RTX 5090, whose figure is 209.5,
  not 258) and 317 ms on the 5880, which delivers about half the RTX 5090's matmul rate although
  its figure (277.1) is higher. Datasheet compute figures for these cards, derived from sparse
  low-precision peaks, are not what vLLM gets. A transfer that takes bandwidth from the
  datasheet and compute from a measurement would need a short prefill probe on the target, which
  is most of a calibration.
- **The twin on its own calibrations misses its bar on both cards** (12-14% MAE, against
  8.5% on the RTX 5090 and 7.4% on the 56 built-in points). On the 5880 it over-predicts
  everything but Llama (+7% bias, intervals 12/16); on the PRO 5000 it is low on Llama-3-8B
  (-7% on average) and high on Qwen2.5-1.5B (+22%, 3 of 4 above +20%), the small-model,
  high-rate regime. Neither card is added to the
  README's tested setups; the README states this round's result in its limits.
