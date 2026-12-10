# kvscope twin: third held-out validation (pre-registered)

Written 2026-12-09, after the CPU-regime profiling (cpu-regime.md) and before any of these
scenarios was measured. Holdout 2 (U-AD) was used to choose the model change below, so it
no longer counts as held-out.

- **Model under test:** commit `83194b9` (feat/cpu-floor). CPU work per running sequence bounds the
  step, max(GPU time, k × running), instead of adding to it. The model stays unchanged until
  all the numbers below are reported.
- **Calibrations:** the same three per model as holdout 2 (v2cal1-3). No new calibration.
  Prediction = median over the three; the range is min-max.
- **Truth:** `kvscope tune` (unchanged since holdout 2), seeds 1-3, one A800 each, vLLM 0.32.0.
  Truth = mean over the 3 runs of the midpoint of [last pass, first fail].
- **Prediction settings:** `seeds=(0, 1)`, `n_requests=1500`, `token_offset=31`.
- **Bar, stated in advance:** mean |err| <= 10% and >= 8/10 within +-15%.
- **Weighting:** 8 of 10 scenarios are small models, most at high concurrency, the regime
  this change targets.

| key | model | server flags | workload | SLO TTFT / TPOT | prediction (req/s) |
|---|---|---|---|---|---|
| BA | 7B | default | 256 / 512, fixed | 1 s / 40 ms | 11.32 [11.26-11.41] |
| BB | 7B | --max-num-seqs 64 | 2048 / 128, lognormal | 2 s / 50 ms | 4.37 [4.29-4.59] |
| BC | 0.5B | default | 256 / 256, fixed | 0.5 s / 20 ms | 83.42 [76.11-86.12] |
| BD | 0.5B | default | 512 / 512, lognormal | 1 s / 30 ms | 44.64 [43.49-47.51] |
| BE | 0.5B | default | 2048 / 256, lognormal | 1.5 s / 30 ms | 39.67 [37.82-39.72] |
| BF | 0.5B | --max-num-seqs 256 | 128 / 128, fixed | 0.5 s / 15 ms | 134.99 [132.29-138.07] |
| BG | 1.5B | default | 512 / 128, fixed | 1 s / 30 ms | 79.67 [59.10-81.54] |
| BH | 1.5B | default | 1024 / 256, lognormal | 1 s / 25 ms | 33.26 [26.31-33.58] |
| BI | 1.5B | --max-num-seqs 512 | 256 / 1024, lognormal | 2 s / 30 ms | 16.77 [16.63-21.11] |
| BJ | 1.5B | --max-num-batched-tokens 4096 | 4096 / 256, fixed | 2 s / 50 ms | 9.83 [7.46-10.23] |

The predictions were computed with `evalhold3.py` (files `hold3_jobs.txt`) and committed
before the first truth run started.
