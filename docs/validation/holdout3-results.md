# kvscope twin: third held-out validation (results)

Pre-registration: holdout3-prereg.md, commit `ad07a81`, written before any truth run.
Truth was measured on 2026-12-09 (30 tune runs, A800, vLLM 0.32.0).

| key | model | prediction [range] | truth (mean midpoint) | error | 0.5.0 on the same calibrations |
|---|---|---|---|---|---|
| BA | 7B | 11.32 [11.26-11.41] | 10.67 | +6% | +6% |
| BB | 7B | 4.37 [4.29-4.59] | 4.47 | -2% | -2% |
| BC | 0.5B | 83.42 [76.11-86.12] | 81.54 | +2% | +1% |
| BD | 0.5B | 44.64 [43.49-47.51] | 38.85 | +15% | +25% |
| BE | 0.5B | 39.67 [37.82-39.72] | 30.93 | +28% | +28% |
| BF | 0.5B | 134.99 [132.29-138.07] | 154.61 | -13% | -13% |
| BG | 1.5B | 79.67 [59.10-81.54] | 60.44 | +32% | +33% |
| BH | 1.5B | 33.26 [26.31-33.58] | 24.28 | +37% | +37% |
| BI | 1.5B | 16.77 [16.63-21.11] | 16.77 | 0% | +49% |
| BJ | 1.5B | 9.83 [7.46-10.23] | 8.70 | +13% | +13% |

- **Result: fails the bar.** Mean |err| 14.8% and 7/10 within 15% (bar: <= 10% and >= 8/10).
  The released 0.5.0 model scores 20.7% and 5/10 on the same scenarios.
- **7B:** 6% and 2%. Across the three held-out sets 7B stays below 10% mean.
- **Small models:** 17.5% mean, 5/8 within 15% (0.5.0: 24.9%, 3/8). The max-structure
  change fixed BD and BI, and left BE, BG and BH over-predicted by 28-37%.

## Post hoc (not part of the test)

- **The three calibrations disagree near the cliff.** For BG and BH, one of the three 1.5B
  calibrations predicts the truth almost exactly (59.1 vs 60.4; 26.3 vs 24.3), and the other
  two predict 30-35% higher. The fitted arrival cost varies 20x between them (0.07, 0.52 and
  1.42 ms, each from one 15-second sample), but the predictions do not follow it
  monotonically: the calibration with the lowest arrival cost gives the lowest BG
  prediction. The near-bistable server (cpu-regime.md) turns small parameter differences
  into large capacity differences.
- **Next:** make calibration repeatable before changing the model further. Repeat the arrival
  sample, report how much each parameter varies across calibrations, and find which
  parameter drives the BG and BH split by swapping one parameter at a time between
  calibrations.
