# kvscope twin: fourth held-out validation (results)

Pre-registration: holdout4-prereg.md, commit `a87b15b` (model `2adbe74`), written before
any truth run. Truth measured 2026-12-10 (30 tune runs, A800, vLLM 0.32.0).

| key | model | prediction [range] | truth (mean midpoint) | error |
|---|---|---|---|---|
| BK | 7B | 8.29 [8.21-8.47] | 8.16 | +2% |
| BL | 7B | 7.36 [7.27-7.66] | 7.81 | -6% |
| BM | 0.5B | 41.12 [40.83-43.88] | 54.51 | -25% |
| BN | 0.5B | 20.04 [18.97-21.53] | 21.86 | -8% |
| BO | 0.5B | 82.17 [81.73-86.89] | 99.67 | -18% |
| BP | 0.5B | 4.41 [4.40-4.43] | 5.04 | -12% |
| BQ | 1.5B | 92.63 [88.07-94.28] | 90.36 | +3% |
| BR | 1.5B | 15.58 [15.52-15.97] | 16.65 | -6% |
| BS | 1.5B | 23.43 [23.22-23.46] | 22.21 | +5% |
| BT | 1.5B | 18.48 [18.14-20.39] | 17.59 | +5% |

- **Result: passes the bar.** Mean |err| 9.0% and 8/10 within 15% (bar: <= 10% and >= 8/10).
  This is the first of four pre-registered held-out sets to pass.
- **By model:**
  - 7B: 2% and 6%.
  - 1.5B: within 6% on all four.
  - 0.5B: under-predicted on all four, 8-25% (BM -25%, BO -18%). The miss now goes the other
    way: earlier versions over-predicted small models.
- **The three calibrations agree:** the min-max range is under 10% on 9 of 10 scenarios.

## Across the four held-out sets

| set | model version | mean | within 15% |
|---|---|---|---|
| 1 (K-T) | 0.4.x twin | 15% | 6/10 |
| 2 (U-AD) | 0.5.0 | 17% | 5/10 |
| 3 (BA-BJ) | 83194b9 | 14.8% | 7/10 |
| 4 (BK-BT) | 2adbe74 | 9.0% | 8/10 |

Each set was used to diagnose the next change, so only set 4 counts for `2adbe74`. One
passing set of 10 is a small sample. The 0.5B under-prediction is the open issue.

## Recheck with the multi-process client (2026-12-11)

0.6.1 found that `tune`'s single-process client can fall behind a fast server and report its
own limit (see [api-servers-results.md](api-servers-results.md)). The four 0.5B truths here
were measured with that client at 4-100 req/s, so they were rerun with
`tune --client-procs 8`: same jobs, seeds 1-3, same A800s and vLLM 0.32.0.
`recheck4.py` computes both.

| key | prediction | truth (original) | truth (rerun) | shift | error (original -> rerun) |
|---|---|---|---|---|---|
| BM | 41.12 | 54.51 | 52.64 | -3.4% | -25% -> -22% |
| BN | 20.04 | 21.86 | 21.73 | -0.6% | -8% -> -8% |
| BO | 82.17 | 99.67 | 97.57 | -2.1% | -18% -> -16% |
| BP | 4.41 | 5.04 | 4.95 | -1.7% | -12% -> -11% |

- No rerun request was sent late (largest `client_late` 0.2%), so the original client was not
  the limit at these rates. With one vLLM API process the server saturates first.
- All four truths came out 0.6-3.4% lower. Three rerun means fall inside the original runs'
  seed-to-seed range; BO (97.57) is just below it (98.2-101.5). The consistent sign suggests
  the old client was slightly optimistic, but the effect is small.
- With the rerun truths, set 4 scores 8.4% mean and 8/10 within 15% (was 9.0%, 8/10). The
  verdict does not change, and the 0.5B under-prediction (8-22%) is still the open issue: it
  is the twin, not the measurement.
