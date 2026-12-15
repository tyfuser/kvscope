# Does a twin prediction make `tune` faster? (2026-12-12)

Hypothesis: the closed-loop probe exists only to pick the sweep's rates. Starting the sweep at
0.75-1.25x of the twin's prediction (`tune --twin`) should skip the probe and need fewer rates.

Setup: four held-out-4 scenarios, vLLM 0.32 on one A800 each, plain and guided runs at the
same time on separate GPUs, `--client-procs 8`, calibrations `v2cal{1,2,3}`.

| scenario | plain: total / sweep | guided: total / sweep | answer plain / guided | twin predicted |
|---|---|---|---|---|
| BK 7B 512/512 | 1495 s / 573 s | 1341 s / 577 s | 7.66 / 7.87 | 8.29 |
| BM 0.5B 1024/256 | 251 s / 122 s | 803 s / 227 s | 53.14 / 49.86 | 41.12 |
| BQ 1.5B 256/128 | 265 s / 146 s | 462 s / 110 s | 91.01 / 88.00 | 92.63 |
| BR 1.5B 2048/256 | 441 s / 177 s | 663 s / 174 s | 15.98 / 15.58 | 15.58 |

"sweep" is the sum of measured windows; the rest is warm-up per rate, the probe (plain) or
the prediction (guided: 3-7 min here, run before the fix below).

Result: no. The time goes to the rates near the knee, whichever way the sweep got there:
adaptive windows that run long (up to 90 s, often undecided) and the long confirmation runs.
The probe it replaces costs 1-2 min on small models. Where the prediction was low (BM, -23%)
the guided sweep needed extra rates upward and took longer.

Kept from this: `predict_capacity` now stops at the first seed that settles a rate (an
unstable run, or attainment too low for the mean to reach the target). Same predictions to
the last digit, about 2x faster, and several calibrations are predicted in parallel.
The `tune --twin` option was not merged; it is on branch feat/twin-guided-tune (b55c03a). Raw reports: res/guided on the A800.
