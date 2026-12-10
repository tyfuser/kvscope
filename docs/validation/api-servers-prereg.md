# kvscope twin: predicting `--api-server-count` (pre-registered)

Written 2026-12-10, before any of these scenarios was measured. (One probe run at a different
workload, 0.5B 1024/256 with two API servers, checked only that `tune` works against a
multi-process front end. That workload is not in the table below.)

- **Question:** vLLM can run its HTTP/front-end work in N processes (`--api-server-count`).
  Profiling showed that one API process saturates a core on small models. Does adding
  processes raise capacity, and can the twin say when?
- **Model:** branch feat/api-servers. The API server is the same queue as before, now one per
  process: each process takes an even share of the requests and pays its own per-step cost
  for their output. Calibration stays the same, done with one process (v2cal1-3).
  Prediction = median over the three calibrations.
- **Truth:** `kvscope tune` with `--api-server-count` 1, 2 and 4, seeds 1-2, one A800 each,
  vLLM 0.32.0. Truth = mean over the runs of the midpoint of [last pass, first fail].
- **Bars, stated in advance:**
  1. Absolute: mean |err| <= 10% and >= 15/18 within +-15%.
  2. Direction: for each scenario, a measured gain from 1 to 2 processes of >= 10% if and
     only if the twin predicts one. Only PA is predicted to gain (+15%). PD is the borderline
     case (+7%).
- **The twin's claim:** more API processes help only small models serving short requests at
  high rates. Beyond 2 processes nothing more is gained, because the engine's CPU is the next
  limit.

| key | model | workload | SLO TTFT / TPOT | x1 | x2 | x4 |
|---|---|---|---|---|---|---|
| PA | 0.5B | 128 / 128 fixed | 0.5 s / 15 ms | 133.72 [131.99-136.38] | 153.72 [142.97-161.48] | 153.72 [142.97-160.54] |
| PB | 0.5B | 512 / 128 fixed | 2 s / 100 ms | 122.32 [113.82-124.97] | 122.32 [113.82-131.99] | 122.32 [113.82-131.99] |
| PC | 0.5B | 768 / 192 lognormal | 1 s / 25 ms | 59.83 [55.52-63.34] | 59.68 [55.52-63.34] | 59.68 [55.52-63.34] |
| PD | 0.5B | 64 / 256 fixed | 0.5 s / 20 ms | 78.03 [76.11-86.82] | 83.66 [77.27-88.23] | 83.66 [77.27-88.23] |
| PE | 1.5B | 128 / 128 fixed | 0.5 s / 20 ms | 130.32 [124.62-134.12] | 132.87 [124.62-133.01] | 132.87 [124.62-133.01] |
| PF | 7B | 256 / 128 fixed | 0.5 s / 30 ms | 25.02 [24.88-25.67] | 25.02 [24.88-25.67] | 25.02 [24.88-25.67] |

Computed with `evalapi.py` (jobs: `api_jobs.txt`) and committed before the first truth run.
