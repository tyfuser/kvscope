# Results: capacity under bursty arrivals (2026-12-14)

Pre-registration: [burst-prereg.md](burst-prereg.md), committed before these runs (972f755).
24 runs on A800s, vLLM v0.32.0 defaults, `kvscope tune --client-procs 8 --max-duration 180`,
seeds 1 and 2. Arrivals come from one Gamma schedule dealt round-robin to the 8 client
processes, so the server sees the scheduled burstiness (a per-process schedule would have
merged back toward Poisson). Scored with `evalburst.py`.

## Measured (req/s; truth = mean over seeds of the midpoint of [last pass, first fail])

| key | scenario | CV 1 | CV 2 | CV 3 | CV 3 vs CV 1 |
|---|---|---|---|---|---|
| U1 | 7B 1024/256 lognormal | 7.10 (7.10, 7.10) | 7.15 (7.43, 6.87) | 4.45 (3.90, 5.00) | **-37%** |
| U2 | 7B 512/512 lognormal | 7.83 (7.66, 8.00) | 8.23 (8.84, 7.61) | 7.65 (7.66, 7.63) | -2% |
| U3 | 1.5B 256/128 lognormal | 87.29 (89.50, 85.09) | 90.44 (91.81, 89.08) | 86.13 (86.58, 85.69) | -1% |
| U4 | 1.5B 2048/256 fixed | 15.71 (15.72, 15.70) | 17.06 (16.37, 17.75) | 16.38 (17.12, 15.64) | +4% |

## Against the bars

| bar | needed | result | |
|---|---|---|---|
| 1. CV 3 at least 5% below CV 1 | 3 of 4 | 1 of 4 (U1) | **fail** |
| 2. predicted change within ±10 points of measured | 6 of 8 | 4 of 8 | **fail** |
| 3. mean absolute error of the 8 bursty points | ≤ 15% | 13.0% | pass |

Bar 2 point by point (predicted vs measured change from CV 1): U1 -8/+1 ✓, -54/-37 ✗;
U2 -2/+5 ✓, -9/-2 ✓; U3 -1/+4 ✓, -12/-1 ✗ (10.7 points); U4 -24/+9 ✗, -29/+4 ✗.

## What this says

- **The finding we expected is mostly wrong.** Bursty arrivals at the same mean rate did not
  cost capacity in 3 of 4 scenarios, up to CV 3. A Poisson load test did not overstate what
  these servers sustain, except for one: 7B with long lognormal prompts lost 37% at CV 3 (but
  nothing at CV 2). CV 2 measured slightly *above* CV 1 in all four; that is within
  run-to-run noise (the seeds differ by up to 1.4 req/s on 7B), not a real gain.
- **The twin is too pessimistic about bursts.** It got the direction and rough size right
  where bursts matter (U1: -54% predicted, -37% measured) and wrong where they do not, worst
  on long fixed prompts (U4: -29% predicted, +4% measured). One hypothesis, not tested: the
  twin serializes the prefills of a burst more than vLLM's chunked prefill does, so it
  overstates the TTFT a burst causes. Bursty predictions stay labeled experimental; the
  report's "bursty loss" tile should be read as an upper bound.
- Bar 3 passing is mostly the CV 1-like cases being easy; it does not rescue bar 2.
