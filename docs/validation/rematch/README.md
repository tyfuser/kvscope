# Pre-registration: kvscope 0.7.0 vs Vidur, rematch on Llama-3-8B (2026-12-15)

The [first comparison](../vidur-results.md) scored the twin before 0.7.0 dropped its arrival
cost. This rematch scores 0.7.0 on eight new scenarios. Both simulators' predictions were
committed here before any of the scenarios was measured.

**Setup**
- Server: Llama-3-8B-Instruct on vLLM v0.32.0, defaults, one A800 per scenario.
- kvscope 0.7.0: three calibrations from 2026-12-15 00:03-00:13, in this directory.
  `kvscope validate plan` wrote [plan.json](plan.json), which holds the predictions and their
  80% intervals.
- Vidur (commit abae7f6): shipped A100 profiles, Sarathi scheduler, the same length sampler
  and arrivals, via [vidur_compare.py](../vidur_compare.py). Output:
  [vidur_part*.json](.).
- Both sets: [predictions.json](predictions.json).
- Truth: `kvscope validate run`, seeds 1 and 2. Each run's truth is the midpoint between its
  highest passing and lowest failing rate, averaged over the two seeds.

| key | workload | SLO TTFT / TPOT | kvscope [80% interval] | Vidur |
|---|---|---|---|---|
| R1 | 512 / 1024 lognormal | 1 s / 40 ms | 2.89 [2.61-3.19] | 3.39 |
| R2 | 2048 / 128 fixed | 2 s / 50 ms | 3.84 [3.47-4.24] | 2.97 |
| R3 | 1024 / 512 lognormal, CV 2 | 1.5 s / 50 ms | 3.23 [2.92-3.56] | 4.20 |
| R4 | 384 / 192 lognormal | 0.5 s / 25 ms | 10.45 [9.46-11.54] | 11.19 |
| R5 | 6144 / 256 fixed | 4 s / 60 ms | 1.08 [0.98-1.20] | 0.84 |
| R6 | 256 / 768 lognormal | 1 s / 35 ms | 4.74 [4.29-5.23] | 6.10 |
| R7 | 1536 / 384 lognormal | 2 s / 45 ms | 3.47 [3.14-3.83] | 3.14 |
| R8 | 768 / 96 fixed | 0.4 s / 30 ms | 8.58 [7.77-9.48] | 6.50 |

The two simulators disagree by more than 15% on 6 of the 8 scenarios.

**Scoring, as in the first comparison**
- Primary score: mean absolute error over the 8 scenarios.
- Also reported:
  - the count within 15%;
  - which simulator is closer on each scenario;
  - the coverage of kvscope's 80% intervals: about 6 of 8 expected; fewer means the
    intervals are too narrow.

## Result (scored 2026-12-15, [score.py](score.py))

Measured 11:35-13:26 on GPUs 0-7, one scenario per GPU; [runs](runs).

| key | measured | kvscope 0.7.0 | err | 80% interval | Vidur | err |
|---|---|---|---|---|---|---|
| R1 | 3.46 | 2.88 | −16.6% | [2.61-3.19] | 3.39 | −2.0% |
| R2 | 4.49 | 3.84 | −14.5% | [3.47-4.24] | 2.97 | −33.9% |
| R3 | 4.31 | 3.23 | −25.2% | [2.92-3.56] | 4.20 | −2.6% |
| R4 | 10.27 | 10.45 | +1.7% | [9.46-11.54] ✓ | 11.19 | +9.0% |
| R5 | 1.26 | 1.08 | −14.1% | [0.98-1.20] | 0.84 | −33.6% |
| R6 | 5.25 | 4.74 | −9.8% | [4.29-5.23] | 6.10 | +16.2% |
| R7 | 3.46 | 3.47 | +0.2% | [3.14-3.83] ✓ | 3.14 | −9.2% |
| R8 | 8.63 | 8.58 | −0.5% | [7.77-9.48] ✓ | 6.50 | −24.7% |

| | kvscope 0.7.0 | Vidur |
|---|---|---|
| mean absolute error (primary) | **10.3%** | 16.4% |
| within 15% | **6/8** | 4/8 |
| closer | **6/8** | 2/8 |
| signed bias | −9.9% | −10.1% |

**kvscope wins again**: 10.3% vs 16.4% mean error, closer on 6 of 8. Vidur again wins the two
decode-heavy, long-output scenarios (R1, R3) and misses the prompt-heavy ones by about a third
(R2, R5).

**kvscope's 80% intervals failed**: they covered 3 of 8, where about 6 were expected. All
five misses are under-predictions. The calibrations behind these predictions under-predicted
every scenario but one, by 9.9% on average. Calibrations of the same server taken 12 hours
later ([../ctxtable](../ctxtable/README.md)) predict these eight scenarios with a 5.6% mean
error and no bias, using the same model code. So most of the miss is a shift that a whole
calibration session shares. The intervals are built from per-scenario errors of past checks
and do not include it.
That is the next thing to fix: calibrating at separate times and widening the interval by the
spread between sessions.
