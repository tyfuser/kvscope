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
