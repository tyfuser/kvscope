# Pre-registration: does dropping the twin's arrival cost hold up? (2026-12-15)

[twin-bench.md](../twin-bench.md) found, post hoc, that dropping `arrival_cost` lowers the
twin's error on every measured set. This is the test that decides whether to adopt it.
Everything below was committed before any of these scenarios was measured.

- Servers: vLLM v0.32.0 defaults, one A800 each.
  - Llama-3-8B-Instruct: C1-C4.
  - Qwen2.5-0.5B-Instruct: C5-C8.
- Calibrations: the fresh ones from 2026-12-15 00:03-00:13, 3 per model, in this directory.
- Scenarios: [scenarios_l3.jsonl](scenarios_l3.jsonl), [scenarios_05b.jsonl](scenarios_05b.jsonl).
  - None was measured before.
  - They were picked where the two variants disagree: short requests at high rates, where
    the arrival cost matters. On the 7B model it is about 0, so the variants agree there.
- Predictions: [predictions.json](predictions.json), from [predict.py](predict.py).
  - Each is the median of 3 calibrations, seeds (0, 1), 1500 requests: the same settings as
    twin_bench.py.
  - The `validate` plans (plan_*.json) carry the base model's numbers, the same within
    rounding, and its 80% intervals.
- Truth: `kvscope validate run`, seeds 1 and 2. Each run's truth is the midpoint between the
  highest passing and lowest failing rate, averaged over the two seeds.

| key | server | workload | SLO TTFT / TPOT | base | no arrival cost | difference |
|---|---|---|---|---|---|---|
| C1 | Llama-3-8B | 256 / 128 lognormal | 0.5 s / 30 ms | 16.50 | 18.94 | +15% |
| C2 | Llama-3-8B | 128 / 512 lognormal | 1 s / 40 ms | 8.59 | 8.95 | +4% |
| C3 | Llama-3-8B | 512 / 256 lognormal, CV 1.5 | 1 s / 35 ms | 8.24 | 8.24 | 0% |
| C4 | Llama-3-8B | 1024 / 128 fixed | 1 s / 30 ms | 5.84 | 5.89 | +1% |
| C5 | 0.5B | 256 / 128 lognormal | 0.5 s / 15 ms | 120.96 | 132.47 | +10% |
| C6 | 0.5B | 128 / 512 lognormal | 0.5 s / 20 ms | 43.20 | 46.44 | +7% |
| C7 | 0.5B | 512 / 64 fixed | 0.3 s / 20 ms | 135.67 | 156.82 | +16% |
| C8 | 0.5B | 1024 / 256 lognormal | 1 s / 25 ms | 44.11 | 46.44 | +5% |

**Decision rule.** Adopt "no arrival cost" as the default only if both of these hold:
1. its mean absolute error over the 8 scenarios is at least 1 point lower than the base
   model's;
2. its MAE is at most 12%.

Otherwise keep the base model and record the result in twin-bench.md either way.

Also reported, not decisive:
- the count within 15% for each variant;
- which variant is closer per scenario;
- the base plans' 80% interval coverage.

## Result (2026-12-15, measured 01:59-02:47): PASSED, adopted

| key | measured | runs [pass, fail] | base | error | no arrival cost | error | closer | in base 80% interval |
|---|---|---|---|---|---|---|---|---|
| C1 | 20.36 | [20.41, 21.31] [19.41, 20.30] | 16.50 | -19.0% | 18.94 | -7.0% | no arrival | no |
| C2 | 10.59 | [10.16, 10.50] [10.46, 11.24] | 8.59 | -18.9% | 8.95 | -15.5% | no arrival | no |
| C3 | 8.78 | [8.47, 8.86] [8.70, 9.11] | 8.24 | -6.2% | 8.24 | -6.2% | tie | yes |
| C4 | 6.22 | [6.37, 6.64] [5.80, 6.08] | 5.84 | -6.2% | 5.89 | -5.3% | no arrival | yes |
| C5 | 139.02 | [139.09, 149.52] [131.28, 136.20] | 120.96 | -13.0% | 132.47 | -4.7% | no arrival | no |
| C6 | 49.14 | [48.47, 50.17] [48.07, 49.87] | 43.20 | -12.1% | 46.44 | -5.5% | no arrival | yes |
| C7 | 153.75 | [154.09, 160.10] [147.01, 153.79] | 135.67 | -11.8% | 156.82 | +2.0% | no arrival | yes |
| C8 | 51.10 | [50.94, 52.85] [49.37, 51.22] | 44.10 | -13.7% | 46.44 | -9.1% | no arrival | no |

| | base | no arrival cost |
|---|---|---|
| mean absolute error | 12.6% | **6.9%** |
| within 15% | 6/8 | 7/8 |
| closer | 0 | **7** (1 tie) |

The decision rule (MAE at least 1 point lower, at most 12%) holds, so `TwinModel.fit` no
longer charges an arrival cost. It still under-predicts on balance: 7 of 8 are low, and
C2, the decode-heavy one, is the worst at -15.5%.

The base model's 80% intervals covered only 4 of 8. The built-in intervals
(`validation.BUILTIN`) now come from checks of the model as it is:
- these 8 scenarios;
- the 8 earlier 7B checks, whose calibrations fitted an arrival cost of about 0, so the
  change leaves their predictions unchanged.

Raw tune reports: [runs/](runs).
