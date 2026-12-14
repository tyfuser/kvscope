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
