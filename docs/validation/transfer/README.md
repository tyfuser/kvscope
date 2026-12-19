# Carrying a calibration to another model: leave-one-model-out (retrospective, 2026-12-15)

`kvscope.transfer` rescales a calibrated twin to another model (and, untested, another GPU)
by roofline ratios. This check is **retrospective, not pre-registered**. The 38 scenarios of
`twin_bench.py` and their measured truths already existed. The method was written before
this run, but the results below will guide changes to it. A pre-registered round on a model
not used here comes next.

**How:** each model's scenarios are predicted from another model's three calibrations,
carried over with that model's `config.json` (in [configs/](configs/)). Everything else is
as in `twin_bench.py`:

```bash
TWIN_DATA=... python docs/validation/twin_bench.py --from nearest --json results/lomo_nearest.json
```

**Results:** mean absolute error by target model, signed bias in brackets.

| target | own calibration | from nearest model | from Qwen2.5-7B | from Llama-3-8B |
|---|---|---|---|---|
| Qwen2.5-0.5B (11 scenarios) | 8.3% (-7.6) | 9.2% (-4.3), from 1.5B | 36.2% (-36.2) | 45.0% (-45.0) |
| Qwen2.5-1.5B (12) | 9.1% (+0.6) | 28.5% (-28.5), from 0.5B | 12.8% (-8.4) | 18.6% (-15.0) |
| Qwen2.5-7B (7) | 4.3% (-1.6) | 3.9% (-1.7), from Llama-3-8B | (own) | 3.9% (-1.7) |
| Llama-3-8B (8) | 7.3% (-5.5) | 6.3% (-3.7), from 7B | 6.3% (-3.7) | (own) |

**What this says:**
- **Between the two 7-8B models, transfer is as good as calibrating.** That holds in both
  directions, across model families (Qwen2.5 and Llama-3) and attention layouts (4 vs 8 KV
  heads).
- **From a large model to a small one, it under-predicts badly.** The small models run at a
  CPU pace: per-step host work is a large part of their step. The transfer keeps the source's
  host-side costs, but those were measured on a different model. See the diagnosis below.
- **1.5B from 0.5B under-predicts by 28%.** This is the same problem in the other direction:
  0.5B's CPU-paced costs are carried over to a model that is less CPU-bound.

**Diagnosis:** see [diag_fe.py](diag_fe.py), filled in when it finishes.
