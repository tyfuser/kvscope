# Pre-registration: does the large-batch fix hold on fresh scenarios? (2026-12-17)

**Why.** On the RTX PRO 5000 and RTX 5880 Ada the twin missed the 10% bar (13.5% and 10.5%,
[../gpus2](../gpus2/README.md)). The diagnosis ([../engdefaults](../engdefaults/README.md))
found steps at large batches cost more than the twin extrapolated. The fix now in
`src/kvscope/twin.py` does three things:
- it times mixed prefill + decode steps engine-side at batch 16 to 512;
- it measures decode up to the server's batch cap;
- it reads the server's own batch and token limits.

A backtest on the old truths gave 13.5 → 11.4% and 10.5 → 9.9%. Qwen2.5-1.5B got much better
and Llama-3-8B worse. But those truths came from a different session than the new
calibrations, and several variants were tried on them, so that backtest is no test. This round
is the test.

**Targets.** Same hosts, GPUs, vLLM 0.32.0 builds, weights and default flags as gpus2. One GPU
each, shared with another benchmark (blender).

**Scenarios.** 16 new ones, never measured: Llama-3-8B C1-C8, Qwen2.5-7B C2/C3/C5/C8 and
Qwen2.5-1.5B C1/C3/C6/C7 ([scenarios_*.jsonl](.)).
- They span short and long prompts, long outputs (large batches) and one bursty arrival
  process.
- Llama's lognormal lengths stay within its 8192-token context: the generator clips at 4× the
  mean.

**Procedure** ([night.sh](night.sh), from 03:00 +0800 on 2026-12-18, once the host has been idle
for 10 minutes):
1. Three calibrations per model with the code of this commit.
2. Two plans per model, written on the host by [make_plans.py](make_plans.py). Their sha256 is
   logged before any truth is measured.
   - **A** is the twin as it is now.
   - **B** is the twin before the fix, rebuilt from the same calibrations: decode points up to
     batch 256, no engine-timed mixed points, limits 1024/8192.
3. The 16 truths, centred on plan A. Truth is measured as in every earlier round: `kvscope
   validate run`, one seed, one fresh server per scenario, run one at a time. The capacity is
   the midpoint between the highest passing rate and the lowest failing one above it
   (`truth_from_reports`).

Blender is checked every 5 s during every calibration and run. A step that saw it is set aside
and redone, at most 3 tries.

**Criteria, fixed now.** Per target, over its 16 scenarios:
- **A1.** Plan A mean absolute error at most 10%.
- **A2.** At least 12 of 16 truths inside plan A's 80% interval.
- **A3.** Plan A at most 15% per model.
- **H.** Plan A's mean absolute error lower than plan B's.
- Reported either way: bias, per-model errors and B's errors.

**What changes.**
- A1–A3 hold on a target: the README's accuracy table adds it.
- H holds on both and A1 fails: the fix is kept, but those GPUs are listed as not meeting the
  bar, with the remaining error stated.
- H fails on either target: the engine-timed mixed table is taken out of the default fit.

**Expectation, written down now.**
- A beats B on Qwen2.5-1.5B by a wide margin. In a dry run on today's calibrations (not these
  plans), B predicted C7 at 76 req/s and A at 43.
- A and B are within a few points on the 7B and 8B models.
- A will be biased low on Llama-3-8B, as in the backtest.
- A1 is uncertain on the PRO 5000.

## Result (2026-12-18): failed. The engine-timed mixed table is out of the default fit.

Both nights ran clean: no blender seen, no step redone, all 32 truths valid. The plans fetched
back match the sha256 logged before the first truth on both hosts. Scored by
[score.py](score.py) into [score.json](score.json).

| Target | MAE A | MAE B | Bias A | Inside A's 80% | l3 / q7 / q15, A | l3 / q7 / q15, B | A1 | A2 | A3 | H |
|---|---|---|---|---|---|---|---|---|---|---|
| RTX PRO 5000 | 12.1% | **10.8%** | −11.9% | 7/16 | 13.0 / 6.8 / 15.7 | 9.6 / 5.8 / 18.0 | ✗ | ✗ | ✗ | ✗ |
| RTX 5880 Ada | 9.7% | **9.3%** | −4.5% | 11/16 | 9.3 / 8.8 / 11.6 | 9.4 / 8.4 / 10.1 | ✓ | ✗ | ✓ | ✗ |

H failed on both targets, so by the rule above the engine-timed mixed table is no longer fitted
(`TwinModel.fit` leaves `mix_table` empty) and calibration no longer measures it. Neither GPU
joins the README's accuracy table.

The expectation was wrong where it mattered most. On Qwen2.5-1.5B, B over-predicted by up to
27%, as expected, but A over-corrected to 31% under (PRO 5000 C7: truth 62.0, A 42.5, B 77.0).

**Post-hoc, not a test** ([posthoc_variants.py](posthoc_variants.py), same calibrations and
truths). Plan B plus each part of the fix, to see which part did what:

| Variant | PRO 5000 MAE (bias) | 5880 MAE (bias) |
|---|---|---|
| A (all three parts) | 12.1 (−11.9) | 9.7 (−4.5) |
| B (none) | 10.8 (−1.3) | 9.3 (+1.3) |
| B + engine-timed mixed table | 12.1 (−11.8) | 9.9 (−3.5) |
| B + decode to the batch cap | 9.8 (−0.5) | 9.2 (+1.2) |
| B + server limits | 10.8 (−1.3) | 8.9 (+1.2) |
| **A without the mixed table (now the default)** | **9.8 (−0.5)** | **8.5 (+1.0)** |

The mixed table alone accounts for the low bias. Decode to the cap helps on the PRO 5000. Its
default 1024-sequence limit is reached by long-output scenarios, and the twin had extrapolated
past batch 256. The server limits help on the 5880, where vLLM runs 256/2048. What is now the
default is under 10% on both cards here. But it was chosen after seeing these truths, so it
needs its own confirmation on new scenarios before either GPU counts as meeting the bar.
That confirmation, [../engconfirm2](../engconfirm2/README.md), missed the bar on both: 10.2% and 12.2%.
Qwen2.5-1.5B is still at 17% on the PRO 5000.
