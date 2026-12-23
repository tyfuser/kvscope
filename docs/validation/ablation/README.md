# Ablation and simple baselines (2026-12-21)

**What this is.** A backtest, not a validation. All 156 truths whose calibrations are in the repo,
on four GPUs (A800, RTX 5090, RTX PRO 5000, RTX 5880 Ada), are re-predicted from those same
calibrations ([ablation.py](ablation.py), output in [ablation_output.txt](ablation_output.txt)).
Several of the twin's parts were added after looking at earlier rounds, so the full twin's number
here is somewhat flattering. The pre-registered results are in the README's accuracy table.

## Which parts of the twin matter

Each row removes one part from the default twin and keeps the rest.

| Variant | Mean error | Median | Bias | Within 15% |
|---|---|---|---|---|
| **Full twin** (default) | **8.5%** | 6.7% | +2.7% | 129 / 156 |
| No extra cost for mixed steps (a step that also prefills = decode + prefill) | **19.1%** | 13.6% | +16.7% | 81 |
| Prefill cost linear in tokens (no measured table) | 8.8% | 6.8% | −4.9% | 131 |
| No API-server / CPU time | 8.7% | 6.8% | +3.3% | 127 |
| Decode context charged twice (no `ctx_ref`, the twin before 2026-12-20) | 8.6% | 7.3% | −0.7% | 133 |
| One context cost for every batch (no `ctx_cost_table`) | 8.3% | 6.8% | +3.1% | 130 |

By GPU (mean error):

| Variant | A800 (44) | RTX 5090 (16) | PRO 5000 (48) | RTX 5880 (48) |
|---|---|---|---|---|
| Full | 6.2 | 9.6 | 8.0 | 10.7 |
| No mixed-step cost | 14.0 | 19.3 | 22.4 | 20.5 |
| Linear prefill | 9.5 | 7.1 | 9.9 | 7.7 |
| No CPU time | 6.8 | 9.5 | 8.0 | 10.8 |
| No `ctx_ref` | 7.4 | 8.5 | 9.0 | 9.3 |
| No `ctx_cost_table` | 5.9 | 9.5 | 7.5 | 10.9 |

**Findings.**
- **Only one part is decisive: what a mixed step costs.** That means a step that decodes and also
  prefills new prompts. Removing it more than doubles the error on every GPU, and the twin then
  over-predicts by 17%.
- **The other parts each move the total by 0.3 points or less, within the noise of the truths.**
  Their effect also differs by GPU:
  - the measured prefill table helps on the A800 and PRO 5000 but hurts on the 5090 and 5880;
  - `ctx_ref` helps on the A800 and PRO 5000 but not on the 5090 and 5880;
  - the per-batch context cost helps nowhere overall.

  Each was adopted on the strength of a pre-registered round on particular hardware. This table
  says none of them generalises strongly. They are candidates for simplifying the model.

## Simplified twins

Weak parts removed together ([simplify.txt](simplify.txt)):

| Variant | Mean error | Bias | A800 | RTX 5090 | PRO 5000 | RTX 5880 |
|---|---|---|---|---|---|---|
| Full twin | 8.5% | +2.7% | 6.2 | 9.6 | 8.0 | 10.7 |
| No `ctx_ref`, no `ctx_cost_table` | **8.3%** | +0.3% | 7.1 | 8.7 | 7.7 | 9.8 |
| ... and no CPU time | 8.4% | +0.6% | 7.5 | 8.7 | 7.8 | 9.8 |
| ... and linear prefill | 9.6% | −7.2% | 10.7 | 7.5 | 11.2 | 7.8 |

The first simplification is as good as the full twin in the backtest. It is tested as plan C of
[engconfirm5](../engconfirm5/README.md), added before that round started.

## Against simple formulas

The same calibrated costs, without the simulator:
- **Throughput bound:** the largest batch whose decode step meets the TPOT SLO. Each request
  costs its prefill plus its share of the decode steps; capacity is 1 over that. This is the usual
  back-of-envelope estimate.
- **Decode only:** the same, ignoring prefill.

| Method | Mean error | Within 15% |
|---|---|---|
| Twin | **8.5%** | 129 / 156 |
| Throughput bound | 67.7% (always too high) | 4 |
| Throughput bound × the best single factor (0.60), fitted on these same truths | 17.9% | 82 |
| Decode only | 325% | 0 |
| Decode only × its best factor (0.18) | 53.9% | 15 |
| Twin × its best factor (0.97), for comparison | 8.1% | 139 |

**Finding.** Formulas from the same measurements over-predict badly, because they ignore queueing,
latency percentiles and the cost of steps that mix decode and prefill. They stay at twice the
twin's error even with a correction factor fitted on the answers, which no user could have in
advance. The simulator is what earns the accuracy.

**Not covered here:** Vidur on the 16 Llama-3-8B scenarios where it was run
([../vidur-results.md](../vidur-results.md); the README gives 10.0% against 13.0% and 10.3% against 16.4%).
