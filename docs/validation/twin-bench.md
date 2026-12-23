# Twin benchmark: every measured scenario, one command

`docs/validation/twin_bench.py` scores the twin, or a variant of it, on all scenarios with
measured truth.

| set | model | n | note |
|---|---|---|---|
| h2 | Qwen2.5 0.5B/1.5B/7B | 10 | scored while the twin was developed (training-ish) |
| h3 | Qwen2.5 0.5B/1.5B/7B | 10 | scored while the twin was developed (training-ish) |
| h4 | Qwen2.5 0.5B/1.5B/7B | 10 | held out ([holdout4](holdout4-results.md)) |
| llama | Llama-3-8B | 8 | the [Vidur comparison](vidur-prereg.md); never used for development |

A change to the twin should not land unless it holds up on every set. One that helps one
set and hurts another fits that set, not the server.

## 2026-12-14: why the twin under-predicts decode-heavy load on Llama (V4: -20%)

On V4 (256 in / 512 out, TPOT SLO 30 ms), the twin's TPOT runs about 10% above the measured
TPOT at moderate load:
- at 6.84 req/s, p50 is 28.5 ms in the twin and 23.0 ms measured;
- its p90/p50 spread is 1.13, against 1.05 measured;
- it holds more requests at once (91 vs 80).

Together these move its knee to a lower rate.

Removing one term at a time showed where the excess comes from. The term is `ctx_mixed`:
the extra decode-attention cost per context token in a step that also prefills. Without
it, V4's p50 TPOT drops to 25.3 / 28.8 / 29.3 ms at 6.84 / 7.44 / 8.04 req/s; measured is
23.0 / 24.9 / 29.0.

Scored on everything (arrival cost refitted in each variant, since it absorbs what
`ctx_mixed` leaves out):

| variant | h2 | h3 | h4 | llama | all |
|---|---|---|---|---|---|
| base | 10.6% | 8.5% | 9.0% | 9.8% | 9.5% |
| no ctx_mixed | 14.4% | 20.6% | 16.8% (max 70%) | **7.6%** | 15.2% |
| half ctx_mixed | 9.8% | 9.7% | 10.4% | 8.3% | 9.6% |

(Mean absolute error; llama with 7 scenarios at 2 seeds and V8 at 1 at the time of writing.)

**Kept: base.** Dropping the term is what V4 alone suggests, and it would have been
overfitting: Qwen needs the term.

## 2026-12-15: the shape of the mixed-step term, and the arrival cost

**Probe.** Llama-3-8B, batch 64, background contexts of 150 / 550 / 2100 tokens. A 264- or
1032-token prompt was injected into each. Values are ms:

| decode context | step without prefill | extra, 264-token prompt | extra, 1032-token prompt |
|---|---|---|---|
| ~150-210 | 14.9 | 14.7 | 63.5 |
| ~540-600 | 17.0 | 17.9 | 65.7 |
| ~2075-2120 | 25.0 | 36.8 | 86.8 |

The extra cost a prefill adds does not depend on the prompt's length. It does depend on the
decodes' context, and convexly: about 1e-7 s per token up to 550, and 2e-7 beyond.

The twin's per-step model matches the probe within 1-2 ms at short and medium contexts.

**Tried: a convex mixed term.** Calibration got a batch-64 x 512-token point, and the line
was bent down between the calibrated points. On a fresh set of calibrations (3 per model,
the medium point added), the medium point fell on the old line, and nothing changed
(MAE 8.3% both ways). Not adopted.

An earlier form of it was worse: h3 15.9%. It measured the medium point against the
batch-16 reference, so it read the batch effect as a context effect.

**Found: the arrival cost.** `arrival_cost` charges each newcomer's step a stall beyond
its measured prefill, fitted from one busy-engine sample. Setting it to 0:

| calibrations | variant | h2 | h3 | h4 | llama | all |
|---|---|---|---|---|---|---|
| original | base | 10.6% | 8.5% | 9.0% | 9.8% | 9.5% |
| original | no arrival cost | 9.8% | 7.4% | **5.9%** | 7.3% | **7.6%** |
| fresh (12-15) | base | 9.8% | 7.6% | 8.0% | 7.8% | 8.3% |
| fresh (12-15) | no arrival cost | 8.1% | 7.3% | 6.3% | 6.8% | **7.1%** |
| fresh (12-15) | half the arrival cost | — | 7.3% | 6.9% | 6.8% | 7.5% |

It improves every set on both calibration batches. The fitted cost is large where it
matters: 2.0-2.5 ms on 0.5B and 4-8 ms on Llama-3-8B (about 0 on Qwen-7B). The biggest moves:
- BO: -18% → -3%;
- BM: -25% → -16%;
- BC: -11% → +4%;
- V2: -10% → -2%;
- V8: -16% → -10%.

The finding was post hoc: chosen after seeing all 38 truths. **It then passed the
pre-registered confirmation in [confirm/](confirm/) and is the default now:** on 8 new
scenarios, MAE was 6.9% against 12.6%, closer in 7 of 8.

The calibration-to-calibration spread is itself large. On the same servers, fresh
calibrations moved Llama's MAE from 9.8% to 7.8% with no model change.

## 2026-12-15: decode context counted twice? (not adopted)

The decode table is measured with short prompts: about 150 tokens of context per
sequence (`ctx_short`). The simulator charges `ctx_cost` on each sequence's full context,
so in principle it counts those ~150 tokens twice: about 1.3 ms at batch 90.

Charging only context beyond `ctx_short`:

| calibrations | before | after | Llama | signed mean error |
|---|---|---|---|---|
| original | 7.6% | 7.4% | 7.3% → 4.8% (8/8 within 15%) | −3.5% → −1.3% |
| fresh (12-15) | 7.1% | 7.5% | 6.8% → 5.6% | |

It fixes most of the twin's low bias, and Llama's decode-heavy V4 goes from −16% to −7%.

It also pushes 7B/1.5B Qwen scenarios over the truth: BT +5% → +12%, BG +6% → +11%,
BK +2% → +8%. Over-prediction is the costly direction (too few replicas), and the change
does not help every set, so it is not adopted.

The likely reason: on Qwen, the decode table's large-batch points (384 output tokens) and
the batch-32 context points disagree about how much context costs. A per-batch context
cost would need a large-batch long-context calibration point. That is the next experiment.
