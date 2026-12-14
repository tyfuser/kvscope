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

The term is not noise. Llama's three calibrations give 1.33-1.52e-7 s per token.

What is wrong is its form: a single coefficient on batch x context, fitted from two points:
- one at batch 16 with short contexts;
- one at batch 32 with 2048-token contexts.

V4 runs about 90 sequences at about 600 tokens each. That is inside the fitted range of
batch x context, but at a much shorter context per sequence. The likely fix is in
calibration:
- add a mixed-step point at a medium context (e.g. batch 64 x 512 tokens);
- fit the penalty against context per sequence, not just the product.

That needs new calibrations to test, so it is the next step, not a change made here.
