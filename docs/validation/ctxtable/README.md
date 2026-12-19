# Pre-registration: context cost per batch size (2026-12-15)

**The change.** The twin charges each decode step a cost per token of context. Until now it
measured that cost at one batch size (32) and used it at every batch size. The new calibration
also measures it at batches 8 and 128, and the twin interpolates between them in log batch
size (`ctx_cost_table`). Old calibrations, which lack the batch-128 point, get the old
behaviour.

**What is known before this test.** Twelve new calibrations (four models × 3, A800,
vLLM 0.32, 2026-12-15 12:37-12:48) were scored on the 38 measured scenarios of
`twin_bench.py`, with and without the table:

| set | flat MAE | table MAE | flat signed | table signed |
|---|---|---|---|---|
| h2 (0.5B) | 8.6% | 8.6% | −3.4% | −3.4% |
| h3 (1.5B) | 8.7% | 8.7% | +0.1% | +0.1% |
| h4 (7B) | 6.8% | 6.9% | −1.1% | −0.8% |
| llama (V1-V8) | 5.7% | 4.7% | +3.5% | +1.1% |
| all 38 | 7.6% | 7.4% | | |

9 of 38 predictions move by more than 0.5%. Most of them are Llama decode-heavy scenarios,
where the flat cost over-predicted (V1 +14.2% → +10.8%, V3 +10.0% → +6.1%). The other sets
barely change. These scenarios were also used to design the change, so the numbers above are
in-sample.

**The test.** These are the eight rematch scenarios R1-R8 on Llama-3-8B
([../rematch](../rematch/README.md)). Seven of them were measured on the A800 when these
predictions were written, but their results had not been copied off the server or looked at.
The rematch truth is used unchanged: seeds 1 and 2, the midpoint between the highest passing
and the lowest failing rate.

- Calibrations: [l3cal1-3.json](.), from this commit's code (`ctx_cost_table` present).
- Predictions: [predict.py](predict.py) → [predictions.json](predictions.json), median of the
  three calibrations, no correction factor, for both variants.

**Decision rule.**
- Adopt the table if its mean absolute error on R1-R8 is lower than the flat variant's on the
  same calibrations.
- Otherwise, record it here as not adopted and remove the table.
- Also reported: the signed bias of each variant, and each variant against the 0.7.0
  predictions in the rematch (other calibrations, so session-to-session noise is part of that
  difference).

## Predictions

| key | table | flat | 0.7.0 in the rematch |
|---|---|---|---|
| R1 | 3.43 | 3.33 | 2.88 |
| R2 | 3.95 | 4.11 | 3.84 |
| R3 | 4.21 | 4.26 | 3.23 |
| R4 | 10.71 | 11.12 | 10.45 |
| R5 | 1.09 | 1.15 | 1.08 |
| R6 | 5.37 | 5.37 | 4.74 |
| R7 | 3.48 | 3.74 | 3.47 |
| R8 | 8.70 | 8.98 | 8.58 |

These calibrations predict higher than the 0.7.0 ones on every scenario, by up to 32% (R3),
with or without the table. That gap is between calibration sessions, not between the two
variants, and the result will say which session was closer.

## Result (scored 2026-12-15): adopted

Truth from the rematch runs ([../rematch/runs](../rematch/runs)).

| key | measured | table | flat |
|---|---|---|---|
| R1 | 3.46 | −1.0% | −3.8% |
| R2 | 4.49 | −12.0% | −8.4% |
| R3 | 4.31 | −2.4% | −1.3% |
| R4 | 10.27 | +4.3% | +8.3% |
| R5 | 1.26 | −13.1% | −9.0% |
| R6 | 5.25 | +2.1% | +2.1% |
| R7 | 3.46 | +0.5% | +8.0% |
| R8 | 8.63 | +0.8% | +4.1% |

| | table | flat | 0.7.0 (00:03 calibrations) | Vidur |
|---|---|---|---|---|
| mean absolute error | **4.5%** | 5.6% | 10.3% | 16.4% |
| signed bias | −2.6% | 0.0% | −9.9% | −10.1% |
| within 15% | 8/8 | 8/8 | 6/8 | 4/8 |

- **Decision:** the table's mean error is lower (4.5% vs 5.6%), so it is adopted.
  - It is right where it was meant to help: the decode-heavy scenarios with large batches
    (R4 +8.3% → +4.3%, R7 +8.0% → +0.5%).
  - It costs a few points on the two prompt-heavy ones (R2, R5), where batches are small and
    the interpolation lowers capacity a little.
- **The larger effect is the calibration session.**
  - The same model code with the 00:03 calibrations scores 10.3%; with these 12:37 ones it
    scores 5.6%. Only the calibrations changed.
  - A whole session can sit about 10% off. See the rematch result.
