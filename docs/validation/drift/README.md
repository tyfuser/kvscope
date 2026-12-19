# Pre-registration: how far do calibration sessions drift? (2026-12-15)

**Why.** In the [rematch](../rematch/README.md) the twin's 80% intervals covered 3 of 8.
- The calibrations behind those predictions (00:03-00:13) under-predicted every scenario but
  one, by 9.9% on average.
- Calibrations taken at 12:37 on the same server, with the same model code, scored 5.6% with no
  bias.

So a whole calibration session can be off by about 10%, and the intervals, built from
per-scenario errors, do not include that.

**Two explanations, and how to tell them apart.**
- (a) Calibration noise: a session measures the server wrongly.
- (b) Server drift: the server really was slower or faster at that time, so the truth
  measured hours later had moved.

Each session therefore also measures R8 on its own container, right after calibrating. If
the session's prediction error moves together with its own R8 measurement, the server drifted
(b). If its R8 holds steady while the prediction moves, the calibration was noisy (a).

**Design.** All runs use Llama-3-8B-Instruct, vLLM v0.32.0 with defaults, on an A800, and
this commit's code (per-batch context cost included). The schedule is
[run_drift.sh](run_drift.sh).

| | |
|---|---|
| rounds | A, B, C, starting about 2 h 15 min apart (a round takes about 40 min, with a 90 min gap) |
| sessions per round | 8, one per GPU (0-7), each in a fresh container |
| calibrations per session | 3 |
| anchor per session | R8 with seeds 1 and 2, on the same container, after calibrating |
| in total | 24 sessions, 72 calibrations, 24 anchors |

**Analysis**

- **Predictions.** For each session s, predict R1-R8 with the median of its 3 calibrations,
  using the settings of [../ctxtable/predict.py](../ctxtable/predict.py).
- **Bias.**
  - Session bias b_s = mean over R1-R8 of log(prediction / rematch truth); the truth is fixed,
    taken from the rematch.
  - Anchor shift a_s = log(session R8 measured / rematch R8 truth).
- **Spreads reported.**
  - Within a session: the SD across its 3 calibrations, per scenario.
  - Between sessions: the SD of b_s, split into the spread between GPUs within a round and
    between round means.
  - The correlation of b_s with a_s.
- **Where the old sessions fall.** The 00:03 session (b = −0.103) and the 12:37 session are
  placed in the distribution of the 24 b_s.

**Hypotheses, fixed now.**
- H1: the SD of b_s across sessions is at least 3%. If so, session drift is real at this size.
- H2: the correlation of b_s with a_s is above 0.5. If so, the drift is mostly in the server
  (b), not in calibration (a).

**What changes as a result.**
- If H1 holds and H2 does not:
  - `twin calibrate` will advise two or more sessions at different times;
  - the interval will add the between-session SD in quadrature, from these 24 sessions.
- If H1 and H2 both hold:
  - the intervals stay as they are;
  - the docs will say that predictions describe the server as it was when it was calibrated,
    and that a server's capacity itself moves by about the measured SD.
- If H1 fails: the 00:03 session was a rare outlier, and it is reported as one.

## Result (2026-12-15, scored against the criteria above)

Rounds A, B and C ran on all 8 GPUs (24 sessions, 72 calibrations). Run `python3 analyze.py`.

| | measured | criterion | verdict |
|---|---|---|---|
| H1: SD of session bias b_s | **1.3%** (mean bias −2.8%) | ≥ 3% | **fails** |
| H2: corr(b_s, a_s) | 0.22 | > 0.5 | fails |

- Between GPUs in a round: SD 1.2%. Between round means (A −2.9%, B −2.2%, C −3.2%): under 1%.
- Within a session (calibration to calibration): SD 2.3%, larger than between sessions.
- The 00:03 session (b = −10.3%) lies below all 24 sessions, about 5.8 SDs from their mean.

**Conclusion.** H1 fails, so, as fixed in advance, the 00:03 session is reported as a rare
outlier, not as typical drift. Calibration on this server is stable across GPUs and across
three rounds spread over the afternoon; the noise that matters is calibration-to-calibration,
which the median of 3 calibrations and the existing interval already cover. Intervals and
`twin calibrate` advice stay unchanged. The small negative mean bias (−2.8%) matches the
under-prediction seen in the rematch.
