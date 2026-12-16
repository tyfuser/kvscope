# Pre-registration: do Qwen's default sampling parameters make the twin over-predict? (2026-12-16)

**Why.** Across both GPUs the twin over-predicts Qwen2.5 and not Llama-3-8B: on the RTX 5090
Qwen2.5-7B +10.0% (4 of 4 over) and 1.5B +8.4% (4 of 4) against Llama-3-8B -2.8% (3 of 8
over); on the A800 Qwen2.5-7B +4.0% (7 of 8 over) against Llama-3-8B -6.4% (8 of 24). One
difference: Qwen's `generation_config.json` sets request defaults that vLLM applies to every
request (7B: repetition_penalty 1.05, top_k 20, top_p 0.8, temperature 0.7); kvscope's
requests set only temperature 0, so the repetition penalty stays on. Llama-3's has no penalty.
The penalty adds sampler work every step that may grow with something the calibration does
not vary the way real workloads do.

**Design.** A800, vLLM 0.32.0 (docker image), Qwen2.5-7B-Instruct, TP=1, default flags but
one: arm **a** as is; arm **b** with `--generation-config vllm` (no model defaults: no penalty).
Each arm: three calibrations on fresh servers ([run_cal.sh](run_cal.sh)); predictions for
the 8 Vidur-rematch scenarios R1-R8 ([scenarios.jsonl](scenarios.jsonl)) committed before
truths ([make_plans.py](make_plans.py)); truths with `validate run`, 1 seed, a fresh server
per scenario started like its arm's calibrations ([run_truth.sh](run_truth.sh)).

**Hypothesis, fixed now.**
- **H1.** Arm b's mean signed error (predicted / measured - 1) is at least 5 points lower than
  arm a's: the default sampling parameters explain most of the Qwen over-prediction.
- Reported either way: both arms' mean absolute error, per-scenario errors, the measured
  capacities of a vs b (what the penalty costs a real server), and calibration step times.

**What changes.**
- H1 holds: the cause is located, not fixed. A follow-up makes the calibration capture the
  penalty's cost the way it scales in real workloads; that fix needs its own check.
- H1 fails: the default sampling parameters are ruled out as the cause; the Qwen bias stays
  unexplained and documented.

## Predictions

From each arm's three calibrations ([cal/](cal/)), committed before any truth (req/s):

| scenario | workload | arm a (defaults) | arm b (--generation-config vllm) |
|---|---|---|---|
| R1 | 512 in / 1024 out tokens (lognormal) | 4.95 | 5.03 |
| R2 | 2048 in / 128 out tokens (fixed) | 4.72 | 4.88 |
| R3 | 1024 in / 512 out tokens (lognormal), bursty arrivals (CV 2) | 5.60 | 6.14 |
| R4 | 384 in / 192 out tokens (lognormal) | 13.80 | 14.74 |
| R5 | 6144 in / 256 out tokens (fixed) | 1.44 | 1.42 |
| R6 | 256 in / 768 out tokens (lognormal) | 7.67 | 7.90 |
| R7 | 1536 in / 384 out tokens (lognormal) | 4.75 | 4.92 |
| R8 | 768 in / 96 out tokens (fixed) | 10.36 | 10.47 |

Plan files (sha256, first 12): plan_a 5d70e8729ebd, plan_b 0149db8d8a73. The calibrations
differ little: decode at batch 256 took 24.7 ms (a) and 24.0 ms (b) in the first pair.

## Result

Not run yet.
