# Pre-registration: kvscope twin vs Vidur on Llama-3-8B (2026-12-14)

Committed with both simulators' predictions, before any measurement.

**Question.** On the same scenarios, how close does each simulator get to the measured SLO
capacity of a real vLLM server, and what does each cost to set up?

**Server.** Meta-Llama-3-8B-Instruct, vLLM v0.32.0 with default flags, one A800 80GB per
run.
- This model is new to kvscope: the twin was developed and validated on Qwen2.5. So this is
  also a cross-model holdout for kvscope.
- For Vidur it is a supported model with shipped profiles (meta-llama/Meta-Llama-3-8B,
  A100 80GB). The A800 has the A100 80GB's compute and memory bandwidth; only NVLink
  differs, which does not matter on one GPU.

**Scenarios** ([vidur/scenarios.jsonl](vidur/scenarios.jsonl)). Eight scenarios:
- prompt/output lengths of 256-4096 / 128-512 tokens;
- fixed and lognormal length distributions;
- TTFT SLOs of 0.5-3 s and TPOT SLOs of 25-60 ms;
- one bursty scenario (V6, CV 2).

**Capacity.** The highest request rate at which at least 90% of requests meet both SLOs.

**Predictions.**
- kvscope: `kvscope validate plan` on three 2-minute calibrations of this server
  ([vidur/plan.json](vidur/plan.json)), median of seeds 0 and 1.
- Vidur: commit abae7f6, shipped A100 profiles, the Sarathi scheduler (chunked prefill,
  chunk 8192 = vLLM's token budget, batch cap 512 where Vidur's profiles stop). The same
  bisection rule is used ([vidur_compare.py](vidur_compare.py)). The same length
  distributions are given to Vidur as a length trace drawn with kvscope's sampler, and
  arrivals are Gamma with the scenario's CV
  ([vidur/vidur_predictions.json](vidur/vidur_predictions.json)).

**Truth.** `kvscope validate run` on the committed plan: `kvscope tune` with seeds 1 and 2 per
scenario on a fresh server. The truth for a scenario is the midpoint between the highest
passing and the lowest failing rate, as in every earlier validation.

**Scores.** Every scenario counts; none may be dropped after measuring.
1. Mean absolute percentage error of each simulator.
2. Count of scenarios each gets within 15%.
3. Count of scenarios where kvscope is closer.
4. Setup cost: GPU minutes before the first prediction, and wall time per prediction.

**What would count as a result.**
- kvscope "matches or beats" Vidur if its MAE is no worse than Vidur's.
- It loses if its MAE is worse by more than 5 points.
- Either way the numbers are reported. Known handicap for Vidur, stated now: its profiles
  come from older kernels than vLLM 0.32's, and that is part of what is being compared
  (profiles that age vs a 2-minute calibration of the server as it runs).

**The predictions (req/s), committed now.**

| scenario | kvscope twin | Vidur |
|---|---|---|
| V1 | 5.33 | 5.06 |
| V2 | 10.39 | 10.30 |
| V3 | 3.08 | 2.70 |
| V4 | 6.34 | 8.38 |
| V5 | 1.71 | 1.27 |
| V6 | 4.64 | 4.31 |
| V7 | 3.93 | 3.79 |
| V8 | 5.70 | 7.41 |

kvscope setup: 3 calibrations of 164-165 s each on the A800. Vidur setup: no GPU time;
about 7 min of CPU once to train its runtime predictor, then about 4.5 min of CPU per
scenario on a laptop (8 cores), vs a few seconds per scenario for kvscope.

Timed on the same laptop after committing (a cost, not a prediction): kvscope predicted all 8
scenarios in 38 s (about 5 s each) and reproduced the committed numbers exactly. Vidur took
257-328 s per scenario.
