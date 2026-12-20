# The decode table already holds some context (2026-12-20)

Post-hoc, not a test. The test is [../engconfirm4](../engconfirm4/README.md), pre-registered before
it ran.

**What was wrong.** The twin's step is `decode(B) + context cost × decode context tokens + …`.
`decode(B)` is measured: B streams of short prompts (40 tokens) decoding 128 to 384 tokens. So
each sequence already reads 100-230 cached tokens in the measured step. The simulator then
charged the context cost on *all* of a sequence's context again, not just the part beyond
that. The context-cost fit already subtracted a reference context. The simulator did not.

At a batch of 140 on the RTX PRO 5000 with Llama-3-8B, that is 140 × 230 tokens × 103 ns ≈ 3 ms
on a 20 ms step. Llama-3-8B reads twice as many KV bytes per token as Qwen2.5-7B (8 KV heads
vs 4), so it pays the most. That is the model the twin under-predicted on that GPU, in all 8
scenarios of [../engconfirm3](../engconfirm3/README.md) (bias −10.9%).

**Fix.** `TwinModel.ctx_ref` holds, for each batch of the decode table, the context per sequence
in its measurement (prompt + half the output). The step charges the context cost only beyond
it (`TwinModel.ctx_term`). The same reference is used in the context-cost fit and in the
mixed-step fit (`_fit_mix_rate`). `KVSCOPE_CTX_REF=0` fits the twin as before, for backtests.

**One scenario, step by step** (engconfirm3 PRO 5000 Llama-3-8B E3, 128 in / 640 out, TPOT SLO 28 ms):

| rate | measured attainment / TPOT p50 | before | after |
|---|---|---|---|
| 6.77 | 1.00 / 23.1 ms | 0.75 / 27.5 ms | 1.00 / 23.4 ms |
| 7.13 | 1.00 / 23.2 ms | 0.05 / 30.7 ms | 1.00 / 25.0 ms |
| 7.50 | 0.35 / 29.1 ms | 0.00 / 56 ms | 0.25 / 32.0 ms |

**Backtest** ([backtest.py](backtest.py), [backtest.json](backtest.json)). Every measured scenario
whose calibrations are in the repo, re-predicted from those calibrations with and without the
fix. "old" reproduces the recorded plans exactly, except three A800 rounds whose calibrations
predate later fit changes.

Two sets of calibrations:

**1. The current calibration code** (with step 6), made 2026-12-20 00:00–01:00 +0800
([../mixstep](../mixstep/README.md)). They are scored against all 63 engconfirm and engconfirm2
truths ([backtest_current_cal.json](backtest_current_cal.json), from `KVSCOPE_CTX_REF=1 python3
../mixstep/backtest.py pro5000c 5880c`). "before" is the mixstep backtest, i.e. the engconfirm3 twin.

| Target | MAE before → after | Bias before → after | Inside 80% | l3 | q7 | q15 |
|---|---|---|---|---|---|---|
| RTX PRO 5000 (32) | 8.5 → **7.4%** | −4.7 → −0.9% | 24 → 27 | 10.8 → 7.9 | 7.8 → 7.3 | 4.7 → 6.7 |
| RTX 5880 Ada (31) | 9.9 → **9.8%** | +1.5 → +4.7% | 23 → 25 | 8.4 → 7.1 | 14.1 → 14.8 | 8.3 → 9.9 |

**2. Each round's own calibrations**, 124 truths in 22 plans ([backtest.json](backtest.json)):

| Plan (truths) | MAE old → ref | Bias old → ref |
|---|---|---|
| engconfirm3 PRO 5000 l3 / q7 / q15 (8/4/4) | 10.9 / 3.8 / 5.8 → **6.9** / 3.7 / 6.2 | −10.9 / −1.3 / +1.4 → −5.5 / −0.3 / +4.7 |
| engconfirm3 5880 l3 / q7 / q15 (8/4/4) | 7.9 / 13.6 / 11.5 → 8.6 / 13.3 / 11.9 | +0.5 / +6.8 / +8.8 → +3.0 / +7.1 / +10.6 |
| gpus2 PRO 5000 l3 / q7 / q15 | 9.4 / 14.0 / 21.0 → **5.5** / 13.6 / 27.3 | |
| gpus2 5880 l3 / q7 / q15 | 8.9 / 10.5 / 13.5 → 9.8 / 12.6 / 16.3 | |
| RTX 5090 l3 / q7 / q15 | 7.9 / 10.0 / 8.4 → 7.9 / 13.2 / 9.3 | |
| A800 confirm l3 / 0.5B (4/4) | 8.5 / 5.3 → **1.9** / 5.9 | |
| A800 Vidur rematch, Vidur round, prefix (8/8/4) | 10.3 / 7.3 / 10.6 → **7.1** / **3.7** / 11.6 | |
| A800 genconfig a / b (8/8) | 4.3 / 6.6 → 5.4 / 8.0 | |
| **All 124** | **9.2 → 8.8%** | −1.0 → +2.4% |

engconfirm3 as a whole: PRO 5000 7.9 → 5.9%, 5880 10.2 → 10.6%.

**What it does and does not do.**
- Llama-3-8B improves wherever it was biased low: on A800 (three rounds), on the RTX PRO 5000
  (two rounds). On the RTX 5090 it is unchanged, and on the RTX 5880 slightly worse.
- Qwen2.5 models move up by a few percent. Where they were already over-predicted (RTX 5090
  Qwen2.5-7B, older RTX PRO 5000 Qwen2.5-1.5B calibrations made without step 6), they get
  worse. The fix is a correction of a double count, not a fit to these truths. The remaining Qwen
  over-prediction is a separate error that this exposes rather than causes.
- Overall it is a small gain. The case for it is that it is correct by construction and
  removes the twin's clearest systematic bias. engconfirm4 tests it on new scenarios.
