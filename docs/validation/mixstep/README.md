# Backtest: the mixed-step cost on the new GPUs (2026-12-20)

Post-hoc, not a test. The test is [../engconfirm3](../engconfirm3/README.md), pre-registered before
it ran.

**What changed.** Calibration step 6 now measures mixed steps on a busy engine. The twin charges
what they cost beyond the parts it already had, per token of decode context, growing with batch
(`mix_ctx_table`; diagnosis in [../frontend](../frontend/README.md)).

**Calibrations.** Three per model on each GPU with the final code, 2026-12-20 00:00-01:00 +0800,
blender checked every 5 s and never seen ([cal.sh](cal.sh)): `pro5000c/cal/` and `5880c/cal/`.
- `pro5000/` and `5880/` hold earlier ones from the development of step 6, with an injection
  rate that flooded the 7B and 8B models with prompts. The fit leaves those points out.
- A third set (`pro5000b`) was stopped part-way and not kept.

**Truths.** All 63 measured on these GPUs in engconfirm and engconfirm2 (one engconfirm2 truth was
unmeasurable). They come from other sessions than these calibrations, and the design of step 6
was settled while looking at them, so this is no test.

**Result** ([backtest.py](backtest.py), [backtest.json](backtest.json)). "Without" is the same
calibrations with the mixed-step cost left out: the twin as engconfirm2 tested it.

| Target | MAE without | MAE with | Bias with | Inside 80% | l3 / q7 / q15 without | l3 / q7 / q15 with |
|---|---|---|---|---|---|---|
| RTX PRO 5000 (32) | 10.6% | **8.5%** | −4.7% | 24/32 | 9.5 / 7.0 / 16.2 | 10.8 / 7.8 / 4.7 |
| RTX 5880 Ada (31) | 11.3% | **9.9%** | +1.5% | 23/31 | 8.4 / 14.1 / 14.0 | 8.4 / 14.1 / 8.3 |

By round, MAE without → with:
- PRO 5000: engconfirm 10.4 → 8.4, engconfirm2 10.7 → 8.7;
- 5880: engconfirm 11.5 → 9.8, engconfirm2 11.2 → 9.9.

The 5880 figure still counts Qwen2.5-7B D2 at 1.40 req/s. With the mean of its three repeats
([../noise](../noise/README.md)) the 5880 is at 8.7%.

**What it does and does not do.**
- Qwen2.5-1.5B is where the cost matters. Its scenarios run hundreds of sequences with a prompt
  arriving at almost every step. It improves on both GPUs: 16.2 → 4.7% and 14.0 → 8.3%.
- On the 5880, Llama-3-8B has no table: only batch 32 fits step 6 in its KV cache. Qwen2.5-7B's
  table changes nothing, because its scenarios never reach batch 128. On the PRO 5000 the 7B and
  8B models get slightly worse (l3 9.5 → 10.8, q7 7.0 → 7.8). Their residuals are a few ms
  against 40 ms steps, within the noise of the other terms.
- The PRO 5000 is now biased low (−4.7%).

**Choices made while looking at the truths**, so the confirmation has to judge them:
- the injection rate: about two prompts per mixed step, from the pure step plus a short prompt's
  prefill;
- leaving out samples with more than 4 prompts per mixed step;
- taking the smallest batch's residual as a per-step constant, floored at 0, rather than per
  token.
