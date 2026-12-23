# Pre-registration: the decode-context correction and soft capacities on fresh scenarios (2026-12-20)

**Why.** [../engconfirm3](../engconfirm3/README.md) passed on the RTX PRO 5000 (7.9%). It missed on
the RTX 5880 Ada by 0.2 points (10.2%). Three things were left open:
- **PRO 5000 Llama-3-8B was under-predicted in all 8 scenarios** (bias −10.9%). The cause is a
  double count: the measured decode step already reads 100-230 cached tokens per sequence, and
  the simulator charged that context again ([../ctxref](../ctxref/README.md)). The fix is a
  backtest result, so it is post-hoc until this round tests it.
- **The 5880's two worst misses were truth noise.** On a flat attainment curve one measurement
  moves by 30% ([../longprompt](../longprompt/README.md)). Plans now mark such scenarios `soft`,
  and `validate run` measures them 4 times. The 5% threshold was chosen on old data.
- **The 80% interval held 74% in a time-ordered backtest over 143 points.** Proposed: rebuild it
  from all 151 pre-registered points, about ±17% instead of ±14.3%. Not adopted without the user's
  approval, so this round still scores the ±14.3% interval and reports ±17% beside it.

**Targets.** Same hosts, GPUs, vLLM 0.32.0 builds, weights and default flags as engconfirm3. One
GPU each, shared with another benchmark (blender).

**Scenarios.** 16 new ones, never measured ([scenarios_*.jsonl](.)):
- Llama-3-8B F1-F8;
- Qwen2.5-7B F2/F4/F5/F8;
- Qwen2.5-1.5B F1/F3/F6/F7.

**Procedure** ([night.sh](night.sh), started 2026-12-20 18:07 +0800, begins once the host has been
idle for 10 minutes):
1. Three calibrations per model, with the code of this commit.
2. Two plans per model, written on the host by [make_plans.py](make_plans.py). Their sha256 is
   logged before any truth is measured.
   - **A** is the twin as it is now, with `ctx_ref`.
   - **B** is the same calibrations fitted with `CTX_REF` off: the twin engconfirm3 tested.
3. The 16 truths, centred on plan A: `kvscope validate run --seeds 1`, one fresh server per
   scenario, one at a time.
   - The capacity is the midpoint between the highest passing rate and the lowest failing one
     above it (`truth_from_reports`).
   - **Soft scenarios** (plan A's `soft`, sensitivity ≥ 5%) are measured with seeds 1-4 on the same
     server (`--soft-runs 4`, the default). Their truth is the mean of the 4.
4. **Repeat.** A truth measured once that plan A misses by more than 25% is measured once more,
   after the 16. The truth is then the mean of the two.

Blender is checked every 5 s. A step that saw it is redone, at most 3 tries. A scenario with no
valid truth after 3 tries is left out and reported.

**Criteria, fixed now** ([score.py](score.py)).

Per target:
- **A1.** Plan A mean absolute error at most 10%.
- **A2.** At least 12 of 16 truths inside plan A's 80% interval (the built-in ±14.3%).
- **A3.** Plan A at most 15% per model.
- **H2.** Plan A's mean absolute error at most 1 point above plan B's.

Pooled over both targets:
- **H1.** On Llama-3-8B (16 truths), plan A's mean absolute error lower than plan B's.

Reported either way:
- bias and per-model errors;
- B's errors;
- the repeats;
- coverage of the proposed ±17% interval;
- for soft scenarios: their error with the mean of 4 runs, with the first run alone, and the
  spread of the 4.

**What changes.**
- **H1 fails:** `ctx_ref` is taken out of the default fit.
- **H1 holds, and A1-A3 and H2 hold on a target:** the README's accuracy table adds that round.
- **H1 holds, but A1, A2 or A3 fails on a target:** the fix stays, and that GPU is listed as not
  meeting the bar, with the remaining error stated.
- **Soft flag, descriptive (no pass/fail):** the 5% threshold was set post-hoc, so this round
  only reports how soft scenarios behave. It is kept unless soft scenarios' 4 runs spread less
  than non-soft repeats did in [../noise](../noise/README.md) (under 10%).

**Expectation, written down now** (from the backtests and a dry run of make_plans.py on
engconfirm3's calibrations, not these):

- **A and B differ almost only on Llama-3-8B.** In the dry run, A is above B by 2-16% on the PRO
  5000 (most on short prompts: F3 +16%, F1 +11%, F7 +7%) and by 0-10% on the 5880. Qwen2.5-7B is
  within 2%. Qwen2.5-1.5B moves by −2 to +9% on both.
- **H1 holds,** carried by the PRO 5000. On the 5880, A may be slightly worse on Llama-3-8B (its
  backtest went 7.9 → 8.6% on engconfirm3 calibrations, and 8.4 → 7.1% on the current ones).
- **H2 holds on both.**
- **A1:** the PRO 5000 passes (backtests 5.9-7.4%). The 5880 is a coin flip around 10% (backtests
  9.8-10.6%).
- **A3 is at risk on the 5880's Qwen2.5-7B,** 13-15% in every backtest.
- **A2:** 12-14/16 on the PRO 5000. The 5880 is uncertain (25/31 in the backtest, i.e. ~13/16).
- **Soft scenarios.** One on the PRO 5000 (Qwen2.5-7B F4). Many on the 5880: 7 of 16 in the dry run, all long-prompt
  or bursty (Llama-3-8B F2/F4/F5/F6, Qwen2.5-7B F2/F4/F5). With 4 runs each, the 5880's round takes
  about 14 hours.
- **Bias:** PRO 5000 near 0, 5880 about +5%.

## Result (scored 2026-12-20, US time; runs ended 2026-12-21 01:35 and 08:52 +0800)

Both hosts started at 18:17 +0800. Blender was never seen and no step was redone. All 32 truths
are valid. No truth missed by more than 25%, so nothing was repeated. The plans' sha256 were logged
at 19:08, before the first truth. Data: `pro5000/`, `5880/`; scorer output:
[score_output.txt](score_output.txt).

| Target | MAE A | MAE B | Bias A | Bias B | Inside ±14.3% | Inside ±17% | l3 / q7 / q15 A | l3 / q7 / q15 B | A1 | A2 | A3 | H2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RTX PRO 5000 | **5.0%** | 5.7% | −0.9% | −4.9% | 16/16 | 16/16 | 5.0 / 4.8 / 5.3 | 7.0 / 4.7 / 4.0 | pass | pass | pass | pass |
| RTX 5880 Ada | **9.3%** | 7.2% | +8.5% | +5.6% | **11/16** | 14/16 | 6.5 / 10.8 / 13.4 | 4.5 / 9.8 / 10.0 | pass | **fail** | pass | **fail** (+2.1) |

**H1 (Llama-3-8B, 16 truths): holds only on paper, at 5.76% for A against 5.80% for B.** The
0.04-point margin is far below the noise of one truth. The two GPUs pull opposite ways:
- On the PRO 5000 the correction does what the backtest said: 7.0 → 5.0%, and the bias goes from
  all 8 under-predicted to centred.
- On the 5880, where the twin already over-predicts everything (B's bias +5.6%, also on the
  Qwen scenarios that A and B predict alike), it adds more: 4.5 → 6.5%.

**What changes, as fixed above.**
- H1 holds: `ctx_ref` stays in the default fit. Given the margin, this round does not show the
  correction helps in general. It shows that the correction helps on the PRO 5000 and that the
  5880 has a separate over-prediction.
- The RTX PRO 5000 passes every criterion: it joins the README's accuracy table (16 points). The
  built-in 80% interval is unchanged.
- The RTX 5880 Ada fails A2 (11/16) and H2 (A is 2.1 points worse than B): it is listed as not
  meeting the bar, at 9.3% with a +8.5% bias. All five truths outside the interval are
  over-predictions (Llama-3-8B F7 +19%, Qwen2.5-7B F2 +17% and F5 +15%, Qwen2.5-1.5B F1 +17% and F7 +16%).
- **Soft flag: kept.** The 4 runs of each soft scenario spread by 16-35% of the truth (7
  scenarios), against under 10% for non-soft repeats. On the 5880, a single first run would have
  given 17.7% error on its 6 soft scenarios; the mean of 4 gives 8.9%. The PRO 5000's single soft
  scenario went the other way (1.8% → 7.1%).

**Against the expectation:**
- A and B differed mostly on Llama-3-8B, as written. But Qwen2.5-1.5B moved more than expected
  (A above B by 6-11% on F1, F3 and F7), and that cost the 5880's q15 three points.
- H1 was expected to be carried by the PRO 5000. It was, but the 5880 nearly cancelled it.
- H2 was expected to hold on both. It failed on the 5880.
- A1 passed on both. The 5880 had been a coin flip.
- A3: the 5880's Qwen2.5-7B was the expected risk, but it held at 10.8%.
- A2: the PRO 5000 got 16/16 (expected 12-14). The 5880 got 11/16 (expected about 13).
- Bias: the PRO 5000 was near 0, as expected. The 5880 was +8.5% (expected about +5%).

**Open:** why the 5880 Ada vGPU over-predicts. It does not come from `ctx_ref` (B is +5.6%), and
the 5880 over-predicts on the Qwen scenarios too, where A and B agree.
