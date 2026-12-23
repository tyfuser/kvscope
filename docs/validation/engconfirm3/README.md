# Pre-registration: the mixed-step cost on fresh scenarios (2026-12-20)

**Why.** [../engconfirm2](../engconfirm2/README.md) left the twin below the 10% bar on both new GPUs:
- RTX PRO 5000: 10.2%;
- RTX 5880 Ada: 12.2%.

Two things were behind most of the miss:
- **One wrong truth.** The 5880's Qwen2.5-7B D2 came out at 1.40 req/s. Three repeats gave 1.92 ±
  0.05 ([../noise](../noise/README.md)).
- **Qwen2.5-1.5B over-predicted by 20-24% at high request rates.** A step that also prefills
  runs its decodes' attention at a cost that grows with the context read, and faster at a large
  batch than the twin had. Under heavy traffic most steps are mixed, so the server collapses
  ([../frontend](../frontend/README.md)).

Calibration step 6 now measures that cost on a busy engine, and the twin charges it per token of
decode context (`mix_ctx_table`). A backtest on all 63 earlier truths from both GPUs
([../mixstep](../mixstep/README.md)) is post-hoc; this round is the test.

**Targets.** Same hosts, GPUs, vLLM 0.32.0 builds, weights and default flags as engconfirm2. One
GPU each, shared with another benchmark (blender).

**Scenarios.** 16 new ones, never measured ([scenarios_*.jsonl](.)):
- Llama-3-8B E1-E8;
- Qwen2.5-7B E2/E4/E5/E8;
- Qwen2.5-1.5B E1/E3/E6/E7.

Lognormal lengths are clipped at 4× the mean and stay within Llama's 8192-token context.

**Procedure** ([night.sh](night.sh), from 03:00 +0800 on 2026-12-20, once the host has been idle for
10 minutes):
1. Three calibrations per model with the code of this commit.
2. Two plans per model, written on the host by [make_plans.py](make_plans.py). Their sha256 is
   logged before any truth is measured.
   - **A** is the twin as it is now.
   - **B** is the same calibrations without the mixed-step cost: the twin engconfirm2 tested.
3. The 16 truths, centred on plan A: `kvscope validate run`, one seed, one fresh server per
   scenario, one at a time. The capacity is the midpoint between the highest passing rate and
   the lowest failing one above it (`truth_from_reports`).
4. **Repeat, new this round.** A truth that plan A misses by more than 25% is measured once more
   after the 16, and the mean of the two is the truth. The rule is the same whichever way the
   miss goes.

Blender is checked every 5 s; a step that saw it is redone, at most 3 tries. A scenario with no
valid truth after 3 tries is left out and reported.

**Criteria, fixed now.** Per target, over its scenarios ([score.py](score.py)):
- **A1.** Plan A mean absolute error at most 10%.
- **A2.** At least 12 of 16 truths inside plan A's 80% interval.
- **A3.** Plan A at most 15% per model.
- **H1.** On Qwen2.5-1.5B, plan A's mean absolute error lower than plan B's.
- **H2.** Overall, plan A's mean absolute error at most 1 point above plan B's.
- Reported either way: bias, per-model errors, B's errors and the repeats.

**What changes.**
- A1-A3 and H1-H2 hold on a target: the README's accuracy table adds that GPU.
- H1 fails on either target: the mixed-step cost is taken out of the default fit.
- H1 holds and A1, A2 or A3 fails: the cost stays, and that GPU is listed as not meeting the
  bar, with the remaining error stated.

**Expectation, written down now** (from the backtest and a dry run of make_plans.py on
2026-12-20's calibrations, not these):
- H1 holds on both. A and B differ mostly on Qwen2.5-1.5B: by 17-20% on the PRO 5000 (A lower)
  and by 5-10% on the 5880. On the 7B and 8B models they are within 4%.
- H2 holds on both.
- A1 passes on both, narrowly: backtest 8.5% and 9.9%.
- A3 is at risk on the 5880's Qwen2.5-7B, at 14% in the backtest.
- A2 is uncertain: 24/32 and 23/31 in the backtest, which is 12/16 and 11-12/16 per round.
- The PRO 5000 is biased low, about −5%.

## Result (scored 2026-12-20)

Both hosts ran from 03:00 +0800. Blender was never seen, no step was redone, and no truth missed
by more than 25%, so nothing was repeated. The plans' sha256 were logged at 04:01, before the
first truth. Data: `pro5000/`, `5880/`; scorer output: [score_output.txt](score_output.txt).

| Target | MAE A | MAE B | Bias A | Inside 80% | l3 / q7 / q15 A | q15 B | A1 | A2 | A3 | H1 | H2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RTX PRO 5000 | **7.9%** | 9.1% | −5.5% | 13/16 | 10.9 / 3.8 / 5.8 | 13.6 | pass | pass | pass | pass | pass |
| RTX 5880 Ada | **10.2%** | 11.0% | +4.2% | 12/16 | 7.9 / 13.6 / 11.5 | 15.0 | **fail** (by 0.2) | pass | pass | pass | pass |

**What changes, as fixed above.**
- H1 holds on both: the mixed-step cost stays in the default fit.
- The RTX PRO 5000 passes every criterion: it joins the README's accuracy table (16 points). The
  80% interval is still built from the 56 earlier points; adding these to BUILTIN is a separate
  decision.
- The RTX 5880 Ada misses A1 by 0.2 points: it is listed as not meeting the bar at 10.2%.

**Against the expectation:**
- H1, H2 and A2 came out as written.
- A1 failed narrowly on the 5880, where it was expected to pass narrowly.
- The 5880's Qwen2.5-7B stayed under 15% (13.6%). Its two short-output, long-prompt scenarios
  (E2 +22.6%, E4 +18.2%) are most of it: the same pattern as engconfirm2's D2, now not a single
  noisy truth.
- The PRO 5000 is biased low as expected (−5.5%), mostly on Llama-3-8B (all 8 under, E3 and E5
  −17 to −19%).
