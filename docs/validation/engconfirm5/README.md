# Pre-registration: the mixed-step per-sequence cost on fresh scenarios (2026-12-21)

**Why.** [../engconfirm4](../engconfirm4/README.md) passed on the RTX PRO 5000 (5.0%). The RTX 5880
Ada came in at 9.3%, with a +8.5% bias and 11 of 16 truths inside the interval.
[../overpred](../overpred/README.md) traced most of the 5880's over-prediction to one cause:
- a step that also prefills gets slower with each decoding sequence much faster than the twin
  charges;
- calibration already measures that slope, from mixed steps at batch 16 and 64.

`KVSCOPE_MIX_SEQ=1` charges it. In a backtest it helped the 5880 and the RTX 5090. It hurt
Llama-3-8B on the PRO 5000. It is off by default. This round decides.

It also measures, for four steep scenarios, how much one truth moves between fresh servers (the
noise runs).

**Targets.** Same hosts, GPUs, vLLM 0.32.0 builds, weights and default flags as engconfirm4. One
GPU each, shared with another benchmark (blender).

**Scenarios.** 16 new ones, never measured ([scenarios_*.jsonl](.)):
- Llama-3-8B G1-G8;
- Qwen2.5-7B G2/G4/G5/G8;
- Qwen2.5-1.5B G1/G3/G6/G7.

**Procedure** ([night.sh](night.sh), armed 2026-12-21 afternoon). It starts at 19:00 +0800 at the
earliest, once the host has been idle for 10 minutes:
1. Three calibrations per model, with the code of this commit.
2. Two plans per model, written on the host by [make_plans.py](make_plans.py). Their sha256 is
   logged before any truth is measured.
   - **A**: the twin with `KVSCOPE_MIX_SEQ=1`.
   - **B**: the default twin, without it (engconfirm4's plan A).
3. The 16 truths, centred on plan A: `kvscope validate run --seeds 1`, one fresh server per
   scenario. Soft scenarios (plan A's `soft`) are measured 4 times and their truth is the mean.
4. **Repeat:** a single-run truth that plan A misses by more than 25% is measured once more. The
   truth is then the mean of the two.
5. **Noise runs:** Llama-3-8B G3 and G7, and Qwen2.5-1.5B G3 and G7 (short prompts, steep curves).
   - Each is measured 3 more times, one fresh server per run, in rounds, until 11:00 +0800 the next
     day.
   - They are descriptive only and are not used in any truth.

Blender is checked every 5 s. A step that saw it is redone, at most 3 tries.

**Criteria, fixed now** ([score.py](score.py)).

Main hypothesis, pooled over both targets:
- **H1.** Over all truths, plan A's mean absolute error is lower than plan B's.

Per target:
- **H2.** Plan A's mean absolute error is at most 1 point above plan B's.
- **A1.** Plan A's mean absolute error is at most 10%.
- **A2.** At least 12 of 16 truths inside plan A's 80% interval (the built-in ±14.3%).
- **A3.** Plan A is at most 15% per model.
- The same three bars are reported for plan B.

**What changes.**
- **H1 holds and H2 holds on both targets:** `KVSCOPE_MIX_SEQ` becomes the default. The README's
  accuracy table adds each target where A1-A3 hold for plan A.
- **Otherwise:** it stays off. The README's table adds each target where A1-A3 hold for plan B.
  A target that misses is listed as not meeting the bar, with its error.

**Reported either way:**
- bias and per-model errors, and the repeats;
- coverage of the ±17% interval (proposed in [../intervals](../intervals/README.md), not adopted);
- soft scenarios: the mean of 4 runs against the first run alone, and the spread of the 4;
- the noise runs: spread and SD of each scenario's runs, and plan A's error against their mean.

**Expectation, written down now** (a dry run of make_plans.py on engconfirm4's calibrations, not
these; and the [backtest](../overpred/README.md)):
- **A and B differ almost only on short prompts.**
  - On Llama-3-8B, A is lower by up to 17% on the PRO 5000 (G3 8.94 against 10.83, G7 11.59
    against 13.49) and by up to 12% on the 5880 (G3, G7).
  - Qwen2.5-1.5B on the 5880 moves by 3-6%.
  - Qwen2.5-7B and long prompts differ by under 2%, except Qwen2.5-7B G5 on the 5880 (−7%).
- **On the PRO 5000, A is likely worse.** In the backtest, Llama-3-8B there got worse in all three
  rounds. H2 on the PRO 5000 is the most likely failure, so the most likely outcome is "stays off".
- **On the 5880, A should be better** by 1-3 points.
- **H1:** a coin flip. It depends on whether the PRO 5000's G3/G7 losses outweigh the 5880's gains.
- **A1:** the PRO 5000 passes under both plans. The 5880 is around 8-10%.
- **Soft scenarios:** 7 on the 5880 (Llama-3-8B G2/G4/G5/G6, Qwen2.5-7B G2/G4/G5), 1 on the PRO
  5000 (Llama-3-8B G4). The 5880's main runs take about 14 hours, so it may get few noise runs
  before 11:00.
- **Noise runs:** the spread of the 4 runs is under 10% for these steep scenarios (as in
  [../noise](../noise/README.md)).

## Amendment, 2026-12-21 ~15:10 +0800 (before any calibration of this round)

The round had not started: both hosts wait for 19:00, with no calibration, plan or truth. Added
after the [ablation](../ablation/README.md) backtest, which found that two context-cost refinements
can go together without loss: 8.3% mean error against 8.5% for the default twin, on 156 truths.
- `ctx_ref`: charge only the context beyond the decode table's.
- `ctx_cost_table`: a context cost per batch.

**Plan C**, written by [make_plans.py](make_plans.py) next to A and B from the same calibrations:
the default twin with neither refinement, so one context cost for every batch. Plans A and B,
the truths and the criteria above are unchanged. Truths are still centred on plan A.

**Criteria for C, fixed now:**
- **S1.** Pooled over both targets, plan C's mean absolute error is at most 0.5 points above plan
  B's.
- **S2.** On each target, plan C's is at most 1 point above plan B's.

**What changes:**
- **S1 and S2 hold on both targets:** the default fit drops both refinements. They stay
  available behind a flag, and the README says the simpler model did as well.
- **Otherwise:** nothing changes.

**Expectation:** in the dry run, C sits between A and B on Llama-3-8B and Qwen2.5-1.5B (G3 and G7
lower than B by 4-14%), and equals B elsewhere. The backtest favours C slightly. Most likely S1
and S2 both hold.

## Results (scored 2026-12-23)

Scored with [score.py](score.py) ([score.json](score.json)). The RTX PRO 5000 ran on 12-21 and 12-22.
The RTX 5880 stopped at 13 of 16 truths on 12-22 (the GPU was needed); it resumed at 03:00 on
12-23 with its calibrations and plans unchanged, and only the missing truths were run.

| Target | Plan A (MIX_SEQ) | Plan B (default) | Plan C (simplified) | Inside B's 80% interval |
|---|---|---|---|---|
| RTX PRO 5000 | 8.5% | 6.9% | 7.7% | 14 of 16 |
| RTX 5880 Ada | 7.6% | 8.6% | 6.8% | 15 of 16 |
| both, 32 truths | 8.1% | 7.7% | 7.2% | 29 of 32 |

Per model, plan B (plan C): PRO 5000 Llama-3-8B 7.7% (8.9%), Qwen2.5-7B 6.4% (7.8%),
Qwen2.5-1.5B 5.8% (5.2%); 5880 Llama-3-8B 7.0% (5.1%), Qwen2.5-7B 9.4% (9.1%), Qwen2.5-1.5B
10.8% (8.0%).

- **H1 fails** (8.1% vs 7.7%) and **H2 fails on the PRO 5000** (8.5% vs 6.9%). H2 holds on the
  5880. `KVSCOPE_MIX_SEQ` stays off, as expected.
- **A1-A3 hold for plan B on both targets.** The README's table adds both. The 5880 meets the bar
  for the first time: 8.6%, after 10.2% (engconfirm3) and 9.3% (engconfirm4). Its bias is still
  high: plan B over-predicts by up to 22% (Llama-3-8B G7) and Qwen2.5-7B by 9% on average.
- **S1 holds** (C 7.2% vs B 7.7% pooled) and **S2 holds on both targets** (PRO 5000 +0.8 points,
  5880 −1.8). So the default fit drops `ctx_ref` and `ctx_cost_table`;
  `KVSCOPE_CTX_DETAIL=1` turns both back on. The simpler twin did as well.
- **Noise** (PRO 5000, four repeats each): SD 0.1-3.2% of the truth.
