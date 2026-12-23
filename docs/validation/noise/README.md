# Was the 5880's Qwen2.5-7B D2 miss the twin or the truth? (2026-12-19)

**Why.** In [../engconfirm2](../engconfirm2/README.md), Qwen2.5-7B D2 (1536/256 lognormal) on the
RTX 5880 Ada was the largest miss: truth 1.40 req/s, plan A 1.99, +42%. Llama-3-8B, with the same
scenario and limits, was +4.9%. That sweep's attainment sat at the 90% line from 1.46 to 1.71 req/s
(0.89 at both), so the truth looked fragile.

**What was done.** The same truth measured three more times on the same host ([repeat.sh](repeat.sh)):
same plan, `kvscope validate run`, one seed, a fresh server each time, blender checked every 5 s
(never seen). The calibrations of both nights agree within 1-2%, so the host was in the same state.

| Run | Truth (req/s) | Plan A error |
|---|---|---|
| engconfirm2, 2026-12-19 night | 1.40 | +42% |
| repeat 1, 21:30 | 1.96 | +1.4% |
| repeat 2, 21:57 | 1.94 | +2.6% |
| repeat 3, 22:25 | 1.86 | +6.9% |

**Result.** The repeats agree with each other (mean 1.92, SD 0.05) and not with the first
measurement, which is about 10 SDs below them. The +42% was the truth, not the twin: against the
repeats' mean plan A is +3.6%. What made that one run low is not known (no blender, same server
build; the sweep's 90-s windows at 1.46 and 1.71 req/s both ended at 89% attainment and counted
as failures).

engconfirm2's score is left as pre-registered. Re-scored with the repeats' mean for this
scenario, the 5880's plan A MAE would be 9.6% instead of 12.2%; that is post-hoc and is not a
pass. What it says for later rounds: a single truth that sits on a flat attainment curve can
move by a third, so more than one seed (or a repeat of any truth that disagrees with its
neighbours) is worth its cost.
