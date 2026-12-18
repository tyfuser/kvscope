# Pre-registration: does the twin as it is now meet the bar on the new GPUs? (2026-12-18)

**Why.** [../engconfirm](../engconfirm/README.md) failed. The engine-timed mixed table made
predictions ~12% low, so it was taken out of the default fit. What remains of the large-batch
fix has two parts:
- decode measured up to the server's batch cap;
- the server's own batch and token limits.

On engconfirm's truths that scores 9.8% (RTX PRO 5000) and 8.5% (RTX 5880 Ada). That
configuration was chosen after seeing those truths, so it is no test. This round is the test.

**Targets.** Same hosts, GPUs, vLLM 0.32.0 builds, weights and default flags as engconfirm. One
GPU each, shared with another benchmark (blender).

**Scenarios.** 16 new ones, never measured ([scenarios_*.jsonl](.)):
- Llama-3-8B D1-D8;
- Qwen2.5-7B D2/D4/D5/D8;
- Qwen2.5-1.5B D1/D3/D6/D7.

They span short and long prompts, long outputs and one bursty arrival process. Lognormal
lengths are clipped at 4× the mean, so they stay within Llama's 8192-token context.

**Procedure.** Same as engconfirm ([night.sh](night.sh)), from 03:00 +0800 on 2026-12-19, once
the host has been idle for 10 minutes:
1. Three calibrations per model with the code of this commit.
2. Two plans per model, written on the host by [make_plans.py](make_plans.py). Their sha256 is
   logged before any truth is measured.
   - **A** is the twin as it is now.
   - **B** is the twin before the large-batch fix, rebuilt from the same calibrations: decode
     points up to batch 256, limits 1024/8192.
3. The 16 truths, centred on plan A: `kvscope validate run`, one seed, one fresh server per
   scenario, run one at a time. The capacity is the midpoint between the highest passing rate
   and the lowest failing one above it (`truth_from_reports`).

Blender is checked every 5 s; a step that saw it is redone, at most 3 tries.

**Criteria, fixed now.** Per target, over its 16 scenarios:
- **A1.** Plan A mean absolute error at most 10%.
- **A2.** At least 12 of 16 truths inside plan A's 80% interval.
- **A3.** Plan A at most 15% per model.
- **H.** Plan A's mean absolute error at most 1 point above plan B's (non-inferiority).
- Reported either way: bias, per-model errors and B's errors.

H is non-inferiority, not superiority, because A and B barely differ on these scenarios. A dry
run on engconfirm's calibrations put them 0-7% apart (most under 3%). A superiority test would
mostly measure noise. What H guards against is the fix making things worse, as the mixed table
did.

**What changes.**
- A1-A3 and H hold on a target: the README's accuracy table adds it.
- A1, A2 or A3 fails and H holds: the fix stays (limits read from the server are its real
  configuration). That GPU is listed as not meeting the bar, with the remaining error stated.
- H fails on either target: decode points above batch 256 are no longer fitted by default. The
  server's limits are still read.

**Expectation, written down now.**
- The 5880 passes A1 and A3. A2 is uncertain: 11/16 last round.
- The PRO 5000 is borderline on A1. Qwen2.5-1.5B is at risk on A3: it was 17% post-hoc.
- H holds on both.
- Bias near zero on both. It was −0.5 and +1.0 post-hoc on engconfirm's truths.
