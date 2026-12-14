# Results: does a real vLLM server trap after a surge? (2026-12-14)

Pre-registration: [agent-trap-prereg.md](agent-trap-prereg.md). Qwen2.5-7B-Instruct, vLLM
v0.32.0, one A800 each, all eight at once.

| key | KV blocks | sessions/s | surge | verdict | SLO met before → after | prefix hit before → after |
|---|---|---|---|---|---|---|
| T1 | 4000 | 0.5 | x3 | TRAPPED | 100% → 0% | 85% → 38% |
| T2 | 4000 | 0.5 | none | **TRAPPED** | 100% → 0% | 85% → 39% |
| T3 | 4000 | 0.8 | x3 | inconclusive (64% before) | | |
| T4 | 4000 | 0.8 | none | inconclusive (63% before) | | |
| T5 | 16000 | 0.5 | x3 | recovered | 100% → 100% | 90% → 91% |
| T6 | 16000 | 0.5 | none | recovered | 100% → 100% | 90% → 91% |
| T7 | 16000 | 0.8 | x3 | **TRAPPED** | 100% → 0% | 89% → 44% |
| T8 | 16000 | 0.8 | none | recovered | 100% → 100% | 89% → 90% |

**All three hypotheses fail as written.**
1. H1 (a small-cache surge run traps while its control does not): T1 trapped, but so did its
   control T2; T3/T4 were overloaded before the surge. Fail.
2. H2 (no large-cache run traps): T7 trapped. Fail.
3. H3 (no control raises an alarm): T2 was called TRAPPED with no surge at all. Fail.

**What happened.**
- T2 is a false alarm from the test's design. Sessions pile up in the cache for minutes:
  in T2 KV usage climbed 2% → 25% → 59% through the 120 s "steady" phase and reached 93%
  a minute later, with no surge. The first two minutes passed the SLOs, so the test took
  them as the steady state, but 0.5 sessions/s at 64k tokens of KV is simply more than the
  server sustains. The verdict had nothing to do with the surge.
- T7 vs T8 is the metastable trap on real vLLM, at the same settings with only the surge
  different. T8 (no surge) peaked at 77% KV usage and stayed at 100% SLO attainment.
  T7's 60 s surge pushed KV usage to 93%. After the surge, at the same rate as T8:
  - KV usage stayed at 97-99%;
  - the prefix hit rate held at 44% (vs 90%);
  - 62 requests were waiting;
  - SLO attainment was 0% for the whole recovery phase.
- With 4x the cache (T5), a surge at the lower rate left no mark.

**Changed in kvscope because of this.** `kvscope agent` now runs a control first (the same
schedule without the surge) and calls a run TRAPPED only when the control holds up. When the
control degrades too, the verdict is OVERLOADED (exit 5), with advice to lower the rate.
`--no-control` skips the control run. Under this rule, T1/T2 would read OVERLOADED and T7/T8
TRAPPED. That is a reading after the fact; the confirmation run below tests it fresh.

## Confirmation ([prereg 2](agent-trap-prereg2.md))

| key | KV blocks | sessions/s | seed | expected | verdict | control after | surge run after |
|---|---|---|---|---|---|---|---|
| C1 | 16000 | 0.8 | 1 | TRAPPED | OVERLOADED | 14% SLO met, 9 waiting | 0% SLO met, 78 waiting |
| C2 | 16000 | 0.8 | 2 | TRAPPED | OVERLOADED | degraded | 0% SLO met |
| C3 | 4000 | 0.5 | 1 | OVERLOADED | OVERLOADED | degraded | 0% SLO met |

**1 of 3 as expected: the pre-registration fails.** T7's trap did not replicate. At 0.8
sessions/s with 16000 blocks, the no-surge control degraded on seeds 1 and 2, though it held
on seed 0 (T8). That rate sits on an edge: random arrival bunching alone tips the server
some of the time. A surge makes the tipping certain and deeper (0% vs 14% of SLOs met after
it in C1), but we have no setting yet where the surge alone decides the outcome. We do not
claim that the paper's trap was reproduced on vLLM.

What holds up:
- the built-in control did its job: without it, all three runs would have been reported as
  surge traps;
- the fake-engine trap (agent-trap.md) is still a reproduction of the mechanism, not of vLLM.

Next: a rate sweep with several seeds per rate, to find the band where the control always
holds and see whether a surge tips it there.
