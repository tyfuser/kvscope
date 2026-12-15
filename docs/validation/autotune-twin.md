# `autotune --twin`: does skipping by prediction save time? (2026-12-14)

Plain `autotune` and `autotune --twin` (no calibration files: the baseline server is calibrated
first), side by side on separate A800s, vLLM v0.32.0, same workload (lognormal, SLO as shown).
Not pre-registered: a first look, three cases.

| case | run | wall time | trials run | skipped | best found |
|---|---|---|---|---|---|
| A: 7B defaults, 1024/256, TPOT 40 ms | plain | 1238 s | 2 | 0 | baseline 7.95 (mbt 4096: 7.29, rejected) |
| | --twin | **845 s (-32%)** | 1 | 1 (mbt 4096, +0%) | baseline 7.16 |
| B: 7B `--max-num-seqs 16` | plain | 2418 s | 4 | 0 | **seqs 64: 7.93 (1.9x)** |
| | --twin | 2798 s (+16%) | 2 | 2 (mbt 16384, 32768, +0%) | seqs 32: 5.19 (1.5x) |
| C: 0.5B defaults, TPOT 20 ms | plain | 585 s | 2 | 0 | baseline 55.78 (mbt 4096: 54.25, rejected) |
| | --twin | 558 s (-5%) | 1 | 1 (mbt 4096, +0%) | baseline 55.41 |

**Every skip that can be checked was right.** In A and C the plain run measured the change the
twin skipped, and it lost 8% and 3%. In B the skipped changes (a larger token budget) target a
bottleneck the twin says is not binding; plain never measured them.

**The twin's one prediction that ran was close.** In B it predicted `--max-num-seqs 32` at
+50% over the baseline; measured +46%.

**B found a worse config, and it was not the skipping.** After `--max-num-seqs 32`, the twin
run's two measurements (4.81, 5.58 req/s) were diagnosed as prefill-bound, so autotune only
proposed token-budget changes, the twin skipped them, and the search stopped. The plain run
measured 6.13 at the same setting, diagnosed the batch cap, and went on to 64. The
diagnosis is from measurement, the same code in both runs; run-to-run noise on 7B sent them
down different paths.

**Fixed after this run:** when the measured diagnosis has nothing left to try, autotune now
asks the twin about doubling or halving the batch cap and token budget, and measures a change
it predicts at least +10% for (`twin_propose_above`; smaller predicted gains were noise in
knobs-results.md). Replayed offline with the same calibrations, case B at `--max-num-seqs 32`
gets "the twin predicts +27%" for 64, which plain autotune measured at 7.93 req/s, the best
found; 128 is predicted +6% and is not tried (measured: no gain). Not yet re-run on GPUs.

**Time.** Saving one 7B trial saved a third (A). For 0.5B the two-minute calibration costs
about what the skipped trial would have (C). B took longer because of repeated
measurements, not the twin.

## Case B rerun with the current autotune (2026-12-14)

Qwen2.5-7B, starting from `--max-num-seqs 16`, 1024/256 lognormal, SLO 1 s / 40 ms, A800.

| run | trials | best | sustainable |
|---|---|---|---|
| twin, a | 4 | `--max-num-seqs 64` | 7.79 req/s (2.3x) |
| twin, b | 4 | `--max-num-seqs 64` | 7.95 req/s (1.9x) |
| plain | 3 | `--max-num-seqs 32` | 6.17 req/s (1.6x) |

The twin made no proposals in these runs. Measured diagnoses (batch cap) still had moves
left, and the twin's baseline predictions (3.39 and 3.29 req/s) matched the measured 3.41 and
4.15 well enough. The gap between the two arms comes from one noisy measurement:
- the plain run measured `--max-num-seqs 64` at 7.14 and then 5.69 req/s;
- autotune rejects a gain that does not repeat, so it stopped at 32;
- both twin runs measured 64 consistently (8.01/7.57, and 7.95).

So this rerun is **not evidence that the twin helps**. It is evidence that a single
noisy repeat can cost a 25% better config. The repeat rule protects against false gains at
the price of sometimes missing real ones.
