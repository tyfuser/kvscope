# Results: `kvscope headroom` on live vLLM traffic (2026-12-14)

Pre-registration: [headroom-prereg.md](headroom-prereg.md). In the table each cell is
"tune / headroom": tune's own measurement of the same window, then what headroom read
from /metrics.

| key | offered | read rate | in (tune / read) | out (tune / read) | CV read | TTFT met (tune / read) | TPOT met (tune / read) | capacity | verdict (expected) | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 3 @ CV 1 | 2.97 | 1044 / 1050 | 255 / 230 | 1.08 | 100% / 100% | 100% / 100% | 7.44 | OK (OK) | yes |
| H2 | 6 @ CV 1 | 6.37 | 1048 / 1127 | 256 / 255 | 1.00 | 100% / 100% | 100% / 70% | 6.94 | TIGHT (TIGHT) | no: 6 |
| H3 | 9 @ CV 1 | 9.20 | 1087 / 1106 | 250 / 220 | 1.00 | 89% / 97% | 3% / 0% | 7.40 | OVER (OVER) | no: 3 |
| H4 | 4 @ CV 2 | 4.10 | 1077 / 996 | 257 / 253 | 1.93 | 99% / 100% | 100% / 99% | 7.10 | OK (OK) | yes |
| H5 | 6 @ CV 3 | 5.87 | 1039 / 1040 | 274 / 269 | 2.57 | 87% / 91% | 92% / 84% | 5.60 | OVER (OVER) | yes |

3/5 rows pass

The pass column numbers the checks:
1. rate;
2. input length;
3. output length;
4. arrival CV;
5. TTFT met;
6. TPOT met;
7. verdict.

**3 of 5 rows pass; the pre-registration needed 4: FAIL.**

What it got right:
- All five verdicts are correct, including the bursty overload (H5).
- The rate is within 6% in every row.
- The arrival CV reads 1.0-1.1 for Poisson traffic, 1.93 for CV 2 and 2.57 for CV 3.
- Tune measured the capacity of this workload at 7.6-7.8 req/s (H1, H2 sweeps). The twin
  predicted 6.9-7.4 from live traffic.

What failed:
- **H2, TPOT met: 70% read vs 100% true.** vLLM's TPOT histogram jumps from 25 ms to 50 ms.
  Nearly every request took 27-32 ms. Linear interpolation inside that bucket put only
  60% of them under the 40 ms SLO. This is a real flaw of the method.
- **H3, output length: 12% short.** In an overloaded window, the requests that finish are
  the short ones. This is a limitation: in an OVER window the lengths read are biased short.
  The verdict is unaffected.

A note on the scoring script: its first version compared against the last level of tune's
sweep. With `--rates R`, tune keeps sweeping above R to find the knee. The headroom window
lies inside the first level, at R. The criteria were already "tune's measurement of the same
window"; the script was fixed to use that level, and the table above is from the fixed script.

**Fix (after the fact, so exploratory).** Inside a bucket, headroom now follows a lognormal
fitted to the bucket counts and to the mean (from `_sum`/`_count`), instead of a straight
line. On a simulated 28 ms TPOT spread it gets within 3 points, where the line is more than
20 points off (tests/test_headroom.py). Round 2 below tests it on fresh runs.

## Round 2 ([prereg 2](headroom-prereg2.md)): the fitted in-bucket shape

| key | offered | read rate | in (tune / read) | out (tune / read) | CV read | TTFT met (tune / read) | TPOT met (tune / read) | tune: met both | capacity | verdict | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H6 | 5 @ CV 1, TPOT 40 ms | 4.83 | 1036 / 1019 | 254 / 260 | 1.07 | 100% / 100% | 100% / 100% | 100% | 7.35 | OK | yes |
| H7 | 7 @ CV 1, TPOT 40 ms | 6.45 | 1063 / 1032 | 252 / 257 | 1.00 | 100% / 100% | 96% / 99% | 96% | 7.42 | TIGHT | yes |
| H8 | 3 @ CV 3, TPOT 40 ms | 2.97 | 1068 / 1091 | 260 / 248 | 2.50 | 92% / 100% | 99% / 100% | 91% | 5.42 | OK | yes |
| H9 | 6 @ CV 1.5, TPOT 30 ms | 6.28 | 1021 / 1010 | 252 / 259 | 1.20 | 100% / 100% | 90% / 79% | 90% | 6.75 | TIGHT | no: 4 |
| H10 | 8 @ CV 1, TPOT 30 ms | 7.62 | 1069 / 1052 | 260 / 264 | 1.00 | 100% / 100% | 9% / 2% | 9% | 6.39 | OVER | yes |

4/5 rows pass

The pass column numbers the pre-registered checks:
1. rate;
2. lengths, when the rate fits;
3. arrival CV;
4. SLO shares;
5. verdict.

**4 of 5 rows pass, which meets the pre-registered bar of 4: PASS.**
- The verdict is right in all 5 rows, including H10: 8 req/s with a 30 ms TPOT SLO that
  only 9% of requests met.
- H9's SLO sits inside the 25-50 ms bucket. TPOT met reads 79% against 90%, 11 points off
  where 10 were allowed; with a straight line it would read about 20%.
- H9 also shows the burstiness estimate's weak end: CV 1.5 reads as 1.2.

Over both rounds:
- the verdict was right in 10 of 10 runs;
- the rate read was within 7% every time;
- the capacity the twin gave for the live traffic (6.4-7.4 req/s at CV 1) sits below the
  measured knee (7.6-7.8 req/s at 40 ms), so the advice errs on the safe side.
