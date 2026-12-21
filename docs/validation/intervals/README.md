# How often does the 80% interval contain the truth? (2026-12-16)

An outside review pointed at three rounds where the twin's 80% interval missed: 3 of 8
(Vidur rematch), 2 of 4 (prefix caching), 2 of 4 (TP transfer). This page checks the whole
record instead of the worst rounds.

**Data.** [points.json](points.json): every pre-registered check of the twin as it now is,
56 points in 9 rounds, in time order (the RTX 5090 round added 2026-12-16). Transfer predictions (`--tp`, `--gpu`) are left out:
they are experimental and not covered by the interval.

**Backtest.** [backtest.py](backtest.py) builds each round's interval only from the rounds
before it, then counts how many of the round's truths fall inside. Rounds 4-8 are scored
(32 points); the first three have too few earlier points.

| method | inside the "80%" interval |
|---|---|
| A. split-conformal over all earlier points (what kvscope uses) | **24 of 32 (75%)** |
| B. round-aware: between-round bias and within-round spread in quadrature | 25 of 32 (78%) |
| C. asymmetric: 10th-90th percentile of signed errors | 24 of 32 (75%) |

Per round, method A: arrival-cost confirmation 7/8, Vidur rematch 3/8, calibrate fix 8/8,
TP=2 calibrated directly 4/4, prefix caching 2/4.

**What it shows.**
- The interval is a bit narrow, not broken: 75% where 80% is claimed. The misses cluster in
  rounds that shared a bias (the rematch's low calibration session; prefix workloads).
- The errors are not centred: in 6 of 8 rounds the twin under-predicted (mean log error
  +0.04). The twin is conservative more often than not.
- No method is clearly better on 32 points; choosing the best of three on these same points
  would fit the noise. kvscope keeps method A, now built from all 40 points (about +-14%).

**Update, RTX 5090 round.** Predicted with the 40-point interval, it held 13 of 16 truths.
All rounds: method A 37 of 48 (77%), B 38 of 48 (79%). Built from all 56 points, A stays at
+-14.3%.

**What changed.** The built-in points behind every interval went from 24 to 40, failed
rounds included, and the output says how many. Documentation says "80% nominal, 75% in a
time-ordered backtest". The next pre-registered round (RTX 5090) is scored against the same
interval.

## Update 2026-12-20: six more rounds

The engconfirm rounds on the RTX PRO 5000 and RTX 5880 add 95 pre-registered points
([points_all.json](points_all.json), `python3 backtest.py --all`). In each, the twin was the one that
round tested, and plan A was scored.

| method | inside the "80%" interval, time-ordered |
|---|---|
| A. split-conformal over all earlier points (what kvscope uses) | **106 of 143 (74%)** |
| B. round-aware | 107 of 143 (75%) |

Per round, method A: engconfirm PRO 5000 7/16, engconfirm 5880 12/16, engconfirm2 12/16 and 11/15,
engconfirm3 14/16 and 13/16.

The shortfall is the same as before. Rounds share a bias (a calibration session, a GPU, a twin
version), and a pooled interval cannot see a new round's bias in advance. Built from all 151
points, A widens from ±14.3% to **±16.9%** (B: ±17.1%).

**Proposed, not adopted:** build the built-in interval from all 151 points (±17%). This changes
every interval kvscope prints, so it waits for the user's approval.
[../engconfirm4](../engconfirm4/README.md) reports coverage under both widths.

**After engconfirm4 (2026-12-21, 183 points).** Its 32 points were added to `points_all.json`.
Time-ordered coverage is now 136 of 175 (78%) for both methods. engconfirm4 itself got 16/16
(PRO 5000) and 11/16 (5880) under ±14.3%, and 16/16 and 14/16 under ±17%. Built from all 183
points: A ±16.7%, B ±16.2%. Still not adopted.
