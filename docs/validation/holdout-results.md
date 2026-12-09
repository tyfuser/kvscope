# Held-out validation: results

Pre-registration: `holdout-prereg.md` (commit df130e4). Predictions recorded before the truth
runs finished: `holdout-predictions.md` (f254be0). Model code unchanged at 5ad9ab6.

## Verdict

**The pre-registered bar is not met.** Mean |err| 15% (bar: <= 10%), 6/10 within +-15% or inside
the measured interval (bar: >= 8/10). The twin over-predicts 8 of 10 held-out scenarios.

## Primary metric (as pre-registered: vs mean of 3 reported sustained rates)

```
K 7B 2048/512           pred    3.39 [3.37 3.32 3.48] spread   5%  meas    3.16 [3.21 3.38 2.90] fail 3.344  err   +7% 
L 7B 256/1024 decode    pred    6.14 [6.11 6.05 6.26] spread   3%  meas    4.62 [5.71 4.11 4.03] fail 5.635  err  +33% 
M 7B seqs64 mbt4096     pred    7.00 [7.07 6.86 7.08] spread   3%  meas    6.28 [6.67 6.31 5.85] fail 6.58  err  +12% 
N 7B KV 16k 512/512     pred    2.18 [2.16 2.22 2.15] spread   3%  meas    2.24 [2.02 2.38 2.31] fail 2.456  err   -3% IN
O 0.5B 2048/256         pred   34.63 [33.15 37.61 33.13] spread  13%  meas   27.01 [29.10 25.65 26.28] fail 30.176  err  +28% 
P 0.5B seqs64 TPOT10    pred   81.78 [79.94 83.34 82.06] spread   4%  meas   82.56 [75.78 91.08 80.80] fail 84.911  err   -1% IN
Q 0.5B 128/64 tiny      pred  248.68 [255.94 233.38 256.73] spread   9%  meas  229.81 [222.02 237.52 229.90] fail 238.525  err   +8% 
R 1.5B 1024/256         pred   30.88 [24.56 31.28 36.79] spread  40%  meas   24.32 [25.53 22.23 25.20] fail 26.153  err  +27% 
S 1.5B 3000/100 mbt2k   pred   13.72 [13.53 11.26 16.35] spread  37%  meas   11.41 [12.38 10.76 11.09] fail 12.654  err  +20% 
T 1.5B seqs128 512/512  pred   26.93 [25.40 27.50 27.89] spread   9%  meas   24.21 [23.94 24.74 23.96] fail 25.789  err  +11% 
mean |err| 15%  max 33%  within15%-or-IN 6/10
```

## Secondary metric (not pre-registered): vs the midpoint of each run's [last pass, first fail]

The reported sustained rate is a lower bound whose distance to the real cliff varies by run
(see "truth resolution" below), so the midpoint of the bracketing interval is also shown.

```
K pred    3.39  [3.21,3.34] [3.38,3.89] [2.90,3.41]  vs midpoint   +1%
L pred    6.14  [5.71,6.01] [4.11,5.76] [4.03,5.63]  vs midpoint  +18%
M pred    7.00  [6.67,6.94] [6.31,6.58] [5.85,6.88]  vs midpoint   +7%
N pred    2.18  [2.02,2.46] [2.38,2.48] [2.31,2.72]  vs midpoint   -9%
O pred   34.63  [29.10,30.28] [25.65,30.18] [26.28,30.92]  vs midpoint  +21%
P pred   81.78  [75.78,92.02] [91.08,95.29] [80.80,84.91]  vs midpoint   -6%
Q pred  248.68  [222.02,238.67] [237.52,246.43] [229.90,238.53]  vs midpoint   +6%
R pred   30.88  [25.53,26.52] [22.23,26.15] [25.20,27.08]  vs midpoint  +21%
S pred   13.72  [12.38,12.86] [10.76,12.65] [11.09,13.05]  vs midpoint  +13%
T pred   26.93  [23.94,26.05] [24.74,25.79] [23.96,26.07]  vs midpoint   +7%
mean |err| vs midpoint 11%, within 10%: 6/10
```

## Calibration repeatability (3 calibrations, same code, same server)

Development set A-J predicted from each calibration:

```
rcal1
A 7B default           pred    7.61  meas    7.17 [6.98 7.36] first fail 7.288  err    +6% 
B 7B seqs 32           pred    5.29  meas    5.55 [5.55] first fail 5.777  err    -5% 
C 7B prompts 4k/64     pred    1.51  meas    1.30 [1.42 1.39 1.08] first fail 1.56  err   +16% IN
D 7B batched 2048      pred    7.61  meas    6.67 [6.67] first fail 6.946  err   +14% 
E 7B KV 32k tokens     pred    4.69  meas    5.05 [5.05] first fail 5.256  err    -7% 
F 0.5B default         pred  135.55  meas  125.05 [125.05] first fail 129.921  err    +8% 
G 0.5B seqs 8          pred   23.70  meas   20.96 [20.96] first fail 23.73  err   +13% IN
H 0.5B TPOT 4ms        pred   44.83  meas   49.70 [49.70] first fail 55.913  err   -10% 
I 0.5B KV 2k tokens    pred    2.47  meas    2.48 [2.48] first fail 2.591  err    -0% 
J 0.5B 6000/16 c1024   pred   10.10  meas    9.40 [9.40] first fail 10.182  err    +7% IN
mean |err| 9%   max 16%
rcal2
A 7B default           pred    7.08  meas    7.17 [6.98 7.36] first fail 7.288  err    -1% IN
B 7B seqs 32           pred    5.37  meas    5.55 [5.55] first fail 5.777  err    -3% 
C 7B prompts 4k/64     pred    1.61  meas    1.30 [1.42 1.39 1.08] first fail 1.56  err   +24% 
D 7B batched 2048      pred    7.08  meas    6.67 [6.67] first fail 6.946  err    +6% 
E 7B KV 32k tokens     pred    4.55  meas    5.05 [5.05] first fail 5.256  err   -10% 
F 0.5B default         pred  134.50  meas  125.05 [125.05] first fail 129.921  err    +8% 
G 0.5B seqs 8          pred   23.17  meas   20.96 [20.96] first fail 23.73  err   +11% IN
H 0.5B TPOT 4ms        pred   47.10  meas   49.70 [49.70] first fail 55.913  err    -5% 
I 0.5B KV 2k tokens    pred    2.47  meas    2.48 [2.48] first fail 2.591  err    -0% 
J 0.5B 6000/16 c1024   pred    9.37  meas    9.40 [9.40] first fail 10.182  err    -0% 
mean |err| 7%   max 24%
rcal3
A 7B default           pred    7.24  meas    7.17 [6.98 7.36] first fail 7.288  err    +1% IN
B 7B seqs 32           pred    5.42  meas    5.55 [5.55] first fail 5.777  err    -2% 
C 7B prompts 4k/64     pred    1.62  meas    1.30 [1.42 1.39 1.08] first fail 1.56  err   +25% 
D 7B batched 2048      pred    7.02  meas    6.67 [6.67] first fail 6.946  err    +5% 
E 7B KV 32k tokens     pred    4.57  meas    5.05 [5.05] first fail 5.256  err   -10% 
F 0.5B default         pred  137.23  meas  125.05 [125.05] first fail 129.921  err   +10% 
G 0.5B seqs 8          pred   18.96  meas   20.96 [20.96] first fail 23.73  err   -10% 
H 0.5B TPOT 4ms        pred   45.66  meas   49.70 [49.70] first fail 55.913  err    -8% 
I 0.5B KV 2k tokens    pred    2.40  meas    2.48 [2.48] first fail 2.591  err    -3% 
J 0.5B 6000/16 c1024   pred    8.87  meas    9.40 [9.40] first fail 10.182  err    -6% 
mean |err| 8%   max 25%
```

- 7B: predictions agree within 3-8%.
- 0.5B: mostly within 5-13%; G (max-num-seqs 8) moves 19.0-23.7 (25%).
- 1.5B: R and S move by 37-40%. The decode probe stopped at batch 119-128 and these
  scenarios run 200-400 sequences near the cliff, so capacity rests on extrapolating the
  decode table past what was measured; small slope differences between calibrations are
  amplified. (The 1.5B calibrations also ran while the truth runs loaded the other GPUs.)

## Findings

1. **Systematic over-prediction on unseen scenarios** (8/10 positive). The largest misses,
   O (+21% vs midpoint) and R (+21%), are sudden collapses: TPOT p50 jumps from 5-8 ms to
   25-60 ms with no gradual rise, and the twin places the collapse later than the server does.
2. **Truth resolution in `kvscope tune`.** When the confirmation re-runs of the top passing
   rates fail, tune reports the next lower passing rate without bisecting again. In L, two of
   three runs report ~4.1 req/s while their first failing rate is 5.6-5.8 (a 40% gap); the
   third run reports 5.71. The reported number is a lower bound of uneven tightness. This is a
   bug in tune itself, not only in the validation.
3. **Calibration variance is not negligible** and is larger when a scenario needs the decode
   table extrapolated.
4. **Development-set numbers were optimistic**: 9% mean on A-J (the scenarios the model was
   tuned on) versus 15% on held-out scenarios.

## Commit ids

feat/twin was later rebased onto the tune fix (5660406), which changed the ids quoted
above. The mapping is: 5ad9ab6 -> 40fd1dd (frozen model), df130e4 -> 3db1661
(pre-registration), f254be0 -> f5f8ac8 (predictions). Content is unchanged.
