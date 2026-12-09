# Second held-out set: results

Pre-registration: `holdout2-prereg.md`. Predictions: `holdout2-predictions.md`. A later
rebase onto main (after PR #9 merged) changed the commit ids quoted there: frozen model
6f69a7f -> 4ff7b6c, pre-registration 6e0a2a3 -> 9b1d669, predictions d691c20 -> 17e7683.
Content is unchanged.

## Verdict

**The pre-registered bar is not met again.** Mean |err| 17% (bar: <= 10%); 5/10 within
+-15% (bar: >= 8/10). The weak spot named in advance (small models at high request rates)
is where it fails.

```
U  7B 512/128 tight TTFT  pred   14.18 [13.93-14.52]  truth   14.92 [14.61,15.74] [14.03,14.59] [14.71,15.85]  err   -5%  (vs reported 14.45:   -2%)
V  7B 4096/256 mbt4096    pred    2.00 [2.00-2.04]  truth    2.17 [2.29,2.38] [2.05,2.14] [2.04,2.13]  err   -8%  (vs reported 2.13:   -6%)
W  7B seqs128 1024/512    pred    5.75 [5.21-5.85]  truth    5.65 [5.80,6.00] [5.26,5.47] [5.59,5.79]  err   +2%  (vs reported 5.55:   +4%)
X  0.5B 1024/512          pred   42.06 [39.68-44.70]  truth   33.13 [31.48,32.66] [32.41,33.58] [33.74,34.88]  err  +27%  (vs reported 32.54:  +29%)
Y  0.5B 4096/128 mbt2048  pred   23.13 [22.67-24.10]  truth   19.66 [19.84,20.65] [19.38,20.17] [18.54,19.36]  err  +18%  (vs reported 19.25:  +20%)
Z  0.5B KV 8k 512/256     pred   17.84 [16.75-18.10]  truth   18.88 [18.30,18.99] [19.67,20.36] [17.63,18.32]  err   -5%  (vs reported 18.54:   -4%)
AA 1.5B 256/256           pred   72.73 [57.43-76.08]  truth   59.49 [61.03,63.41] [58.61,60.99] [55.28,57.62]  err  +22%  (vs reported 58.31:  +25%)
AB 1.5B 2048/512          pred   15.35 [10.88-15.47]  truth   10.03 [9.35,9.73] [10.18,10.55] [10.00,10.36]  err  +53%  (vs reported 9.84:  +56%)
AC 1.5B seqs32 1024/128   pred   29.45 [29.03-30.27]  truth   30.33 [28.95,30.08] [30.13,31.26] [30.21,31.34]  err   -3%  (vs reported 29.76:   -1%)
AD 1.5B KV 16k 1024/1024  pred    1.56 [1.44-1.57]  truth    2.04 [2.23,2.31] [1.83,1.90] [1.93,2.01]  err  -23%  (vs reported 2.00:  -22%)
mean |err| 17%  max 53%  within 15%: 5/10
```

## By model size, across both held-out sets (20 scenarios, never used for fitting before being measured)

| | scenarios | mean abs err vs interval midpoint | within +-15% |
|---|---|---|---|
| 7B | K L M N U V W | 7% | 6/7 (L +18%) |
| 0.5B / 1.5B | O P Q R S T X Y Z AA AB AC AD | 17% | 6/13 |

(K-T: errors vs interval midpoints, using the predictions recorded before their truth runs,
from the older model version 5ad9ab6; U-AD from 4ff7b6c.)

## The CPU-paced regime, and the warning added afterwards

At their predicted capacity, the three largest over-predictions (X +27%, AA +22%,
AB +53%) run 206-242 sequences. The decode probe found that 0.5B and 1.5B go at a CPU pace
from batch 192 up: the engine and the client both slow to about 50 us per sequence. The
accurate small-model cases run 2-135 sequences.

`kvscope twin predict` now warns when the simulated operating point runs at least 0.75 x
that batch. **This threshold was chosen after seeing this set (post hoc).** It flags exactly
X, AA and AB, and none of the 7B cases. Leaving those three out, the other seven have a
mean |err| of 9%. That number is post hoc too and needs a third set to confirm. Two misses
remain unflagged: Y +18% (prefill-heavy, 4096-token prompts on 0.5B) and AD -23%
(KV-limited, 1024-token outputs, under-predicted).
