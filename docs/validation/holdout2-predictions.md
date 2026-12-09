# Second held-out set: predictions

From frozen commit 6f69a7f and calibrations v2cal1-3. Median [min-max] over the three calibrations.

The prediction script started before the first truth run finished. Predictions for AB, AC
and AD were still computing when the first truth lines (U1, Z1, Y1, X1, AA1, AC1) appeared
in the A800 log. The script never reads truth files, so they could not change the output.

```
U  7B 512/128 tight TTFT  pred   14.18 [13.93-14.52]  (no truth yet)
V  7B 4096/256 mbt4096    pred    2.00 [2.00-2.04]  (no truth yet)
W  7B seqs128 1024/512    pred    5.75 [5.21-5.85]  (no truth yet)
X  0.5B 1024/512          pred   42.06 [39.68-44.70]  (no truth yet)
Y  0.5B 4096/128 mbt2048  pred   23.13 [22.67-24.10]  (no truth yet)
Z  0.5B KV 8k 512/256     pred   17.84 [16.75-18.10]  (no truth yet)
AA 1.5B 256/256           pred   72.73 [57.43-76.08]  (no truth yet)
AB 1.5B 2048/512          pred   15.35 [10.88-15.47]  (no truth yet)
AC 1.5B seqs32 1024/128   pred   29.45 [29.03-30.27]  (no truth yet)
AD 1.5B KV 16k 1024/1024  pred    1.56 [1.44-1.57]  (no truth yet)
```
