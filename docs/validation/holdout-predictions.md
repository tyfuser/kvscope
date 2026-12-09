# Held-out predictions, written before the truth runs finished

Commit 5ad9ab6, 3 calibrations per model (rcal1-3). 7B and 0.5B calibrated on an idle machine; 1.5B calibrated while the truth runs were loading the other GPUs (shared CPU).

```
K 7B 2048/512           pred    3.39 [3.37 3.32 3.48]  (no truth yet)
L 7B 256/1024 decode    pred    6.14 [6.11 6.05 6.26]  (no truth yet)
M 7B seqs64 mbt4096     pred    7.00 [7.07 6.86 7.08]  (no truth yet)
N 7B KV 16k 512/512     pred    2.18 [2.16 2.22 2.15]  (no truth yet)
O 0.5B 2048/256         pred   34.63 [33.15 37.61 33.13]  (no truth yet)
P 0.5B seqs64 TPOT10    pred   81.78 [79.94 83.34 82.06]  (no truth yet)
Q 0.5B 128/64 tiny      pred  248.68 [255.94 233.38 256.73]  (no truth yet)
R 1.5B 1024/256         pred   30.88 [24.56 31.28 36.79]  (no truth yet)
S 1.5B 3000/100 mbt2k   pred   13.72 [13.53 11.26 16.35]  (no truth yet)
T 1.5B seqs128 512/512  pred   26.93 [25.40 27.50 27.89]  (no truth yet)
```
