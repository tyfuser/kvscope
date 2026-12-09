# Diagnosing the held-out misses (after the held-out run)

Everything here was done after K-T were measured, so K-T numbers below are diagnostics,
not validation. A fresh held-out set is needed before claiming any accuracy.

## 1. tune under-reported capacity after a failed confirmation (fixed, 5660406)

See CHANGELOG. Reproduced in a unit test with a bistable fake server.

## 2. Decode table extrapolation (fixed, 71b7d9d)

The old probe stopped at batch 128 for 0.5B/1.5B, so scenarios running 200-400 sequences
rested on the slope of the last two points. The new probe adds 96/192/384 and decodes
longer at large batches. Decode tables of three calibrations now agree within ~1% at batch
300 (they disagreed by ~15%). Dev set A-J: mean |err| 7-8% for each calibration.

The probe also showed what happens past ~130 sequences on the small models: the client
sees 9.6 ms/token at batch 192 and 13 ms at 256, on both 0.5B and 1.5B (~20k tokens/s
delivered, a CPU limit, not the GPU), and in these long runs the engine's own step slows
to the same pace.

## 3. Open-loop steps at the cliff (A800, probe4.py, 75 s per rate)

```
R rate 14: window 52.5s steps/s 176.4 mean step 5.67ms tokens/step 96 prompt tok/s 13455 gen tok/s 3568 cpu 0.76 tpot50 5.7ms running 20
R rate 18: window 52.4s steps/s 136.1 mean step 7.35ms tokens/step 177 prompt tok/s 19542 gen tok/s 4604 cpu 0.79 tpot50 7.0ms running 33
R rate 21: window 52.6s steps/s 120.6 mean step 8.29ms tokens/step 225 prompt tok/s 21849 gen tok/s 5340 cpu 0.77 tpot50 8.4ms running 41
R rate 23: window 52.6s steps/s 92.1 mean step 10.85ms tokens/step 321 prompt tok/s 23720 gen tok/s 5878 cpu 0.78 tpot50 10.8ms running 62
R rate 25: window 52.6s steps/s 27.5 mean step 36.31ms tokens/step 1168 prompt tok/s 25847 gen tok/s 6310 cpu 0.80 tpot50 30.2ms running 236
R rate 27: window 52.5s steps/s 16.6 mean step 60.15ms tokens/step 2002 prompt tok/s 27966 gen tok/s 5326 cpu 0.81 tpot50 45.5ms running 382
O rate 15: window 52.6s steps/s 318.8 mean step 3.14ms tokens/step 107 prompt tok/s 30449 gen tok/s 3726 cpu 0.88 tpot50 3.2ms running 12
O rate 20: window 52.5s steps/s 253.1 mean step 3.95ms tokens/step 186 prompt tok/s 42063 gen tok/s 5085 cpu 0.96 tpot50 4.0ms running 21
O rate 24: window 52.6s steps/s 207.1 mean step 4.83ms tokens/step 266 prompt tok/s 48936 gen tok/s 6227 cpu 0.96 tpot50 5.0ms running 31
O rate 27: window 52.5s steps/s 180.1 mean step 5.55ms tokens/step 344 prompt tok/s 55219 gen tok/s 6715 cpu 1.00 tpot50 5.4ms running 37
O rate 29: window 52.5s steps/s 41.4 mean step 24.17ms tokens/step 1628 prompt tok/s 61371 gen tok/s 5997 cpu 0.99 tpot50 19.1ms running 274
O rate 31: window 52.4s steps/s 10.3 mean step 96.77ms tokens/step 6024 prompt tok/s 57417 gen tok/s 4835 cpu 0.99 tpot50 77.1ms running 632
```

Both cliffs are a jump from ~40-60 running to 236-632 within one rate step, with mean step
4-7x longer and tokens/step dominated by prefill. With the new calibration the twin puts
R's cliff at about 25 req/s, as measured. It does not reproduce O's (2048-token prompts on
0.5B): it stays stable to 31 req/s. During O the API server process uses ~1.0 CPU core.

## 4. Tried and rejected (dev set got worse)

- Keep the CPU-paced decode points in the table: F drops to -29%.
- Bounded backpressure (engine at most 2 steps ahead of output delivery) plus an API cost
  per output token taken from the paced points (~42 us, vs ~30 us from CPU seconds):
  F -18..-24%, H -21%.
- The per-token floor alone, no backpressure: F -16%.

So the server sustains 16k output tokens/s plus 125 arrivals/s in F while one lane at
42 us/token could not. Tokenization and output streaming evidently do not share one
serial lane. The right model of the API server is still open.

## 5. Current state on K-T (diagnostic only; 3 new calibrations, median and range)

```
Updated 1 path from the index
K range [3.40, 3.41, 3.58] spread   5%  vs midpoint 3.3:   +3%
L range [5.39, 5.79, 5.95] spread  10%  vs midpoint 5.21:  +11%
M range [6.84, 6.86, 7.21] spread   5%  vs midpoint 6.54:   +5%
N range [2.01, 2.09, 2.18] spread   8%  vs midpoint 2.4:  -13%
O range [35.16, 37.49, 38.03] spread   8%  vs midpoint 28.6:  +31%
P range [77.92, 81.04, 81.52] spread   4%  vs midpoint 86.6:   -6%
Q range [177.39, 179.99, 192.15] spread   8%  vs midpoint 235.5:  -24%
R range [22.79, 23.21, 29.14] spread  27%  vs midpoint 25.1:   -8%
S range [9.72, 10.89, 16.84] spread  65%  vs midpoint 12.1:  -10%
T range [20.34, 26.71, 27.20] spread  26%  vs midpoint 24.9:   +7%
```

R moved from +21% to -8% and K, M and P are within 6%. But O (+31%) is unresolved, Q
moved to -24% (the denser probe changed the front-end fit), and the 1.5B calibrations
still spread 26-65%. Their decode tables agree, so the spread comes from another part of
the fit (prefill table, arrival or front-end terms), not yet located.

## 6. Source of the 1.5B spread: the prefill table

Swapping one part of the fit at a time between calibrations (scenario S): the front-end and
arrival terms move capacity by <1.5%; the prefill table moves it by 17%. The mixed-step
measurement of the extra time a prefill adds is noisy for 1.5B: 1054 tokens -> 23.0 / 12.4 /
11.3 ms, 2078 tokens -> 36.3 / 36.8 / 26.5 ms across three calibrations (median of 3
repeats each). Next: more repeats per length, and a robust fit across lengths instead of
interpolating per-length medians.

## 7. Follow-up (same day)

- **Prefill table fixed.** The noise came from the batch-64 mixed points on small models.
  The client-seen gap there includes API delivery hiccups: for a 300-token prefill, 0.5B
  shows 170-270 ms at batch 64 versus 3 ms at batch 16. That gap only ever adds time, so
  the table now takes the lowest value per length. The three 1.5B tables agree within ~5%.
- **Growth test made robust.** With heavy-tailed outputs, the number of requests in the
  system wanders by tens. The old `late > 1.3 mid + 5` test flagged a stable run (attainment
  1.00, 56 running) as unstable, which made predicted capacity non-monotone in rate. It is now
  `late > 1.5 mid + 10`.
- **Correction to section 5.** "R moved to -8%" was an artifact of that spurious flag. With
  two of three calibrations the twin keeps R stable to about 38 req/s, while the server
  collapses at 25-26. R and O are the same failure: a CPU-side collapse on small models when
  running passes ~130 sequences. In long decode runs past that point, steps follow a CPU pace
  of about 50 us per sequence. Putting that pace into the decode table moves F to -26..-30%,
  because simulated steps at moderate load are 15-20% too slow (4.5 vs 4.0 ms at 65 req/s).
  This is the main open modelling problem.
