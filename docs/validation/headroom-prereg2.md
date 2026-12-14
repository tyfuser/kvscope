# Pre-registration 2: `kvscope headroom` with the fitted in-bucket shape (2026-12-14)

Committed after [headroom-results.md](headroom-results.md), before these runs. Same setup:
- Qwen2.5-7B-Instruct, vLLM v0.32.0, defaults.
- 1024 in / 256 out tokens (lognormal), TTFT SLO 1 s.
- `tune --rates R --duration 90 --seed 1`, with `headroom --window 60` starting 25 s into the first level.

| key | rate | arrival CV | TPOT SLO |
|---|---|---|---|
| H6 | 5 | 1 | 40 ms |
| H7 | 7 | 1 | 40 ms |
| H8 | 3 | 3 | 40 ms |
| H9 | 6 | 1.5 | 30 ms (mid-bucket) |
| H10 | 8 | 1 | 30 ms (mid-bucket) |

**Truth:** tune's level at R; the share of requests meeting both SLOs there decides whether
the rate fits (>= 90%).

**Pass criteria (each row):**
1. The rate read is within 10% of the offered rate.
2. If tune's level fits, the input and output lengths read are within 10% of tune's.
3. The arrival CV read is within ±0.6 of the offered CV.
4. The TTFT-met and TPOT-met shares read are within 10 points of tune's.
5. The verdict is OVER exactly when tune's level does not fit.

The fix passes if at least 4 of 5 rows pass.
