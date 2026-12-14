# Pre-registration: `kvscope headroom` on live vLLM traffic (2026-12-14)

Committed before the runs. Qwen2.5-7B-Instruct, vLLM v0.32.0 (default flags), one A800.
The load is `kvscope tune --rates R --duration 90`, 1024 in / 256 out tokens (lognormal),
SLO TTFT 1 s / TPOT 40 ms. `kvscope headroom --window 60` reads the server while tune runs.
Twin: the three v2 7B calibrations used throughout docs/validation.

| key | rate (req/s) | arrival CV | expected verdict |
|---|---|---|---|
| H1 | 3 | 1 | OK |
| H2 | 6 | 1 | TIGHT |
| H3 | 9 | 1 | OVER |
| H4 | 4 | 2 | OK |
| H5 | 6 | 3 | OVER |

Expected verdicts come from the measured capacity of this workload: 6.9-7.2 req/s at CV 1,
lower when bursty. Tune's own measurement of the same window is the truth for the readings.

**Pass criteria (each row):**
1. Inferred rate within 10% of the offered rate.
2. Mean input and output lengths within 10% of tune's server-side means.
3. Arrival CV within ±0.6 of the offered CV.
4. Live TTFT-met and TPOT-met shares within 10 points of tune's per-request shares.
5. The verdict matches the expected one.

The feature passes if at least 4 of 5 rows pass every criterion.
