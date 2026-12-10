# kvscope twin: fourth held-out validation (pre-registered)

Written 2026-12-10, before any of these scenarios was measured. Holdout 3 (BA-BJ) was used
to find the calibration-repeatability problem fixed below, so it no longer counts as held-out.

- **Model under test:** commit `2adbe74`, frozen until every result below is reported. It
  includes two changes:
  - the step is max(GPU time, CPU per sequence × running), from 83194b9;
  - ctx_mixed is fitted from the batch-16 and batch-32 points only.
- **Calibrations:** the same three per model (v2cal1-3). Prediction = median, range = min-max.
- **Truth:** `kvscope tune`, seeds 1-3, one A800 each, vLLM 0.32.0. Truth = mean over the
  three runs of the midpoint of [last pass, first fail].
- **Prediction settings:** `seeds=(0, 1)`, `n_requests=1500`, `token_offset=31`.
- **Bar, stated in advance:** mean |err| <= 10% and >= 8/10 within +-15%.

| key | model | server flags | workload | SLO TTFT / TPOT | prediction (req/s) |
|---|---|---|---|---|---|
| BK | 7B | default | 512 / 512, lognormal | 1 s / 40 ms | 8.29 [8.21-8.47] |
| BL | 7B | --max-num-batched-tokens 4096 | 1024 / 128, fixed | 1 s / 30 ms | 7.36 [7.27-7.66] |
| BM | 0.5B | default | 1024 / 256, fixed | 1 s / 20 ms | 41.12 [40.83-43.88] |
| BN | 0.5B | default | 256 / 1024, lognormal | 1 s / 30 ms | 20.04 [18.97-21.53] |
| BO | 0.5B | --max-num-seqs 128 | 512 / 128, lognormal | 0.5 s / 20 ms | 82.17 [81.73-86.89] |
| BP | 0.5B | KV 1024 blocks (16k tokens), max-model-len 4096 | 2048 / 512, fixed | 2 s / 40 ms | 4.41 [4.40-4.43] |
| BQ | 1.5B | default | 256 / 128, lognormal | 0.5 s / 20 ms | 92.63 [88.07-94.28] |
| BR | 1.5B | default | 2048 / 256, fixed | 1.5 s / 40 ms | 15.58 [15.52-15.97] |
| BS | 1.5B | --max-num-seqs 128 | 512 / 512, lognormal | 1 s / 30 ms | 23.43 [23.22-23.46] |
| BT | 1.5B | --max-num-batched-tokens 2048 | 1024 / 512, fixed | 2 s / 50 ms | 18.48 [18.14-20.39] |

Computed with `evalhold4.py` (jobs: `hold4_jobs.txt`) and committed before the first truth run.
