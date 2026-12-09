# kvscope twin: second held-out validation (pre-registered)

Written 2026-12-09 before any of these scenarios was measured. The first held-out set (K-T)
was used for diagnosis after its results came in, so it no longer counts as held-out.

- Model code frozen at commit `6f69a7f` (feat/twin). No change to the model until all
  numbers below are reported.
- Calibrations: three per model, taken with the current calibration code (v2cal1-3; 1.5B
  on an idle machine this time). Each scenario is predicted from each calibration; the
  median is the prediction, min-max is its range.
- Truth: `kvscope tune` with the re-bisect fix (5660406), seeds 1-3, one GPU each, vLLM
  0.32.0 on A800-80GB. Truth = midpoint of each run's [last pass, first fail], averaged
  over the 3 runs. The mean of the reported sustained rates is shown too.
- Prediction settings: `seeds=(0, 1)`, `n_requests=1500`, `token_offset=31`.
- Bar, stated in advance: mean |err| <= 10% and >= 8/10 within +-15%.
- Expected weak spot, stated in advance: small models at high request rates (X, AA), where
  the API server's CPU limits the server and the twin is known to over-predict.

| key | model | server flags | workload | SLO TTFT / TPOT |
|---|---|---|---|---|
| U | 7B | default | 512 / 128, fixed | 0.5 s / 30 ms |
| V | 7B | --max-num-batched-tokens 4096 | 4096 / 256, lognormal | 3 s / 60 ms |
| W | 7B | --max-num-seqs 128 | 1024 / 512, lognormal | 2 s / 50 ms |
| X | 0.5B | default | 1024 / 512, lognormal | 1 s / 20 ms |
| Y | 0.5B | --max-num-batched-tokens 2048 | 4096 / 128, fixed | 1 s / 50 ms |
| Z | 0.5B | KV 512 blocks (8k tokens), max-model-len 4096 | 512 / 256, fixed | 2 s / 50 ms |
| AA | 1.5B | default | 256 / 256, fixed | 0.5 s / 20 ms |
| AB | 1.5B | default | 2048 / 512, lognormal | 2 s / 40 ms |
| AC | 1.5B | --max-num-seqs 32 | 1024 / 128, fixed | 1 s / 30 ms |
| AD | 1.5B | KV 1024 blocks (16k tokens), max-model-len 8192 | 1024 / 1024, lognormal | 2 s / 60 ms |
