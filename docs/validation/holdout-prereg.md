# kvscope twin: held-out validation (pre-registered)

Written 2026-12-09, before any of these scenarios was measured.

- Model code frozen at commit `5ad9ab6` (feat/twin). No change to `twin.py` until every
  number below is measured and reported, whatever the result.
- Development set: scenarios A–J (used while building the twin). Held-out set: K–T below,
  never run against the twin before this file was written.
- Calibration: each model calibrated 3 times against a default-config server
  (`python -m kvscope.twin URL out.json`); every held-out scenario is predicted from each
  of the 3 calibrations, so the spread across calibrations is reported too.
- Truth: `kvscope tune` (0.4.x, prefix-replay fix), seeds 1, 2, 3, one GPU each,
  vLLM 0.32.0 on A800-80GB. Truth = mean of the 3 sustained rates; interval = [min sustained,
  lowest failing rate].
- Prediction settings as for A–J: `seeds=(0, 1)`, `n_requests=1500`, `token_offset=31`.
- Reported: per-scenario error vs the mean, whether the prediction is inside the measured
  interval, mean |err|, max |err|. Pass bar stated in advance: mean |err| <= 10% and
  >= 8/10 within +-15% or inside the interval.

| key | model | server flags | workload | SLO TTFT / TPOT |
|---|---|---|---|---|
| K | 7B | default | 2048 in / 512 out, lognormal | 2 s / 50 ms |
| L | 7B | default | 256 / 1024, fixed (decode heavy) | 1 s / 30 ms |
| M | 7B | --max-num-seqs 64 --max-num-batched-tokens 4096 | 1024 / 256, lognormal | 1 s / 40 ms |
| N | 7B | KV 1024 blocks (16k tokens), max-model-len 8192 | 512 / 512, lognormal | 1 s / 50 ms |
| O | 0.5B | default | 2048 / 256, lognormal | 1 s / 20 ms |
| P | 0.5B | --max-num-seqs 64 | 512 / 128, fixed | 2 s / 10 ms |
| Q | 0.5B | default | 128 / 64, fixed (tiny requests) | 0.5 s / 50 ms |
| R | 1.5B (new model) | default | 1024 / 256, lognormal | 1 s / 40 ms |
| S | 1.5B | --max-num-batched-tokens 2048 | 3000 / 100, lognormal | 1.5 s / 50 ms |
| T | 1.5B | --max-num-seqs 128 | 512 / 512, fixed | 1 s / 20 ms |
