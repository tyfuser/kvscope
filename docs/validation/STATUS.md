# What each feature rests on (audit, 2026-12-21)

One line per feature: what checked it, and how it came out.

**Meaning of "pre-registered".** The predictions and pass bars were committed before the
measurements. A backtest re-predicts data that already exists, so it is not evidence of the same
kind.

## Checked in a pre-registered round, passed

| Feature | Evidence | Result |
|---|---|---|
| `twin predict`, own calibration, A800 | holdout4, confirm, rematch, vidur, genconfig, ctxtable, TP=2 | 3.7-10.4% per round; 7.0% over the README's 88 points |
| `twin predict`, RTX 5090 | [rtx5090](rtx5090/README.md) | 8.5%, 16 points |
| `twin predict`, RTX PRO 5000 | [engconfirm3](engconfirm3/README.md), [engconfirm4](engconfirm4/README.md) | 7.9%, then 5.0% |
| twin against Vidur | [vidur-results](vidur-results.md), [rematch](rematch/README.md) | 10.0 vs 13.0%; 10.3 vs 16.4% |
| TP=2 server calibrated directly | [tp](tp/README.md) | 4.6%, 4 of 4 inside the interval |
| Shared prefixes | [prefix](prefix/README.md) | 10.6% (43.8% without prefix modelling); interval 2 of 4 |
| `headroom` on live traffic | [headroom-results](headroom-results.md) | round 1 failed (3 of 5); fixed; round 2 passed. Verdict right 10 of 10 |
| Fleet mode via Prometheus | [fleet](fleet/README.md) | 6 of 6 checks |
| `twin check` on `vllm bench serve` files | [fleet](fleet/README.md) | part of the 6 checks |

## Checked, failed or not yet meeting the bar

| Feature | Evidence | Result | Status |
|---|---|---|---|
| `twin predict`, RTX 5880 Ada | engconfirm3, [engconfirm4](engconfirm4/README.md) | 10.2%, then 9.3% with +8.5% bias and 11 of 16 inside | not meeting the bar; cause in [overpred](overpred/README.md); [engconfirm5](engconfirm5/README.md) running |
| Built-in 80% interval | [intervals](intervals/README.md) | 74-78% coverage in time order | a ±17% rebuild is proposed, not adopted |
| `--gpu` transfer to another GPU | [rtx5090](rtx5090/README.md), [gpus2](gpus2/README.md) | 58% low; then 14% on one GPU, 67% on the other | experimental |
| `--tp` transfer from TP=1 | [tp](tp/README.md) | 13-16%; wrong call on 1 of 3 | experimental |
| Bursty arrivals | [burst-results](burst-results.md) | both bars failed | experimental (README "What failed") |
| What a knob is worth | [knobs-results](knobs-results.md) | 3 of 4 right; K3 failed | in `twin report` |
| `--api-server-count` | [api-servers-results](api-servers-results.md) | 10.7% against a 10% bar; PD case failed | experimental |
| Small models (0.5B, CPU-bound) | [cpu-regime](cpu-regime.md), holdout rounds | about 17% | twin warns when this regime applies |
| Surge recovery (`agent`) | [agent-trap-results](agent-trap-results.md) | all three hypotheses failed | experimental |

## Not checked against measurement yet

| Feature | What it rests on | What would check it |
|---|---|---|
| `ab` (is B better than A?) | runs A B B A and calls a difference only beyond the run-to-run spread | A/A runs (how often it calls a difference that is not there), plus a known real difference (how often it finds it) |
| `tune --baseline` (CI regression gate) | the same spread argument, with a 10% tolerance | the same A/A runs: how often an unchanged server trips the gate |
| `twin advise` (fp8, GPU, TP gains) | roofline estimates | measured fp8 / KV-fp8 gains on one GPU |
| `headroom --online` (drift correction) | the twin's TPOT ratio on live traffic | a run where the GPU's speed changes mid-way |
| `autotune` | one A800 study ([autotune-twin](autotune-twin.md)): skips right, one worse config found and fixed | a pre-registered run against a hand-tuned config |
| `tune` itself | open-loop method; seeds differ by 3-10% ([noise](noise/README.md)) | the noise runs in engconfirm5 add steep scenarios |
| `profile`, `prefix-xray`, live dashboard | read the engine's own metrics | not a prediction, so nothing to score |

## Backtests (not evidence of the same kind)

- [ablation](ablation/README.md): only the mixed-step cost matters (8.5% → 19.1% without it).
  A throughput formula from the same calibration is 67.7% off.
- [ctxref](ctxref/README.md), [overpred](overpred/README.md): each correction was backtested on
  all rounds before its pre-registered test.
