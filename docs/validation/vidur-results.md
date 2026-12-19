# Results: kvscope twin vs Vidur on Llama-3-8B (2026-12-14)

Pre-registration, with both simulators' predictions committed before any measurement:
[vidur-prereg.md](vidur-prereg.md).
- Measured truth: `kvscope validate run`, two seeds per scenario, vLLM v0.32.0, one A800 each.
- Raw tune reports: [vidur/runs](vidur/runs).

| scenario | workload | SLO TTFT / TPOT | measured (req/s) | kvscope | error | Vidur | error | closer |
|---|---|---|---|---|---|---|---|---|
| V1 | 1024 / 256 lognormal | 1 s / 40 ms | 5.22 | 5.33 | +2.2% | 5.06 | -3.0% | kvscope |
| V2 | 512 / 128 fixed | 0.5 s / 30 ms | 11.54 | 10.39 | -10.0% | 10.30 | -10.8% | kvscope |
| V3 | 2048 / 256 lognormal | 2 s / 50 ms | 3.13 | 3.08 | -1.4% | 2.70 | -13.6% | kvscope |
| V4 | 256 / 512 lognormal | 1 s / 30 ms | 7.89 | 6.34 | -19.6% | 8.38 | +6.2% | Vidur |
| V5 | 4096 / 128 fixed | 3 s / 50 ms | 2.00 | 1.71 | -14.6% | 1.27 | -36.7% | kvscope |
| V6 | 1024 / 256 lognormal, CV 2 | 1 s / 40 ms | 4.94 | 4.64 | -6.2% | 4.31 | -12.8% | kvscope |
| V7 | 1024 / 256 lognormal | 1 s / 25 ms | 4.32 | 3.93 | -9.1% | 3.79 | -12.3% | kvscope |
| V8 | 512 / 512 lognormal | 2 s / 60 ms | 6.83 | 5.70 | -16.6% | 7.41 | +8.6% | Vidur |

| score (pre-registered) | kvscope twin | Vidur |
|---|---|---|
| mean absolute error | **10.0%** | 13.0% |
| within 15% | 6/8 | **7/8** |
| closer to the measurement | **6/8** | 2/8 |
| GPU time before the first prediction | 8 min (3 calibrations) | none (shipped profiles) |
| time per prediction (same laptop) | **~5 s** | 257-328 s (+7 min once) |
| inside kvscope's own 80% interval | 5/8 | - |

**Verdict, by the pre-registered rule: kvscope matches or beats Vidur on MAE** (10.0% vs
13.0%). It is closer in 6 of 8 scenarios and about 60x faster per prediction. Vidur has one
more scenario within 15%.

**Where each one fails.**
- kvscope under-predicts decode-heavy workloads: V4 (-20%) and V8 (-17%), the two
  scenarios with output length >= prompt length. Vidur wins exactly those two.
  [twin-bench.md](twin-bench.md) traces the gap to the twin's cost for decodes in steps that
  also prefill: one coefficient on batch x context, fitted at 2048-token contexts.
- Vidur under-predicts prompt-heavy workloads: V5, 4096-token prompts, -37%, and V3, -14%.
  This is consistent with its prefill profiles coming from older kernels than vLLM 0.32's.
  Other evaluations also report large Vidur errors on vLLM, partly from its scheduler
  differing from vLLM v1's: Frontier (arXiv 2605.21312) and BLIS (arXiv 2610.14255).
- Both simulators err low on V2 (short requests, tight TTFT) by 10-11%.
- kvscope's errors lean low: 7 of 8 are under the measurement. A capacity plan from it errs
  toward too many replicas, not too few. With these points as its validation set
  (`--validation`), its median bias here is x1.11.

**Cross-model.** The twin was developed on Qwen2.5 only, and Llama-3-8B is its first other
model family. Its error here (10.0%) is in line with the Qwen held-out set (holdout4: 9.0%).

**Caveats.**
- One model, one GPU type, one vLLM version, eight scenarios, so the scores are rough.
- Vidur used its shipped A100 profiles on an A800. The two have the same compute and memory
  bandwidth, but Vidur could do better with profiles taken on this machine. That is a GPU
  setup cost too, and its profiler needs a forked inference engine (sarathi-serve).
- `kvscope exporter --twin` ran beside V1's server during the measurements, and served
  headroom, capacity and live SLO shares from real traffic
  ([snapshot](vidur/exporter_metrics.txt)). The snapshot was taken during tune's closed-loop
  probe, not steady traffic, so it is not a check of the numbers.

## Rematch (2026-12-15)

kvscope 0.7.0 on eight new scenarios, pre-registered: 10.3% vs Vidur 16.4% mean error,
kvscope closer on 6 of 8, but its 80% intervals covered only 3 of 8. See
[rematch/README.md](rematch/README.md).
