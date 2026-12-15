# Pre-registration: does "what each knob is worth" hold? (2026-12-13)

Committed before measuring. `twin report` for Qwen2.5-7B, 1024/256 lognormal, SLO TTFT 1 s /
TPOT 40 ms, vLLM defaults (docs/examples/twin-report-7b.html), predicts from 7.22 req/s:

| key | change | predicted | predicted change |
|---|---|---|---|
| K0 | none (baseline; same as burst U1 at CV 1) | 7.22 | |
| K1 | `--max-num-seqs 256` | 7.61 | +5.5% |
| K2 | prompts 512 tokens instead of 1024 | 12.35 | +71% |
| K3 | TPOT SLO 60 ms instead of 40 ms | 8.29 | +15% |
| K4 | `--max-num-batched-tokens 4096` | 7.22 | +0% |

Setup as in burst-prereg.md (CV 1, two seeds, `--max-duration 180`). Truth: mean over seeds
of the midpoint of [last pass, first fail]. K0 is U1 at CV 1 from the burst runs.

**Bars.**
1. Direction: K2 and K3 measure above K0 by at least 5%. K1 and K4 measure within ±5% of K0.
   (K1 is the closest call: a ±5% band contains both "+5%" and "no change".)
2. Size: each change is within ±10 percentage points of the predicted change.
