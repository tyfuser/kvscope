# kvscope profile on real vLLM, and what it says about the twin

## 1. First runs (2026-12-15, exploratory)

Qwen2.5-0.5B and Llama-3-8B on one A800 each, vLLM 0.32, `run_profile.sh`. Decode at batch 1,
8, 32 and 128, 512-token prompts, continuous load. Only pure-decode steps are counted: vLLM
annotates each step with its prefill/decode mix, and steps that also prefill are dropped.
Traces are not committed (40 MB); the tables below are their output.

| ms per decode step | batch 1 | 8 | 32 | 128 |
|---|---|---|---|---|
| Llama-3-8B: step (GPU idle) | 11.05 (2%) | 11.17 (1%) | 14.40 (0%) | 22.23 (1%) |
| Llama-3-8B: twin's engine step, 3 calibrations | 10.75-10.79 | 11.30-11.35 | 14.38-14.41 | 26.20-26.39 |
| Qwen2.5-0.5B: step (GPU idle) | 2.44 (11%) | 2.48 (9%) | 2.99 (18%) | 4.93 (26%) |
| Qwen2.5-0.5B: twin's engine step | 2.14-2.20 | 2.24-2.27 | 2.55-2.58 | 5.18-5.88 |

**What these runs show:**
- **The twin's step model matches the trace for Llama-3-8B up to batch 32.** The two agree
  within 3%, although the twin was fitted to client-side token timings on another day and
  never saw a trace.
- **At batch 128 the twin's step is too slow: +18% for Llama-3-8B, +5 to +19% for 0.5B.** A
  step that is too slow means a capacity that is too low. That matches the twin's standing
  negative bias on these two models in `twin_bench.py`: -5.5% for Llama-3-8B and -7.6% for
  0.5B.
- **0.5B is CPU-paced.** Its GPU sits idle for 18-26% of each step at batch 32-128, against
  0-2% for 8B. The twin's API-server stage there (5.4 ms) is as long as its engine step, so
  the host CPU sets the pace from two directions.

## 2. Pre-registered: the context cost at large batch (written 2026-12-15, before the run)

**Hypothesis.** The twin's batch-128 gap comes from its per-token context cost: the cost of
reading one cached token's KV in a decode step.

**What the twin says.** It uses 104-106 us per 1000 context tokens per step, at every batch
(l3cal1-3; no per-batch table). The roofline floor for this model is 73: 131072 bytes of KV
per token at 0.88 x 2.039 TB/s. Batch 128 at a mean context of 640 already shows
6.93 ms / (128 x 640) = 85 us of attention per 1000 tokens.

**Measurement.** `run_ctx.sh` uses Llama-3-8B on one A800, as above. It runs
`kvscope profile --batch 32,128` twice, with `--input-len 128` and with `--input-len 2048`,
giving mean contexts of 256 and 2176. The slope is

`slope_b = (step_2176 - step_256) / (b x 1920)`, in us per 1000 context tokens.

The slope cancels the profiler's fixed per-step overhead, which a single step time does not.

**Twin predictions (l3cal1):**

| | step at ctx 256 | step at ctx 2176 | slope |
|---|---|---|---|
| batch 32 | 13.13 ms | 19.51 ms | 103.9 |
| batch 128 | 21.09 ms | 46.62 ms | 103.9 |

**Criteria, fixed now:**
- **H1.** The measured slope at batch 128 is at least 10% below the twin's, so below 94.
- **H1 holds:** the twin's context cost is too high at large batch. The fix is to fit the
  context cost per batch from long decode runs, or to take it from a profile. That fix is
  then checked on the Llama-3-8B scenarios of `twin_bench.py`. Those scenarios are not held
  out, so that check will be labelled as such, not reported as a test.
- **H1 fails** (the slope is within 10% of the twin's): the batch-128 gap is in the
  batch-dependent part, the decode table beyond batch 64. It is not in the context cost.
- **Either way:** if the batch-32 slope differs from the batch-128 slope by more than 15%,
  that is a finding too. The context cost would then depend on batch, which a single
  `ctx_cost` cannot express.

## Result

Not run yet.
