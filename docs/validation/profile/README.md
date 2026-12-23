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

## Result of section 2 (2026-12-15, 17:04-17:09): H1 holds, and the cost depends on batch

| Llama-3-8B, ms per decode step | ctx 256 | ctx 2176 | slope, us per 1000 ctx tokens | twin |
|---|---|---|---|---|
| batch 32 | 12.83 | 19.31 | **105.5** | 103.9 |
| batch 128 | 18.98 | 36.44 | **71.0** | 103.9 |

- **H1 holds.** At batch 128 the measured slope is 71.0, 32% below the twin's 103.9 and under
  the 94 the criterion set.
- **The cost depends on batch.** At batch 32 the slope is 105.5, which matches the twin
  (+1.5%). It is 49% higher than at batch 128, so a single context cost cannot describe both.
  At batch 128 attention runs at the bandwidth roof (73); at batch 32 it reaches 69% of it.
- **Why the calibrations missed it.** `twin calibrate` does measure the context cost at batch
  8, 32 and 128. On Llama-3-8B the batch-128 point (2048-token prompts) did not fit its
  KV-memory guard and was skipped, so the per-batch table was left out. With fewer than three
  batches the twin uses one value, fitted at batch 8 and 32.

**The follow-up check (on existing data, not a test).** I gave the l3 calibrations a per-batch
context cost: their own value at batch 32 and that value x 71.0 / 105.5 at batch 128. With
that, I re-scored the 8 Llama-3-8B scenarios of `twin_bench.py` (`--variant ctx_profiled`).
These scenarios were used in developing the twin.

| | MAE | bias | worst |
|---|---|---|---|
| as calibrated | 7.3% | -5.5% | -15.7% (V4) |
| context cost per batch | **4.4%** | **-1.6%** | -12.1% (V5) |

## 3. Pre-registered: the fix in `twin calibrate` (written 2026-12-15, before the run)

**The change.** `twin calibrate` no longer skips the batch-128 context point when 2048-token
prompts don't fit. It shortens the prompts to fit instead (0.7 x KV tokens / batch - 300).
That gives Llama-3-8B a per-batch context cost from its own measurements, with no profile.

**The test.** Three new calibrations of Llama-3-8B, today, on one A800, made with the changed
code (`run_recal.sh`). They are scored on the same 8 Llama-3-8B scenarios. Those scenarios'
measured capacities are from earlier sessions. The drift study puts the session-to-session
spread at about 1.4% SD, which adds that much noise.

**Criteria, fixed now:**
- **H3a.** Each new calibration's context table has a batch-128 entry 20-45% below its
  batch-32 entry. The profile gave 33%.
- **H3b.** The 8 scenarios' MAE is at most 5.5% (old calibrations: 7.3%), and the mean
  bias is within +-3% (old: -5.5%).
- **If H3b fails but H3a holds:** the table is right but something else offsets it. The
  calibrate change is kept only if MAE is no worse than 7.3%.

### Result (2026-12-15, 17:16-17:29): both pass

Three calibrations, [recal/](recal/), scored with
`twin_bench.py --sets llama --cals docs/validation/profile/recal`.

| | l3cal1 | l3cal2 | l3cal3 |
|---|---|---|---|
| context cost, batch 8 / 32 / 128 (us per 1000 tokens) | 80.0 / 106.3 / 74.5 | 79.7 / 104.7 / 74.8 | 82.1 / 105.1 / 74.7 |
| drop from batch 32 to 128 | 30% | 29% | 29% |

- **H3a passes.** All three tables have a batch-128 entry 29-30% below batch 32, inside
  20-45%. The profile gave 33%.
- **H3b passes.** On the 8 Llama-3-8B scenarios, MAE is **4.2%** (old calibrations: 7.3%),
  mean bias is **+0.1%** (old: -5.5%), and the worst error is -12.5% (V5); all 8 are within
  15%. Per scenario: V1 +10.8%, V2 -0.5%, V3 +1.6%, V4 +0.2%, V5 -12.5%, V6 +0.5%, V7 -3.3%,
  V8 +4.2%.

**What it means.** Profiling the engine (section 1) found that the twin's step was too slow
at large batch. A pre-registered profile experiment (section 2) traced that to one
parameter. A calibration fix then removed the twin's standing bias on this model, tested
with new calibrations against criteria fixed beforehand. The fix is in `twin calibrate`.
Calibrations made before it keep their old context cost; recalibrate to get it.
