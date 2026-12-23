# Diagnosis: why the twin missed on the RTX PRO 5000 and RTX 5880 Ada (2026-12-17)

Post-hoc work on the [gpus2](../gpus2/README.md) truths, so none of it is a test. The test is
[../engconfirm](../engconfirm/README.md), pre-registered before it ran.

> **Outcome (2026-12-18).** The engine-timed mixed table described below failed that test on
> both cards. It made predictions ~12% low, and it is no longer fitted. Decode to the batch
> cap and the server's own limits stay. See [../engconfirm](../engconfirm/README.md#result-2026-12-18-failed-the-engine-timed-mixed-table-is-out-of-the-default-fit).

## 1. Engine limits: real, but not the cause

vLLM 0.32 picks `max_num_seqs` / `max_num_batched_tokens` by GPU memory:
- 1024/8192 on the PRO 5000 (72 GB);
- 256/2048 on the 5880 (48 GB) and the RTX 5090.

The twin assumed 1024/8192 everywhere. [posthoc.py](posthoc.py) re-predicted all three rounds
with each pair of limits. Getting the limits right does not close the gap: PRO 5000
13.5 → 11.1–13.5% and 5880 10.5 → 10.5–11.6%.

## 2. Large batches cost more than the twin extrapolated

[levels.py](levels.py) simulates every passing sweep level and compares it with the server.
Near capacity on Qwen2.5-1.5B, on every GPU, the server ran at:
- TPOT ×1.27–1.37 the twin's;
- ×1.33–1.41 the sequences.

Probes ([probe.py](probe.py) client-side, [probe2.py](probe2.py) engine-side, from vLLM's
prefill-time histogram) found two underestimates, both growing with batch.

**Decode beyond the calibrated batch 256.** The twin extrapolated past it.

| PRO 5000, decode alone | Engine | Twin |
|---|---|---|
| q15, batch 512 | 14.9 ms | 11.6 ms |
| l3, batch 768 | 89.5 ms | 68.7 ms |

**Mixed steps** (one 1024-token prefill beside B decoding streams), engine-side minus the
decode step in flight:

| PRO 5000, mixed step | Engine | Twin |
|---|---|---|
| l3, B256 | 221 ms | 165 ms |
| q15, B256 | 70 ms | 37 ms |

On the 5880, q15 at B256 was 125 ms against the twin's 73.

## 3. The fix (src/kvscope/twin.py)

- **Decode.** Calibration times decode up to batch 1024, or the server's cap.
- **Mixed steps.** It times mixed steps engine-side at batch 16/64/128/256/512 with ~1024-token
  background contexts, below the cap. The twin adds what they cost beyond its parts as
  `mix_table`, by decode batch.
  - The table is relative to the batches the prefill table was already fitted at, so that
    share is not counted twice.
  - Points at the batch cap are excluded: the injected prompt queues there.
- **Server limits.** The batch cap comes from the running peak. The token budget comes from
  the number of background stalls while an 8000-token prompt prefills; vLLM does not count
  token-less prefill chunks as steps in its histogram.
- **Defaults.** `EngineSpec` limits default to 0, meaning the calibrated server's values.
  Calibrations made before this keep 1024/8192 and predict exactly as before.

Bugs found while doing this (all fixed before the recalibrations used here):
- vLLM records a request's prefill time only when the request finishes, so waiting on that
  histogram timed injections after the background had ended.
- Counting steps per request read 32768 tokens on a server running 8192.

## 4. Backtest ([backtest.py](backtest.py))

The 16 gpus2 scenarios per target, from three new calibrations per model:
[recal.sh](recal.sh) first, then [recal2.sh](recal2.sh) for runs that overlapped blender,
which redoes any run that sees blender at any point. Old = the gpus2 plans.

| Target | Old MAE | New MAE | Llama-3-8B | Qwen2.5-7B | Qwen2.5-1.5B |
|---|---|---|---|---|---|
| PRO 5000 | 13.5% | 11.4% (bias −6.8) | 9.4 → 12.3 | 14.0 → 13.5 | 21.0 → 7.3 |
| 5880 | 10.5% | 9.9% (bias −1.0) | 8.9 → 11.8 | 10.5 → 7.5 | 13.5 → 8.6 |

Variants tried on the same truths are recorded here so the choice is visible:
- without the mixed table ([backtest_variant_nomix.py](backtest_variant_nomix.py)): 12.6% and
  10.6%;
- without `ctx_mixed` ([backtest_variant_noctxmix.py](backtest_variant_noctxmix.py)): 10.1% and
  11.9%.

Neither was adopted. Dropping `ctx_mixed` helps the PRO 5000 and hurts the 5880 by about as
much. An engine-side probe ([run_ctxprobe.sh](run_ctxprobe.sh), batch 64 at
~300 vs ~3100-token contexts) puts `ctx_mixed` for Llama-3-8B at about 2.2e-7 s/token on the
PRO 5000 and 4.4e-7 on the 5880. That matches the fitted values (1.7–1.8e-7 and
5.0–5.5e-7), so dropping it had no physical basis.

**Caveats.**
- The new calibrations were made at midday and the truths at night. Llama-3-8B's prefill
  moved about 5% between those sessions, which accounts for part of its worse score.
- Llama-3-8B was already biased low on these two GPUs, and not on the RTX 5090. The fix does
  not address that.
