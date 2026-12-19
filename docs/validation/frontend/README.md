# Diagnosis: why the twin over-predicts Qwen2.5-1.5B at high request rates (2026-12-19)

Post-hoc work on one host, so none of it is a test. The test is pre-registered separately.

**The miss.** In [../engconfirm2](../engconfirm2/README.md) the twin over-predicted Qwen2.5-1.5B on
both new GPUs:
- RTX PRO 5000: D1 +24%, D7 +22%;
- RTX 5880 Ada: D1 +21%, D6 +20%, D7 +24%.

Its error on the 7B and 8B models was much smaller. The validation sweeps show what the real server
does (PRO 5000, D1, 384/640 lognormal; `running` is vLLM's own gauge):

| Rate (req/s) | Running | Client TPOT p50 | Attainment |
|---|---|---|---|
| 18.94 | 138 | 10.9 ms | 100% |
| 19.65 | 134 | 10.8 ms | 100% |
| 20.36 | 377 | 33.7 ms | 51% |
| 23.20 | 739 | 82.9 ms | 3% |

The collapse is abrupt. Output throughput tops out at about 12k tok/s and then falls as more
requests pile up: 13k tok/s at 130 running, 11k at 377, 9k at 739. In the twin it keeps rising.

**Not the load generator** ([probe.sh](probe.sh), [sampler.py](sampler.py)). The same rates were run
with 4 and with 8 client processes, and attainment was the same at every rate:

| Rate (req/s) | 4 processes | 8 processes |
|---|---|---|
| 25.3 | 95% | 95% |
| 26.95 | 60% | 62% |
| 28.6 | 44% | 44% |

Client processes used at most 5-11% CPU each. The engine's own running count blows up too, so the
engine itself is slow.

**Not the CPU** ([probe2.sh](probe2.sh), [sampler2.py](sampler2.py)). In the collapse:
- the engine ran 3-12 steps/s with 700-1000 running;
- the GPU was at 100% utilisation and its 350 W power limit, with the SM clock pulled from 2.54 to
  about 2.35 GHz;
- the engine core process used 12-37% of one CPU.

**Not batch size or context alone** ([bigctx.py](bigctx.py)). Closed bursts (every request
decoding, nothing arriving) cost what the twin says, up to batch 1024 with long contexts:

| Batch × context | Measured | Twin |
|---|---|---|
| 512 × 730 | 21.2 ms | 23.5 ms |
| 1024 × 730 | 41.1 ms | 47.9 ms |
| 1024 × 1430 | 70.1 ms | 66.2 ms |

**Not uneven lengths** ([spread.py](spread.py)). Lognormal prompt lengths (σ 0.6) in one batch cost
3-10% more than equal ones with the same mean.

**It is the mixed step** ([mixrate.py](mixrate.py)). B long streams decode while short prompts arrive
open-loop. The step time is the engine's step counter over 8 s.

| Batch (730-token context) | Pure decode | 62-token prompts at 100/s | 286-token prompts at 30/s |
|---|---|---|---|
| 128 | 10.8 ms | 17.7 ms | 16.3 ms |
| 256 | 14.7 ms | 48.2 ms | 39.0 ms |
| 512 | 24.6 ms | 87.0 ms | 82.5 ms |

With the share of steps that took a prompt in (Poisson), the extra cost per mixed step is about
7.5, 28 and 53 ms at batch 128, 256 and 512. That is nearly the same for 1 or 9 prompts per step and
for 62- or 286-token prompts. A step that prefills anything runs its decodes' attention in the
prefill kernel, and that costs more than the decode kernel, by more the more context it reads.

Under real traffic at about 130 running, the same penalty fits at about 3 ms, with 320-token
contexts. So the penalty scales with the decode context (batch × context), at a per-token rate
that grows with batch. At high request rates nearly every step is mixed, so throughput falls as
the batch grows, and any burst tips the server over.

**What the twin had.** `ctx_mixed`, a per-context-token cost of mixed steps fitted at batch 32: 35
ns/token for this model, against about 80 ns/token here at batch 128 and 140-150 at batch 256-512. The removed
engine-timed table ([../engconfirm](../engconfirm/README.md)) was a per-step constant in seconds,
from vLLM's prefill histogram, which also holds the decode step in flight and queueing.

**The fix** (`src/kvscope/twin.py`):
- Calibration step 6 is now "mixed steps on a busy engine". It runs at batch 32, 128, 256 and 512
  (below the batch cap and the KV limit), with 64-token prompts at about one per pure step.
- `_fit_mix_rate` takes the pure step from the decode model, which the closed bursts above
  validate. It turns the measured mean step into a cost per mixed step, takes away the prefill
  and `ctx_mixed`, and divides by the decode context.
- The result, relative to batch 32, is `mix_ctx_table`. The simulator adds `mix_ctx(batch)` ×
  decode context to every mixed step.

Older calibrations have no such samples and predict as before.
