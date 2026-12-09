# The CPU-paced regime of small models (profiling, 2026-12-09)

Qwen2.5-0.5B on one A800, vLLM 0.32.0, py-spy 0.4.4 inside the container (SYS_PTRACE).

## What limits the server

- **Closed loop, B streams of 1500-token outputs:**

  | B requested | running | engine step | gen tok/s | API CPU | engine CPU |
  |---|---|---|---|---|---|
  | 32 | 31 | 2.55 ms | 12.4k | 74% | 89% |
  | 64 | 63 | 3.04 ms | 20.5k | 90% | 93% |
  | 96 | 82 | 3.54 ms | 24.0k | 99% | 95% |
  | 128 | 96 | 4.03 ms | 26.5k | 100% | 99% |
  | 192 | 101 | 4.64 ms | 19.2k | 100% | 92% |
  | 256 | 96 | 4.96 ms | 15.0k | 101% | 92% |

  The API server process saturates one core from about 96 streams. Above that, delivered
  tokens/s falls as streams are added.
- **API server profile:** about 2-3% idle. The time goes to per-stream output work: the
  output handler (OutputProcessor, detokenizer, stats) about 25-29%, and the SSE response
  generators about 25-40% (pydantic `model_dump_json` alone 11-14%, plus starlette/uvicorn
  sends). Tokenization is not visible.
- **EngineCore profile:** waiting on the GPU (`Event.synchronize`) is only 13-17% of the
  engine's time. The scheduler's share doubles from batch 64 to 256 (`schedule` 12% -> 26%,
  plus `allocate_slots` and `update_from_output`). At 0.5B the engine is CPU-bound.
- **Under sustained load, step ≈ 42-56 us × running.** Closed loop: 3.04 ms at 63 running,
  4.03 ms at 96, 10 ms at 178. Open loop, collapsed state: 30 ms at 520, 80 ms at 940
  (including prefill). The long decode runs in calibration give 40-54 us (engine step /
  batch at 192 and 256).

## The load generator is not the limit (for tune's truth)

The X workload (1024/512 lognormal) at 30 req/s from one client process or from four (7.5 each):
TPOT 8.2 vs 7.6 ms, step 8.15 vs 7.87 ms. At these rates the client changes things by
5-7%, so the truth runs stand. One process holding 256 *closed-loop* streams does
limit itself (61 running vs 178 from four processes). That is irrelevant for open-loop
truth at these rates, but worth knowing for very high concurrency.

## The server is bistable near capacity

At 34 req/s (X), one run stayed in the good state (12 ms steps, 190 running) and another,
at the same rate, collapsed (30 ms, 520 running). Measured capacity, 33.1, is at this
point. Any model that is slightly too slow or too fast at the operating point lands on the
wrong side, which is why small errors in the per-step terms turn into 20-50% capacity
errors.

## Models tried on top of this (none adopted)

| variant | F | H | X | AA | AB |
|---|---|---|---|---|---|
| released 0.5.0 | 0% | -10% | +27% | +22% | +53% |
| step >= k × running (k from calibration, ~43 us) | -8..-17% | -10% | -22% | -18% | +23% |
| + no arrival_cost, no per-token tokenization cost | -23% | +21% | -16% | -16% | +26% |

The floor alone brackets the truth from below where the released model brackets it
from above. With the floor, the twin's steps at moderate load match the server
(65 req/s: 3.64 vs 3.98 ms, 31 vs 30 running; 90 req/s: 4.86 vs 5.47 ms, 57 vs 59
running). The remaining error comes from the API server terms. They are fitted from a
CPU-seconds regression that charges about 2 ms per 512-token prompt to tokenization, which
the profile does not support.

## Next step

Fit the CPU terms (engine per-sequence cost, API cost per streamed token and per request)
from direct measurements instead of the CPU-seconds regression: one short closed-loop run
with several client processes at a batch past the API's saturation gives the API's
delivery ceiling and the engine's per-sequence cost. Then a third pre-registered held-out
set.
