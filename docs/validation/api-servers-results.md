# kvscope twin: `--api-server-count` results

Pre-registration: [api-servers-prereg.md](api-servers-prereg.md) (commit e118893, written before
any truth run). Scored with `scoreapi.py`; predictions are the committed values. The scoring scripts (`scoreapi.py`, `evalapi.py`) and the twin extension that made these predictions are on branch `feat/api-servers`; the extension was not merged.

**Verdict: failed both bars.** Bar 1 missed by 0.7 points on the mean (10.7% against 10%);
the count criterion (15/18 within 15%) was met exactly. Bar 2 failed on PD. The twin got the
direction right (which workloads gain from more API processes and which do not) but not the
size of the gain, and it does not model the loss from going beyond two processes.

## Results

Truth is the mean over seeds 1-2 of the midpoint of [last pass, first fail], measured with
`kvscope tune --client-procs 8` against vLLM 0.32.0, one A800 per run. req/s:

| key | workload | x1 pred / truth | x2 pred / truth | x4 pred / truth |
|---|---|---|---|---|
| PA | 0.5B 128/128 | 133.72 / 142.44 (-6%) | 153.72 / 171.64 (-10%) | 153.72 / 143.74 (+7%) |
| PB | 0.5B 512/128 | 122.32 / 107.22 (+14%) | 122.32 / 108.37 (+13%) | 122.32 / 108.83 (+12%) |
| PC | 0.5B 768/192 lognormal | 59.83 / 69.20 (-14%) | 59.68 / 65.14 (-8%) | 59.68 / 63.08 (-5%) |
| PD | 0.5B 64/256 | 78.03 / 83.96 (-7%) | 83.66 / 114.01 (**-27%**) | 83.66 / 105.09 (**-20%**) |
| PE | 1.5B 128/128 | 130.32 / 113.29 (+15%) | 132.87 / 122.66 (+8%) | 132.87 / 118.85 (+12%) |
| PF | 7B 256/128 | 25.02 / 24.12 (+4%) | 25.02 / 24.23 (+3%) | 25.02 / 23.67 (+6%) |

- Bar 1: mean |err| 10.7%, 15/18 within +-15%. **Fail** (needed <= 10% and >= 15/18).
- Bar 2, measured 1 -> 2 gain against predicted:

| key | measured | predicted | agree on >= 10%? |
|---|---|---|---|
| PA | +20.5% | +15.0% | yes |
| PB | +1.1% | +0.0% | yes |
| PC | -5.9% | -0.3% | yes |
| PD | **+35.8%** | +7.2% | **no** |
| PE | +8.3% | +2.0% | yes |
| PF | +0.4% | +0.0% | yes |

**Fail** on PD.

## What the twin got wrong

1. **PD's gain is far larger than predicted.** PD (64 in / 256 out) streams the most output
   tokens per second. One API process is the bottleneck by a wider margin than the twin's
   per-token front-end cost implies, so the twin under-states both the x1 limit's tightness and
   the relief from a second process. The front-end cost is calibrated from one process at
   moderate load; at PD's ~25-30k streamed tokens/s it is evidently higher (or less parallel
   with the engine) than the calibration shows.
2. **Four processes are worse than two** for the workloads that gain (PA 172 -> 144, PD 114 ->
   105), and slightly worse for PC and PF. The twin's claim was "flat beyond two". The likely
   cause is extra processes competing with EngineCore for CPU and IPC, which the twin does not
   model. This is a real, useful finding for users: `--api-server-count 2` is the sweet spot
   here, and 4 costs capacity.
3. **The x1 errors are already up to 15%** (PB +14%, PE +15%, PC -14%). Part of the failure is
   the base twin's known weakness on small, CPU-bound models (holdout 4: 0.5B 8-25% off),
   rather than the API-server extension itself.

What held: PB, PC, PE and PF, which the twin said would not gain from a second process, did not
(+/- 8%). PA, the one it said would gain, did. PF (7B) was within 6% everywhere.

## Measurement problems found and fixed during this run

The truth runs were done three times. Only the third counts; the first two are archived on
the A800 (`res/run1`, `res/run2`) and were not scored.

- **Run 1:** five jobs hung for over two hours. Cause: `tune`'s adaptive check rescanned the
  whole level every second, and when it fell behind it throttled sending to ~1 req/s.
  Fixed in 9bc4f6f (incremental check, wall-clock cap, per-level `client_late`).
- **Run 2:** jobs hung again, for a second reason: when the client was behind schedule, a
  pass/fail verdict set the level's end to real time, ahead of every arrival, so the level
  never ended. Fixed in 9783849. The new `client_late` field also showed that with 2 or 4 API
  processes the single-process client sent 5-85% of requests late at 94-138 req/s: it was
  measuring its own limit, not the server's.
- **Run 3:** `tune` now sends from several processes (aa04847, `--client-procs`). Checked
  first on the A800: 1 vs 8 client processes on the same 1-API-process server gave 154 vs 151
  req/s; at 2 and 4 API processes no request was sent late up to 209 req/s. In run 3,
  `client_late` is 0 at every level of all 36 runs, and `scoreapi.py` refuses any run where it
  exceeds 1%. GPU 3 was taken by another user, so run 3 used seven GPUs.

These fixes changed the measuring tool after pre-registration. They did not touch the twin or
its predictions, and they apply equally to every scenario. Run 2's numbers (single-process
client) were lower at 2-4 API processes, e.g. PD x4 94 vs 105 now. Scoring against them would
have favoured the twin, which predicted small gains.

## Next

- Do not claim `--api-server-count` prediction as validated. Ship `twin predict
  --api-server-count` as experimental, with this result linked, or hold it back.
- The model change suggested by the data is a CPU contention term: each extra API process takes
  CPU time from the engine, so capacity peaks at a small count. Any fit to these 36 runs is
  post hoc and needs a new pre-registered set.
- `tune --client-procs` is a fix in its own right. Any user measuring a fast server with the
  old single-process client got a capped number.
