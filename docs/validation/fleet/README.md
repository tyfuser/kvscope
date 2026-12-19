# Fleet mode on a real Prometheus (pre-registered 2026-12-15)

Fleet mode (`kvscope headroom --prometheus`, `kvscope exporter --prometheus`) was only tested on
recorded query_range answers. This runs it end to end once, before it ships in 0.8.0.

**Setup** ([run_fleet.sh](run_fleet.sh)):
- Three vLLM 0.32 replicas of Llama-3-8B-Instruct, one A800 each (GPUs 0-2).
- Prometheus v3.5.0 scrapes them every 5 s, each target labelled `pod="vllm-r0..r2"`.
- `vllm bench serve` loads each replica open loop (Poisson) at its own rate for 400 s. The
  workload is the rematch's R8: 768 prompt / 96 output tokens, `--ignore-eos`. The rates are
  3.0, 7.5 and 2.0 req/s. One replica is deliberately near capacity and the fleet is not.
- At 330 s into the load:
  - fleet mode reads the last 240 s from Prometheus (step 5 s);
  - plain `headroom` reads each replica's own /metrics for 60 s.

  Both use the rematch calibrations (`../rematch/l3cal1-3.json`), with SLO TTFT ≤ 0.4 s and
  TPOT ≤ 30 ms.
- `kvscope exporter --prometheus` runs beside them from the start of the load, and its
  /metrics is saved at the same moment (F6, added before the run).
- Afterwards, `kvscope twin check` scores the twin on the three `vllm bench serve` result files.

**What the twin says beforehand.** These calibrations give 8.87 req/s per replica for this
workload, with an 80% interval of 7.61–10.35. So the expected output is:
- vllm-r1 TIGHT (7.5 > 0.8 × 7.61); vllm-r0 and vllm-r2 OK;
- fleet OK at about +53% headroom;
- 2 replicas needed with 20% spare, or 3 at the interval's low end;
- an uneven-load note naming vllm-r1.

**Pass criteria, fixed now:**

| | criterion |
|---|---|
| F1 | Each replica's rate read from Prometheus is within 10% of the rate `vllm bench serve` sent it. |
| F2 | Mean prompt and output lengths read from Prometheus are within 3% of 768 and 96. |
| F3 | Each replica's capacity in fleet mode is within 10% of what plain `headroom` computes from that replica's own /metrics. |
| F4 | Verdicts as listed above, with 2 replicas needed and the uneven-load note naming vllm-r1. |
| F5 | `twin check` runs on the real files, and its measured SLO attainment matches the bench's own goodput-style count, recomputed by hand from the same file. |
| F6 | `kvscope exporter --prometheus`, running beside the fleet from the start of the load, serves `kvscope_up 1` and the same replicas-needed and per-replica verdict inputs as the fleet run (headroom within 0.05 of it). |

F1-F3 test the plumbing: reading counters through Prometheus instead of directly. F4 tests the
fleet logic. F6 tests the exporter. F5 tests the `vllm bench serve` parser on real output. None of the five tests
the twin's accuracy; that has its own rounds.

## Result (2026-12-15, 16:32-16:40): all six pass

Raw outputs are in [data/](data/). The `vllm bench serve` result files themselves (13 MB) are
not committed; their logs are.

| | measured | criterion | |
|---|---|---|---|
| F1 rate | vllm-r0 2.98 vs 3.03 sent, vllm-r1 7.56 vs 7.49, vllm-r2 1.95 vs 1.98 (max error 1.8%) | within 10% | pass |
| F2 lengths | 768.0 / 96.0 on every replica | within 3% | pass |
| F3 vs plain `headroom` | capacity 8.87 / 8.69 / 8.69 vs 8.87 / 8.87 / 8.87 (max 2.1%; the gap is the arrival CV, read as 1.1 from 5 s steps and 1.0 from 1 s samples) | within 10% | pass |
| F4 logic | vllm-r1 TIGHT, vllm-r0 and vllm-r2 OK; fleet OK at +52%; 2 replicas needed (3 at the interval's low end); the note names vllm-r1 | as predicted | pass |
| F5 `twin check` | measured attainment 100% / 96.9% / 100%, equal to a hand count from the same files; the twin said 100% / 98.9% / 100%; pass/fail agreement 3 of 3 | parser correct | pass |
| F6 exporter | `kvscope_up 1`, `kvscope_fleet_replicas_needed 2`, fleet headroom 0.528 vs 0.524 | within 0.05 | pass, with a deviation (below) |

The `twin check` table also shows where the twin is weaker. At 7.5 req/s it puts the p90 TTFT
at 166 ms; the measured value is 201 ms. TPOT p90 is close: 25 vs 27 ms.

**What went wrong on the way:**
- **The first attempt (16:17) is discarded.** The script was started twice by mistake, 17 s
  apart, and the two copies' containers collided. Nothing from it is used; it is kept on the
  server as `fleet.bad`.
- **The exporter's /metrics was read about 40 s late (F6 deviation).** In the valid run, the
  script's `wait` also waited for the exporter, which never exits. The exporter's /metrics
  was therefore read by hand at 16:39:57, about 40 s after the planned moment. Its estimate is
  refreshed every 30 s, so it was computed within the load or within seconds of its end. The
  script now waits for the specific processes.
- **`fleet.txt` is not used for scoring.** The human-readable fleet output in `fleet.txt` was
  produced after the load ended, so its 240 s window is partly idle and its rates are lower.
  F1-F4 are scored on `fleet.json`, taken at 330 s as planned.
