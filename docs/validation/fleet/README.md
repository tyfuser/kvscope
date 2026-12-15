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

## Result

Not run yet.
