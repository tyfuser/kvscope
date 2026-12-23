# Pre-registration: confirmation windows counted in requests (2026-12-15)

**Why.** The twin's worst miss on the 38 measured scenarios is h2 AD: Qwen2.5-1.5B, KV capped
at 1024 blocks (16k tokens), 1024/1024 lognormal, SLO TTFT 2 s / TPOT 60 ms. The twin
predicts 1.50 req/s, and the measured truth is 2.04 (−27%). The miss is the same with two
independent sets of calibrations.

**What the measurement shows.**
- The passing windows near 2 req/s were short:
  - 17.5 s with 34 arrivals at 2.07 req/s;
  - 36 s with 70 arrivals at 2.23 req/s (the confirmation re-run).
- Attainment was not monotone in rate: 1.45 req/s showed more queueing than 2.07.
- In the twin, a window of 35 requests passes 2.0 req/s 54% of the time and a window of 70
  passes 2.2 req/s 28% of the time. The long-run answer is about 1.5.
- KV-bound regimes with heavy-tailed outputs swing on a few long requests. A window of a few
  dozen arrivals passes rates that do not hold, and `tune` reports the highest lucky pass.

**The change.**
- `tune --confirm-requests N`: a confirmation re-run lasts long enough for N arrivals (capped
  by `--max-duration`, 90 s).
- Currently confirmations last max(30 s, 6 median request lifetimes). On a fast server, 150
  arrivals take a few seconds, so nothing changes.
- It is off by default until this test.

**Test.** Qwen2.5-1.5B-Instruct on an A800, vLLM v0.32.0, `tune --client-procs 4`, 4 seeds
per arm, one run per GPU ([run_window.sh](run_window.sh)).

| key | server | workload | SLO |
|---|---|---|---|
| W1 (KV-bound, as AD) | `--num-gpu-blocks-override 1024 --max-model-len 8192` | 1024/1024 lognormal | TTFT 2 s, TPOT 60 ms |
| W2 (control, compute-bound) | defaults | 1024/256 lognormal | TTFT 1 s, TPOT 40 ms |

Each run's capacity is the midpoint between the reported rate and the lowest failing rate
above it, as in `twin_bench.py`. Arms: `base` (default) and `c150` (`--confirm-requests 150`).

Twin, from [three calibrations](.) of this server, 2026-12-15 12:37
([twin_predictions.json](twin_predictions.json)): **W1 1.50 req/s**, W2 28.38 req/s.

**Hypotheses, fixed now**
- H1: on W1, the mean capacity of c150 is lower than base's, and closer to the twin's 1.50.
- H2: on W1, the spread across seeds (max/min) of c150 is no larger than base's.
- H3 (guard): on W2, the mean capacities of the arms differ by less than 3%, and c150's mean
  wall time is less than 1.3x base's.

**Decision**
- If H1 and H3 hold: `confirm_requests = 150` becomes `tune`'s default.
- H2 is reported either way.
- If H1 fails: the option stays off, and AD's miss is reported as unexplained.

## Result (2026-12-15, scored against the criteria above)

Capacity per run (req/s), 4 seeds per arm, from `runs/`:

| | base | c150 |
|---|---|---|
| W1 seeds | 1.79, 1.73, 1.72, 1.78 | 1.80, 1.60, 1.47, 1.60 |
| W1 mean (max/min) | 1.757 (1.04) | **1.620** (1.22) |
| W2 seeds | 24.23, 26.61, 26.05, 24.68 | 25.35, 26.61, 24.93, 25.81 |
| W2 mean | 25.39 | 25.68 (+1.1%) |
| W2 mean wall time | 673 s | 474 s (0.70x) |

- **H1 holds.** On W1, c150 is lower (1.62 against 1.76) and closer to the twin's 1.50.
- **H2 fails.** c150's spread across seeds is larger (1.22 against 1.04).
- **H3 holds.** On W2 the arms differ by 1.1% (< 3%), and c150 is not slower (0.70x).

**Decision, as fixed above:** H1 and H3 hold, so `confirm_requests = 150` is now `tune`'s
default (and `validate run`'s). The twin's AD miss shrinks from −27% against the old truth
to −7% against c150's mean. H2 is reported: longer windows remove the lucky high passes but
not the seed-to-seed spread of a KV-bound, heavy-tailed regime.
