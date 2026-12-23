# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- **Simpler context cost by default.** In a pre-registered round on two GPUs (engconfirm5, 32
  truths) the twin without `ctx_ref` and the per-batch `ctx_cost_table` did as well: 7.2% vs
  7.7% mean error (RTX PRO 5000 7.7 vs 6.9%, RTX 5880 6.8 vs 8.6%). The fit now leaves both out;
  `KVSCOPE_CTX_DETAIL=1` turns them back on. This undoes the `ctx_ref` default from the fix below.
- **`tune --baseline` and `compare` tolerate a 15% drop by default (was 10%).** In a pre-registered
  check (docs/validation/abcheck), 3 of 28 pairs of tunes of an unchanged server differed by more
  than 10%, against a bar of 10%.

### Added

- **Experimental: per-sequence cost of mixed steps** (`KVSCOPE_MIX_SEQ=1`, off by default). A step
  that also prefills gets slower with each decoding sequence much faster than a pure decode step:
  about 0.4 ms per sequence on an RTX 5880 Ada, 0.2 ms on an RTX PRO 5000, about 0 on an A800.
  Calibration already measures this (mixed steps at batch 16 and 64), but the twin left it out.
  It explains much of the over-prediction on the 5880 (docs/validation/overpred).
  - Backtest on 156 truths: 8.5 → 7.9%, bias +2.7 → +0.6%. RTX 5880 10.7 → 9.4%, RTX 5090
    9.6 → 6.7%, but RTX PRO 5000 8.0 → 8.8%: Llama-3-8B there gets worse in all three rounds.
  - Stays off: in the pre-registered round (engconfirm5) it lost on the RTX PRO 5000 (8.5 vs
    6.9%) and overall (8.1 vs 7.7%), though it helped on the RTX 5880 (7.6 vs 8.6%).

### Fixed

- **Decode context was charged twice.** The measured decode step already reads each sequence's
  own context, 100-230 tokens in calibration. The simulator charged the context cost on all of
  the context again. Llama-3-8B, with the most KV bytes per token, paid the most: on an RTX PRO
  5000 it was under-predicted in all 8 scenarios of a pre-registered round (bias −10.9%).
  - The twin now charges only the context beyond what the decode table holds (`ctx_ref`).
  - `transfer` scales that part by KV bytes, not by the weight roofline.
  - Backtest on 124 truths: 9.2 → 8.8%. Llama-3-8B improves wherever it was biased low (PRO 5000
    10.9 → 6.9%; A800 rounds 8.5 → 1.9%, 10.3 → 7.1%, 7.3 → 3.7%). Some Qwen2.5 rounds get a few
    points worse. With the current calibrations: PRO 5000 8.5 → 7.4%, RTX 5880 9.9 → 9.8%
    (docs/validation/ctxref).
  - Pre-registered test on 32 fresh scenarios (docs/validation/engconfirm4):
    - RTX PRO 5000: passed, 5.0% (5.7% without the fix), 16 of 16 inside the 80% interval.
    - RTX 5880 Ada: 9.3%, but 7.2% without the fix, and 11 of 16 inside. It over-predicts
      with or without the fix, and the fix adds to that.
    - Llama-3-8B pooled over both GPUs: 5.76% with the fix vs 5.80% without, a tie in practice.

- **Soft capacities are flagged.** Where SLO attainment falls slowly past the capacity (long
  prompts with short outputs on a GPU with slow prefill), one measurement of the capacity is
  noisy: two runs of one scenario on an RTX 5880 gave 1.48 and 1.95 req/s, while per-step
  costs and the twin's attainment curve matched direct measurement (docs/validation/longprompt).
  - The twin now estimates how far the capacity moves per 0.05 of attainment.
    `twin predict`/`report` say so when it is 5% or more.
  - `validate plan` marks those scenarios soft, and `validate run` measures them at least 4
    times (`--soft-runs`).
  - Post-hoc on 63 truths: the 16 soft ones missed by 13.4%, the rest by 9.0%.

- **Mixed steps at large batches.** A step that prefills anything runs its decodes' attention at
  a cost that grows with the context read. At a large batch that cost is several times a pure
  decode step: Qwen2.5-1.5B on an RTX PRO 5000 at batch 512 took 25 ms pure and 87 ms with short
  prompts arriving. Under heavy traffic most steps are mixed, so the server collapses past a rate
  the twin used to over-predict by 20-24%.

  Calibration step 6 now measures this on a busy engine, and the twin charges it per token of
  decode context (`mix_ctx_table`). Post-hoc backtest:
  - on all 63 earlier truths from the two new GPUs, 10.6 → 8.5% (RTX PRO 5000) and 11.3 → 9.9%
    (RTX 5880 Ada);
  - on Qwen2.5-1.5B, 16.2 → 4.7% and 14.0 → 8.3%.

  Pre-registered confirmation (docs/validation/engconfirm3, 16 new scenarios per GPU): RTX PRO
  5000 7.9% (without the cost 9.1%, 13/16 inside) passes and joins the README's accuracy table;
  RTX 5880 Ada 10.2% (11.0%) misses the 10% bar by 0.2. Qwen2.5-1.5B 13.6 → 5.8% and 15.0 →
  11.5%. Details in docs/validation/engconfirm3; diagnosis in
  docs/validation/frontend. Older calibrations predict as before. Calibration takes up to about
  two minutes longer, still within 4-8 minutes.

- **A wrong truth, found.** The RTX 5880's Qwen2.5-7B D2 truth in engconfirm2 (1.40 req/s, +42%)
  was re-measured three times at 1.92 ± 0.05 req/s. Against those repeats plan A was +3.6%.
  engconfirm2's score stands as pre-registered. Later rounds re-measure any truth that misses by
  more than 25% (docs/validation/noise).

- **Twin at large batches.** Calibration now measures what the twin used to extrapolate:
  - decode up to batch 1024 or the server's cap;
  - the server's own `max_num_seqs` and `max_num_batched_tokens`. vLLM 0.32 picks 256/2048
    on GPUs under 70 GiB; the twin had assumed 1024/8192 everywhere.

  `--max-num-seqs` and `--max-num-batched-tokens` now default to the calibrated server's
  values. Older calibrations predict exactly as before.

  A third part, engine-timed mixed prefill + decode steps at batch 16-512, failed a
  pre-registered confirmation on 16 new scenarios per card. It made predictions ~12% low:
  12.1% vs 10.8% without the fix on the RTX PRO 5000, 9.7% vs 9.3% on the RTX 5880 Ada.
  By the pre-registered rule it was taken out. On the same truths, what remains scores 9.8%
  and 8.5%. That figure is post-hoc. Its own pre-registered confirmation
  (docs/validation/engconfirm2, 16 new scenarios per card) passed non-inferiority against the
  pre-fix twin, but missed the 10% bar:
  - RTX PRO 5000: 10.2% vs 11.8%, 12/16 inside the 80% interval;
  - RTX 5880 Ada: 12.2% vs 11.4%, 9/15.

  Neither GPU is in the accuracy table. Diagnosis in docs/validation/engdefaults.

- **`--gpu` datasheet figures for the RTX 5090 and 4090** were the non-tensor FP32 rate, half
  the dense BF16 tensor rate (209.5 and 165.2 TFLOPS, RTX Blackwell whitepaper). Added RTX PRO
  5000 Blackwell and RTX 5880 Ada. `--gpu` stays experimental: with the right figure the
  A800 -> 5090 transfer is still 27% too low (docs/validation/gpus2).
- **Validation: two GPUs kvscope had never seen** (RTX PRO 5000 Blackwell, RTX 5880 Ada;
  pre-registered, docs/validation/gpus2). `--gpu` from the RTX 5090: 14.4% MAE on the PRO 5000,
  67.1% on the 5880 (datasheet compute figures overstate what vLLM gets; bandwidth figures
  hold), so it stays experimental. The twin on each card's own calibrations: 13.5% and 10.5%
  MAE, against a 10% bar; intervals covered 7/16 and 11/16. Neither card is listed as a tested
  setup.
- Validation: `repetition_penalty` and Qwen's other generation_config defaults do not explain
  the Qwen over-prediction (docs/validation/genconfig; capacity unchanged, -0.6%).
- `twin calibrate` numbered its steps 1/4, 2/4, 3/4, 5/5, 4/4 and printed nothing for the last
  two. It now says up front what it will do and for how long, numbers 1/7 to 7/7, and prints
  the API server's CPU cost per request. Found by following the README on a fresh machine.
- Calibration takes 2-4 minutes (196 s for a 7B), not "about 2 minutes" as the docs said.

- `twin predict` simulated with settings that no validation round used (3 seeds, 2000
  requests), so it disagreed with `plan`, `report` and `advise` on the same inputs (8.48 vs
  8.55 req/s on the demo). Every command now predicts with the validated settings.
- Requests to the server under test no longer go through HTTP_PROXY / HTTPS_PROXY. A proxy on
  the client machine either broke the connection (a 502 from the proxy) or silently added its
  latency to every TTFT and TPOT measured. Set KVSCOPE_USE_PROXY=1 to go through one.
- **`twin calibrate` now measures the context cost at batch 128 even when 2048-token prompts
  don't fit**; it shortens them instead of skipping the point. The cost of reading cached
  KV falls with batch (Llama-3-8B: 105 us per 1000 tokens at batch 32, 71-75 at 128), and
  the skipped point left the twin with one value for all batches. With the fix, the twin's
  error on the 8 Llama-3-8B benchmark scenarios went from 7.3% MAE / -5.5% bias to
  **4.2% / +0.1%**, pre-registered with new calibrations (docs/validation/profile).

### Added

- **`twin check` reads `vllm bench serve --save-result` files saved without
  `--save-detailed`**, the usual kind, instead of refusing them. They are compared on median
  and mean TTFT and TPOT; the twin runs the same number of requests at the same rate and
  burstiness, at the run's mean lengths.

- `twin predict` says what limits capacity (KV memory, batch cap, saturated throughput,
  decode speed, prefill queueing), why, and what to run next; `--json` has `limited_by` and
  `why`. A new "throughput" diagnosis: when 15% more traffic makes the running batch more
  than double, looser SLOs buy little (the demo: TPOT SLO 100 -> 500 ms, +3%), so the advice
  is more throughput, not a looser SLO.
- `twin calibrate` waits up to 30 s for other traffic to drain and refuses a busy server
  (`--force` to override): their load would be counted as the server's own. When done it
  prints the next commands and suggests three calibrations.
- Checked end to end on A800 with Qwen2.5-0.5B: a busy server is refused after 30 s; with a
  dead proxy in HTTP_PROXY, calibration still completes.
- Errors that say what to do: a missing or wrong calibration file (a tune report, a plan) and
  an unreachable server (refused, timed out, not resolving, 404, auth, cut by a VPN).
- `twin advise` and `--tp` use the TP link measured on A800 by default instead of
  placeholders; the TP row is marked experimental (it called one of three measured cases the
  wrong way).
- **Prefix caching in the twin.** Prompts that share leading text hit vLLM's prefix cache.
  The twin skips their prefill and shares their KV blocks by reference; unreferenced entries
  stay cached in the free pool and are evicted least recently used first, as in vLLM v1.
  Sharing comes from Mooncake traces' `hash_ids`, or from the new `--prefix-len N
  --prefix-groups K` (every prompt starts with one of K fixed texts of N tokens). The load
  side (`tune`, `ab`, `validate run`) sends such prompts too. Workloads without shared
  prefixes predict exactly as before. A real-GPU check is pre-registered
  (docs/validation/prefix).
- **Tensor parallelism**: `twin predict/report/plan/advise --tp N` carries a TP=1 calibration
  to TP=N. Weights, compute and KV heads are split per GPU (KV heads are replicated when
  N > KV heads), and a link cost is added per step: tau + 2 x layers x (alpha + tokens x
  hidden x 2 B x 2(N-1)/N / bus bandwidth). `twin link TP1.json TPN.json --config
  config.json --tp N [--profile prof.json]` fits tau, alpha and the bus bandwidth from two
  calibrations of one model on your cluster. A server already running with TP can simply be
  calibrated as it is.
- **`twin advise`** ranks what each optimisation is worth for your workload and SLO, per
  GPU: fp8 weights, fp8 KV cache, both, TP2 instead of two replicas, another GPU type.
- **`kvscope profile`**: where a decode step's time goes at several batch sizes, from vLLM's
  own torch profiler (`/start_profile`, `/stop_profile`). It splits GPU time into GEMM,
  attention, communication, sampling and other, and reports GPU idle time inside the step
  (the CPU's share), vLLM's CPU phase annotations and the top kernels. `--trace FILE`
  analyses traces you already have.
- **`twin predict/report/plan --as-model CONFIG --from-config CONFIG [--gpu NAME]`** carries a
  calibration over to another model or GPU (`kvscope.transfer`). Each part of the step time
  is scaled by its roofline ratio: weight bytes, compute params, KV bytes per token,
  attention width, memory left for the KV cache. Leave-one-model-out on the 38 benchmark
  scenarios: Llama-3-8B from Qwen2.5-7B's calibration 6.3% (its own 7.3%), Qwen2.5-7B from
  Llama-3-8B's 3.9% (own 4.3%), 0.5B from 1.5B's 9.2% (own 8.3%). It fails from large to
  small models (0.5B from 7B: 36% low), where host-side costs dominate. Other GPUs use
  datasheet peaks and are unvalidated.
- **`headroom --online` / `exporter --online`** correct the calibration from live traffic. Each
  window compares the live mean TPOT (from vLLM's histogram sums) with the twin's for the same
  traffic at the same rate, and scales decode by the ratio, smoothed and clamped to
  0.67-1.5. The exporter adds `kvscope_decode_correction`. Not yet validated on a GPU.
- **Kubernetes manifests** in `deploy/kubernetes/`: a Job that calibrates the twin against an
  idle replica, and the fleet exporter (Deployment, Service, ServiceMonitor) that reads the
  fleet from Prometheus and feeds KEDA. Both run the PyPI package on `python:3.12-slim`.
- **GitHub Action** (`uses: tyfuser/kvscope@v0.8.0`): runs `kvscope tune` against a test
  server, fails the job when the max sustainable rate falls more than a tolerance below a
  baseline report, and writes the sweep to the job summary.
- **`kvscope twin check CAL bench-*.json`** scores the twin against `vllm bench serve
  --save-result --save-detailed` runs you already have, at no GPU cost. Each run's requests are
  replayed in the twin with their own arrival times and lengths. It reports measured vs
  simulated SLO attainment and p90 TTFT/TPOT, whether the two agree on pass/fail, and, with
  runs on both sides of the target, the measured capacity bracket next to the twin's capacity.
  Parses the vLLM 0.32 result format.
- **Fleet headroom from Prometheus**: `kvscope headroom --prometheus URL --selector … --by pod`
  reads every vLLM replica's counters from a Prometheus server with one range query. It
  reports each replica's headroom, the fleet's headroom, and how many replicas the traffic
  needs with a spare share (`--keep`, 0.2), and flags a replica that is near capacity while
  the fleet is not. `kvscope exporter --prometheus` exports the same numbers, including
  `kvscope_fleet_replicas_needed` for KEDA (docs/grafana/keda-fleet.yaml). Checked end to end
  with Prometheus v3.5 over three vLLM replicas on A800s, all six pre-registered criteria
  passed (docs/validation/fleet); not yet run on a Kubernetes cluster.
- **`twin predict`, `report` and `plan` take `--trace`** (Mooncake JSONL, BurstGPT CSV), as
  `tune` already did: the twin replays the trace's own arrival gaps, scaled to each rate it
  tries, with each request's own prompt and output length. Not yet validated against a
  measured trace replay.
- **Live page at the exporter's `/`**: an Activity-style ring for the share of SLO capacity
  in use, widgets for the request rate, KV cache, running and waiting requests, prefix hits
  and SLOs met, each with ten minutes of history, and the findings in words. It works on
  phones and in dark mode. `/api/state` serves the same as JSON.

- **`twin predict / report / plan --demo`**: three A800 calibrations of Qwen2.5-7B ship
  with kvscope, so the twin can be tried without a GPU.
- **"Did you mean"** for a mistyped command, instead of treating it as a server address.

### Changed

- **Fewer, clearer commands.** Features that are unvalidated or failed their own test run
  only with `--experimental`, and say why and where the evidence is: `twin advise`,
  `twin link`, `twin --gpu / --tp / --from-tp / --link / --trace`, `headroom` and `exporter
  --online`, `agent`, `proxy`, `mcp`. Help leads with the core: calibrate, predict, report,
  check, tune. `compare` is listed under `tune --baseline`.
- **Intervals from all pre-registered checks** (40, was 24; 56 with the RTX 5090 round), failed rounds included. A
  time-ordered backtest puts their real coverage at 75% for a nominal 80%
  (docs/validation/intervals).
- README rewritten around calibrate -> predict -> check, with one accuracy table.
- **Validated on a second machine, RTX 5090** (pre-registered, docs/validation/rtx5090):
  16 scenarios over Llama-3-8B, Qwen2.5-7B and Qwen2.5-1.5B, 8.5% mean error, 13 of 16
  inside the 80% interval. The points join the built-in set (56 now; interval still +-14.3%).
  Carrying A800 calibrations there with `--gpu` failed (58% too low; the datasheet compute
  figure is about half what the 5090 achieves), so `--gpu` stays experimental.

- `tune` and `validate run` now confirm the answer with windows of at least 150 arrivals
  (`--confirm-requests 150`; 0 turns it off). Pre-registered in docs/validation/window: on a
  KV-bound, heavy-tailed workload it removes lucky high passes (1.76 → 1.62 req/s against a
  twin prediction of 1.50) and costs nothing on a compute-bound one (+1.1%, 0.70x the time).
- Validation results added: TP=2 with its own calibrations 4.6% MAE (passes); TP=1 → TP=2
  transfer 13.3% MAE but 2 of 4 inside the interval (fails, stays experimental); prefix
  caching 10.6% MAE against 43.8% without it (passes, interval not yet calibrated);
  calibration drift between sessions 1.3% SD (the 00:03 session was an outlier).

- **The twin simulates about 2x faster, with identical results.**
  - Decoding requests skip the block bookkeeping until they cross a block boundary.
  - The running list is rebuilt only on steps where something finishes.
  - `twin report` went from 45 s to 20 s (362 to 167 CPU-seconds); all 38 benchmark
    predictions are unchanged.
- **Context cost per batch size**:
  - `twin calibrate` measures decode context cost at batches 8, 32 and 128, and the twin
    interpolates between them; old calibrations keep the single cost.
  - Pre-registered on the eight rematch scenarios: 4.5% mean error vs 5.6% without it
    (docs/validation/ctxtable).
- **Built-in checks: 24, the Vidur rematch added.**
  - The rematch's eight points include a calibration session that ran about 10% low, so the
    default 80% interval widens, from about ±10% to about ±16%.
  - The 0.7.0 intervals covered 3 of these 8.
- **`kvscope --help` lists every command**, grouped by job; six were missing.
- **`twin report` redesigned**:
  - iOS-style grouped lists and segmented controls for the SLO choices;
  - a dark-mode heatmap ramp and a light/dark toggle;
  - a phone layout that no longer overflows;
  - headline numbers as widget tiles over a wallpaper band (one tinted, two solid, one frosted glass);
  - line icons, with each panel's explanation behind an info button and each tile's detail on tap.

## [0.7.0] - 2026-12-15

### Changed
- **Twin: no arrival cost.** The twin no longer charges each arriving request a stall
  beyond its measured prefill. This lowers the error on all 38 measured scenarios
  (9.5% -> 7.6%), and it passed a pre-registered confirmation on 8 new ones
  (12.6% -> 6.9%, docs/validation/confirm).
  - Built-in prediction intervals now come from checks of this model.
  - Short, high-rate workloads predict 5-16% higher than before.

### Added
- **Head-to-head with Vidur** (pre-registered, Llama-3-8B, 8 scenarios): twin MAE 10.0% vs
  13.0%, closer in 6/8, about 60x faster per prediction (docs/validation/vidur-results.md).
- `docs/validation/twin_bench.py`: scores the twin, or a variant, on all 38 measured
  scenarios.
- KEDA ScaledObject example that scales on `kvscope_headroom`.
- **`kvscope twin report`**: one self-contained HTML page from calibrations of a server. It
  shows predicted capacity and what limits it, what each knob is worth, a batch cap x token
  budget grid with the best config, the capacity lost to bursty traffic, and the
  pre-registered held-out test (predicted vs measured). 37 what-ifs in about 30 s.
- **`kvscope twin plan`**: replicas, GPUs and cost per million output tokens for a peak rate.
- **`--burstiness CV`** for `tune`, `autotune`, `twin predict/report/plan`: Gamma arrivals with
  that inter-arrival CV at the same mean rate (1 = Poisson, unchanged). The effect of CV 2 and 3
  was pre-registered before measurement. Measured, bursts cost less than the twin predicts
  (two of three bars failed, `docs/validation/burst-results.md`), so the report shows its
  burst loss as an upper bound.
- **`autotune --twin`**: a candidate change the twin models (vLLM `--max-num-seqs`,
  `--max-num-batched-tokens`) and predicts no gain for is skipped, with no restart and no
  measurement. With no calibration files, the baseline server is calibrated first. When the
  measured diagnosis has nothing left to try, the twin may propose a batch cap or token
  budget change it predicts at least +10% for, which is then measured.
- **`kvscope agent`**: a surge-recovery test with agent sessions (shared prefix, growing
  context, think time). Steady load, a surge, steady load again: RECOVERED or TRAPPED (exit
  4) by SLO attainment, prefix hit rate and TTFT, with a 10 s timeline in `--out`.
- **Live trap detection**: the dashboard flags a prefix hit rate that fell below half its
  recent level and stays there while the KV cache is full and requests wait.
- The test fake engine has an optional LRU prefix cache; `docs/validation/trap_demo.py`
  reproduces a trap without a GPU.
- **`kvscope headroom`**: how much more of today's traffic a running server takes under your
  SLOs, read from its live /metrics plus a twin calibration, with no load test.
  - From /metrics: rate, arrival CV, lengths, and the share of requests that met each SLO.
  - Inside coarse histogram buckets, the SLO share follows a fitted shape.
  - Checked on live vLLM: verdicts 5/5; round 1 failed its pre-registration on the TPOT
    reading, which led to the fix.
- **`kvscope exporter --twin`**: exports `kvscope_headroom`, `kvscope_capacity_req_per_s` and
  the live SLO shares. Ships with a Grafana dashboard and Prometheus alert rules (docs/grafana).
- **`kvscope ab`**: A/B two server commands under the same workload. It runs A B B A, or in
  parallel on separate GPUs, and calls a difference only beyond the run-to-run spread.
- **`kvscope validate run --only`**: split a plan's scenarios across servers.
- **`tune --trace`**: replay a request trace (Mooncake JSONL with prefix hashes, BurstGPT
  CSV, or time/input_len/output_len), scaled to each tested rate.
- **`tune --gpu-power`**: GPU power per rate via nvidia-smi; tokens per joule and joules per
  SLO-meeting request.
- **Speculative decoding** in the dashboard: draft acceptance and tokens per step, with a
  warning when acceptance is low at large batches.
- **`kvscope exporter`**: kvscope's diagnosis as Prometheus metrics (`kvscope_trap`,
  `kvscope_status`, windowed prefix hit rate, ...).
- **Interactive report**: a "Try it" panel with SLO sliders (15 simulated SLO points) and a
  planner (peak load, headroom, GPU price -> replicas, the interval's worst case, cost per
  million output tokens), all in the page.
- **Prediction intervals**: `twin predict`, `report` and `plan` give an 80% interval (split
  conformal over 18 pre-registered checks; leave-one-out coverage 15/18). `plan` also says
  how many replicas the low end needs.
- **`kvscope validate plan | run | score`**: pre-registered checks of the twin on your own
  server. The plan carries a checksum of its predictions; `score` prints a scorecard and
  writes checks that `twin ... --validation` uses for intervals and, from five checks on, to
  correct the twin's bias on that server.
- **`kvscope compare`** and **`tune --baseline`**: a performance regression gate for CI. Exit
  3 when max sustainable rate fell by more than `--tolerance` (10%), 2 when the two runs
  tested different workloads or SLOs.
- autotune: when repeated runs of a config disagree on the bottleneck, it tries the changes
  for each diagnosis instead of only the first run's.
- `docs/findings.md` (what measuring vLLM taught us) and `docs/related-work.md`.

### Changed
- The twin simulates 2.2x faster and stops at the first seed that settles a rate, with
  identical output. Several calibrations or what-ifs are predicted in parallel processes.
  On a laptop, `twin predict` with three 0.5B calibrations went from about 4 minutes to 13 s.

## [0.6.1] - 2026-12-10

### Fixed
- **`tune` measured its own limit on fast servers.** One Python process parses every
  streamed token under the GIL. Against a 0.5B model on vLLM with `--api-server-count` 2-4 it
  fell behind its arrival schedule at 94-138 req/s, sending 5-85% of requests late, so the
  reported capacity was the client's. Requests now go out from several processes
  (`--client-procs`; default half the CPUs, at most 8). On an A800, 1 and 8 client processes
  agree on a server the single process can keep up with (154 vs 151 req/s), and with 8 no
  request is late up to 209 req/s.
- **`tune` could hang on a rate it could not keep up with.** The adaptive check rescanned the
  whole level every second and, once slower than that, throttled sending to about 1 req/s.
  When the client was behind, a pass/fail verdict also failed to end the level. Levels now
  check incrementally, end on a verdict, and stop on the wall clock.
- Each rate in the JSON report carries `client_late`, the share of requests sent more than
  100 ms late. Above 5%, the report marks the rate with "client fell behind".

## [0.6.0] - 2026-12-10

### Changed
- **`twin`: CPU-bound steps.** Profiling (py-spy) showed that on small models the engine is
  CPU-bound under sustained load: about 50 us per running sequence, with GPU waits at only
  13-17% of its time. vLLM prepares the next step on the CPU while the GPU runs this one, so
  the twin now takes a step's time as max(GPU time, CPU per sequence x running) instead of
  ignoring the CPU. Findings: [docs/validation/cpu-regime.md](docs/validation/cpu-regime.md).
- The CPU-regime note from `twin predict` no longer says to expect a lower capacity: the
  regime is modelled, and the note only flags where the twin is least accurate.

### Fixed
- **`twin`: repeated calibrations disagreed by up to 30% on 1.5B.** The extra decode-attention
  cost in a step that also prefills (`ctx_mixed`) was fitted partly from a batch-64 point that
  holds API-server hiccups. It came out 0 in some calibrations and 67 ns in others. It is now
  fitted from the batch-16 and batch-32 points: 39-53 ns across three calibrations.

### Validation
- Fourth pre-registered held-out set (10 new scenarios, A800, vLLM 0.32): 9.0% mean error,
  8/10 within 15%. This is the first set to meet the bar set in advance.
  - Qwen2.5-7B and 1.5B were within 6% on every scenario.
  - Qwen2.5-0.5B was 8-25% under.
  - The third set, used for diagnosis, scored 14.8% and 7/10 before the fixes.


## [0.5.0] - 2026-12-09

### Added
- **`kvscope twin` (experimental)**: a black-box digital twin of a vLLM server.
  - `twin calibrate URL` measures the server through its API and `/metrics` in about two
    minutes: decode step against batch size (denser past batch 64), prefill cost from mixed
    steps, decode cost against context, the extra cost an arrival adds to a busy engine, and the
    API server's CPU per request, step and token.
  - `twin predict CAL.json` simulates continuous batching (chunked prefill, batch cap, KV
    blocks and preemption, the API server as its own queue) to predict the highest request rate
    that meets the TTFT/TPOT SLOs for a workload and for configs not yet started
    (`--max-num-seqs 64,128,256`, `--max-num-batched-tokens`, `--kv-tokens`). Several
    calibration files give a range.
  - Validation, pre-registered on 20 held-out scenarios (A800, vLLM 0.32): Qwen2.5-7B 7%
    mean error (6/7 within 15%); 0.5B/1.5B 17%, over-predicting by 22-53% when more than about
    190 sequences run, where these models go at a CPU pace. `predict` warns when a prediction
    lands there. Both pre-registered accuracy bars were missed, and the reports say so:
    [docs/validation/](docs/validation/).

### Changed
- **`tune` adaptive windows (default).** Each rate runs until a 99% batch-means interval for
  SLO attainment lies clearly above or below the target (10–90 s), instead of a fixed window.
  The warm-up stretches to two request lifetimes, the reported rate is re-run with a long
  window, and the full window overrules an early pass. On Qwen2.5-7B, three independent runs
  agree within 3.9% (CV), down from 10.2% with fixed 20 s windows. The fixed method had
  been biased upward by about 9%. `--duration N` still gives fixed windows;
  `--max-duration` caps adaptive ones. The report shows each rate's window and marks
  undecided rates.

### Fixed
- **A failed confirmation could leave capacity under-reported by up to 40%.** When the long
  re-run of the top passing rate failed, `tune` fell back to the next lower passing rate
  without searching the gap between them, which can be a whole grid step. On a decode-heavy
  7B workload two of three runs reported about 4.1 req/s although their first failing rate
  was 5.6–5.8 (the third run reported 5.71). `tune` now bisects that gap again, with long
  windows throughout. Runs whose confirmation passes are unchanged.
- **Re-measuring a rate re-sent the same prompts.** Prompt sampling was seeded only by the
  rate, so a confirmation run, or `autotune` re-measuring a config on the same server
  (0.4.0), replayed the exact prompts of the earlier run; the prefix cache then served them
  and the re-run looked much faster than the server is. Every measurement now draws fresh
  prompts.

## [0.4.0] - 2026-12-08

### Added
- **`kvscope tune`**: load-tests a running vLLM / SGLang server and reports the highest request
  rate that still meets TTFT and TPOT SLOs, plus the bottleneck behind it (KV memory, the
  engine's batch cap, prefill compute or decode compute) and the flag that moves it.
  - Closed-loop capacity probe, then an open-loop Poisson goodput sweep with latency measured
    from the scheduled arrival (no coordinated omission), warm-up exclusion and drain.
  - SLO attainment with bootstrap 95% confidence intervals, a steady-state check that rejects
    rates whose queue keeps growing, and bisection to the max sustainable rate.
  - A Little's-law self-check comparing client-side in-flight requests with the server's
    running + waiting.
  - Synthetic fixed or log-normal lengths without shared prefixes, or `--dataset` JSONL
    (ShareGPT format accepted); `--out` writes a reproducible JSON report.
  - Method write-up: [docs/tune-methodology.md](docs/tune-methodology.md).
- **`kvscope autotune -- <serve command>`**: starts your vLLM / SGLang command, runs `tune`,
  changes the one flag behind the bottleneck (batch cap, KV memory, prefill budget, optionally
  an fp8 KV cache), restarts, and keeps the change only if the max sustainable rate improves.
  Gains under 25% are re-measured on fresh servers and kept only if they repeat, because
  run-to-run spread is several percent.
  Prints the best command. Refuses a port that is already in use; always stops the servers it
  started.
- [docs/validation.md](docs/validation.md): known-bottleneck experiments, interventions, and a
  latency cross-check against `vllm bench serve` on an A800.

## [0.3.0] - 2026-12-07

### Added
- **Diagnosis panel**: up to three plain-language findings with the next step, naming the
  engine's own flags (vLLM `--gpu-memory-utilization` / `--max-num-seqs`, SGLang
  `--mem-fraction-static` / `--max-running-requests`): preemptions, queueing with a full or a
  half-empty KV cache, unbalanced data-parallel engines, low prefix-cache hit rate.
- **Interactive mode** when run in a terminal: alternate screen, `q` quit, `p` pause,
  `r` reset history, `?` help; adapts to the terminal width; keeps running and shows a banner
  when the server goes away.
- `kvscope` with no arguments finds a server on `localhost:8000` (vLLM) or `localhost:30000`
  (SGLang); the URL can be given positionally (`kvscope http://host:8000`).
- Errors explain the likely fix: connection refused, timeouts, `404` (SGLang without
  `--enable-metrics`), and a port that answers without engine metrics.
- `prefix-xray --url`: exact token offsets from the server's own `/tokenize`, with the chat
  template applied (vLLM; newer SGLang), shown on the prompt as the model sees it
  (`/detokenize`). Falls back to plain-prompt tokenization on SGLang 0.5.x.
- `prefix-xray` reports reusable full KV blocks (`--block-size`, default 16).
- Unix epoch timestamps are recognised as `timestamp_jitter`, including when only one prompt
  has one.
- `NO_COLOR` is honoured; `-n` is short for `--interval`.

### Changed
- **Status is now `IDLE`, `HEALTHY`, `QUEUEING` or `PREEMPTING`**, driven by preemptions and
  the queue. A full KV cache is normal for vLLM and SGLang (the pool is reserved up front), so
  it no longer triggers an alarm on its own.
- Preemptions per second are measured over the last 10 seconds instead of one refresh.
- `--demo` replays Prometheus pages through the real parser: two engines, the KV tier panel,
  and a timestamp creeping into the system prompt and being removed again.
- The MCP `inspect_kv_metrics` tool scrapes twice, a second apart, so rates are real.

### Removed
- "OOM ETA" and the `OOM_IMMINENT` / `PREEMPTION_STORM` / `ELEVATED` statuses: the engines do
  not run out of memory when the KV cache fills up; they preempt or queue.
- The JSON field `oom_eta_seconds`; snapshots gain `hints`.
- Demo-only "culprit" lines in the dashboard (use `kvscope prefix-xray`).

## [0.2.0] - 2026-12-07

First release on PyPI, under the new name **kvscope** (the PyPI name `kvtop` belongs
to an unrelated project).

### Added
- Per-replica rows for vLLM data-parallel engines (`engine` label) and SGLang DP ranks (`dp_rank`).
- **KV lifecycle, tiers & transfer** panel, shown only for metrics the server exposes:
  - vLLM: external prefix-cache hit rate from KV connectors (LMCache, CPU offload), block
    lifetime, idle time before eviction and reuse gap (`--kv-cache-metrics`).
  - SGLang: HiCache host-tier usage, PD-disaggregation KV transfer speed and latency.
- SGLang retractions are counted as preemptions (`num_retracted_requests_total` on main,
  the `num_retractions` histogram on v0.5.x).
- Release workflow publishing to PyPI with Trusted Publishing; `py.typed` marker.

### Changed
- Headline KV usage is the **maximum** across replicas instead of the average, so one replica
  close to OOM is no longer hidden by idle ones.
- Hit rates and histogram averages are computed over the last refresh interval.
- `prefix-xray` states that its token offsets come from an approximate tokenizer.
- The proxy stats endpoint moved from `/kvtop/stats` to `/kvscope/stats`.
- CI tests Python 3.9–3.14, lints with ruff and checks the built distributions.

### Removed
- The 64-block "fragmentation" heatmap. It was derived from usage and hit rate, not measured;
  no engine exports KV fragmentation.

## [0.1.0] - 2026-12-03

Initial version (as `kvtop`, not published to PyPI): terminal dashboard for vLLM / SGLang /
paged-infer `/metrics`, `prefix-xray`, MCP server, HTTP proxy and browser playground.

[Unreleased]: https://github.com/tyfuser/kvscope/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/tyfuser/kvscope/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/tyfuser/kvscope/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/tyfuser/kvscope/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/tyfuser/kvscope/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/tyfuser/kvscope/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/tyfuser/kvscope/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/tyfuser/kvscope/releases/tag/v0.2.0
