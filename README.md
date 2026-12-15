<h1 align="center">kvscope</h1>

<p align="center">
  <b>Find out why your vLLM / SGLang server is slow, then make it faster.</b><br>
  Watch the KV cache live, measure how much load the server sustains under your latency SLOs,
  and let <code>autotune</code> find better flags by itself. Zero dependencies.
</p>

<p align="center">
  <a href="https://pypi.org/project/kvscope/"><img src="https://img.shields.io/pypi/v/kvscope?color=2f81f7" alt="PyPI"></a>
  <a href="https://pypi.org/project/kvscope/"><img src="https://img.shields.io/pypi/pyversions/kvscope" alt="Python versions"></a>
  <a href="https://github.com/tyfuser/kvscope/actions/workflows/ci.yml"><img src="https://github.com/tyfuser/kvscope/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/tyfuser/kvscope/main/docs/kvscope.svg" alt="kvscope recorded against vLLM 0.32 with two data-parallel engines and CPU KV offload" width="860">
  <br><sub>A real capture, not a mock-up: vLLM 0.32, Qwen2.5-0.5B, 2 data-parallel engines on A800, KV cache limited to 400 blocks per engine, CPU offload connector, 32 clients.</sub>
</p>

`nvidia-smi` shows 90%+ memory whether your server is fine or thrashing, because vLLM and
SGLang reserve the KV cache up front. What you actually want to know — *are requests being
preempted? queueing? is prefix caching hitting? which engine is full?* — is already in the
server's Prometheus `/metrics`. kvscope reads it, tells you what is wrong in plain words, and
names the flag to change. **No dependencies, nothing to install on the server.**

## Install

```bash
pipx install kvscope        # or: uv tool install kvscope   /   pip install kvscope
```

Or try it without installing: `uvx kvscope --demo`, or `uvx kvscope twin report --demo` for the twin's page. Python 3.9+, standard library only.

## Quick start

```bash
kvscope                                   # live dashboard (finds vLLM / SGLang on :8000 or :30000)
kvscope tune                              # how much load it sustains under your SLOs, and why not more
kvscope twin calibrate                    # 2-minute calibration, then `twin predict` answers what-ifs offline
kvscope twin report cal.json              # one HTML page: capacity, bottleneck, what each knob is worth
kvscope autotune -- vllm serve <model>    # restarts it with better flags until goodput stops improving
kvscope headroom --twin cal.json          # production: how much more of today's traffic fits, no load test
kvscope ab --a "vllm serve M" --b "vllm serve M --kv-cache-dtype fp8"   # is B really better?
kvscope --demo                            # scripted replay, no GPU needed
```

Dashboard keys: `q` quit · `p` pause · `r` reset history · `?` help. For scripts: `kvscope URL --once --json`.

## One page, no load test: `twin report`

Calibrate a running server once (about two minutes, through its API and `/metrics`), then
ask the twin everything a week of load testing would answer, in about 30 seconds:

```bash
kvscope twin calibrate http://localhost:8000 --out cal.json
kvscope twin report cal.json --input-len 1024 --output-len 256 --dist lognormal --slo-ttft 1 --slo-tpot 0.04
```

No GPU at hand? `kvscope twin report --demo` (also `predict` and `plan`) uses three A800
calibrations of Qwen2.5-7B that ship with kvscope.

<p align="center">
  <a href="docs/examples/twin-report-7b.html"><img src="docs/img/twin-report.png" alt="kvscope twin report for Qwen2.5-7B on an A800" width="860"></a>
  <br><sub>Qwen2.5-7B on one A800, from three calibrations. <a href="docs/examples/twin-report-7b.html">The page itself</a> is one self-contained HTML file with hover details and a dark mode.</sub>
</p>

- **What it can serve and what limits it**, in words: here decode compute, which no flag fixes.
- **What each knob is worth**: more KV memory, batch cap, token budget, looser SLOs, shorter
  requests, each as a predicted change in capacity. Here: KV memory buys nothing, and halving
  prompts buys 71% (measured: 74%).
- **24 configs you never started**, with the best one marked; it is called a win only when
  the twin predicts at least 10% ([why](docs/validation/knobs-results.md)).
- **What bursty traffic may cost**. Load tests use Poisson arrivals; production traffic is
  burstier (inter-arrival CV 2-4). The twin says up to 54% here at CV 3; measured, it was 37%,
  and in three other scenarios bursts cost almost nothing, so read it as an upper bound
  ([results](docs/validation/burst-results.md)).
- **How far to trust it**: the pre-registered held-out test, predicted against measured
  (9% mean error, 8/10 within 15%).

`kvscope twin plan cal.json --peak-rate 120 --gpu-hour-cost 2` turns a peak rate into
replicas, GPUs and a cost per million output tokens. Every number is a prediction; confirm the
config you pick with `kvscope tune`. [What we learned measuring vLLM](docs/findings.md) ·
[where the twin sits among simulators](docs/related-work.md).

## How much more traffic fits, right now: `headroom`

```bash
kvscope headroom http://prod:8000 --twin cal.json --slo-ttft 1 --slo-tpot 0.04
```
```
kvscope headroom · last 60s of live traffic
  traffic    2.97 req/s · 1,050 in / 230 out tokens (lognormal) · arrival CV 1.1
  SLOs met   TTFT <= 1s: 100% · TPOT <= 40ms: 100%  (175 requests)
  capacity   7.44 req/s for this traffic under the SLOs (80% interval 6.51-8.50)
  headroom   +60%: about 2.5x today's traffic before the SLOs break
OK: room to grow.
```

No load test. Over a window of live traffic, kvscope reads these from vLLM's counters and
histograms:
- the request rate, and how bursty arrivals are;
- the prompt and output lengths;
- the share of requests that met each SLO.

The twin, calibrated once on the same model and GPU (`kvscope twin calibrate` on a staging
replica), predicts what that traffic sustains under the SLOs.

**A live page, no Grafana needed.** Open the exporter's address in a browser:

```bash
kvscope exporter http://localhost:8000 --twin cal.json --port 9400   # then open http://localhost:9400/
```

<p align="center">
  <img src="docs/img/live.png" alt="kvscope live page: capacity ring, request rate, KV cache, running and waiting requests, prefix hits, SLOs met" width="760">
  <br><sub>The live page, here on synthetic traffic. The ring laps itself past 100% of capacity; each widget keeps ten minutes of history. Phone and dark mode work; the state is JSON at <code>/api/state</code>.</sub>
</p>

The same exporter serves these numbers to Prometheus at `/metrics`. With the
[Grafana dashboard](docs/grafana/kvscope-dashboard.json) and the
[alert rules](docs/grafana/kvscope-alerts.yml), you get "headroom below 20%" alerts before
the peak instead of SLO pages during it. To autoscale on it, see the
[KEDA example](docs/grafana/keda-scaledobject.yaml), which keeps the fleet at 80% of its SLO
capacity.

Checked on live vLLM in two pre-registered rounds ([results](docs/validation/headroom-results.md)).
- The verdict (OK / TIGHT / OVER) was right in 10 of 10 runs, from 3 req/s to overload,
  Poisson or bursty.
- The rate read was within 7% every time.
- Burstiness read 2.5-2.6 for a true CV of 3.
- Round 1 failed: it misread the TPOT share when the SLO sat inside one of vLLM's coarse
  histogram buckets. kvscope now fits a shape inside the bucket, and round 2 passed (4/5).

## Is B really better? `ab`

```bash
kvscope ab --a "vllm serve M" --b "vllm serve M --kv-cache-dtype fp8" --repeats 2
```

This is for a vLLM upgrade, a quantized model, a flag, or a GPU:
1. It starts each command and measures it with `tune`, under the same workload, SLOs and seeds.
2. On one GPU the order is A B B A, so drift favours neither side; `--parallel` runs A and B at
   once on separate GPUs.
3. It calls B better or worse only when the gap beats the run-to-run spread seen in the
   repeats, and only if no run of one side overlaps the other's. One `tune` of a 7B on an
   A800 moves 3-10% between seeds, and a single before/after cannot tell that apart from a
   real change.

## Make it faster: `autotune`

Give it the command you already use to start the server. It starts it, measures it, changes
the one flag behind the bottleneck, restarts, and keeps the change only if the max sustainable
rate went up:

```console
$ kvscope autotune -- docker run --rm --gpus '"device=1"' --network host … vllm/vllm-openai:v0.32.0 \
      --model Qwen2.5-0.5B-Instruct --max-num-seqs 8
kvscope autotune · vllm · Qwen2.5-0.5B-Instruct
SLO TTFT<=2s, TPOT<=100ms for 90% of requests · 5 trials

  trial  change                    sustainable   bottleneck              decision
      1  (your command)              23.36 req/s   engine batch-size cap   baseline
      2  --max-num-seqs 16           40.99 req/s   engine batch-size cap   kept (+75%)
      3  --max-num-seqs 32           63.34 req/s   engine batch-size cap   kept (+55%)
      4  --max-num-seqs 64          101.36 req/s   engine batch-size cap   kept (+60%)
      5  --max-num-seqs 128         137.59 req/s   prefill compute (TTFT)  kept (+36%)

Best: 137.59 req/s, 5.9x the max sustainable rate of your command
  docker run --rm … vllm/vllm-openai:v0.32.0 --model … --max-num-seqs 128 --port 8000
```

<sub>A real run on one A800. The starting command was deliberately restrictive, to show the loop. The [validation page](docs/validation.md) has every experiment behind `tune` and `autotune`: known bottlenecks, interventions, and a cross-check against `vllm bench serve`.</sub>

It is not a grid search. Each trial runs `kvscope tune`, which names the bottleneck, and only
the flags that move that bottleneck are tried: the batch cap (`--max-num-seqs` /
`--max-running-requests`), KV memory (`--gpu-memory-utilization` / `--mem-fraction-static`),
the prefill budget (`--max-num-batched-tokens` / `--chunked-prefill-size`), and, with
`--allow-fp8-kv`, an fp8 KV cache. It stops when no flag can move what is left, which is
usually compute. A gain under 25% from one run could be noise (runs of the same 7B
server ranged from 6.6 to 8.4 req/s), so `autotune` re-measures both configurations and keeps the change
only if every run of it beats every run of the old one. Servers are started and stopped by
kvscope; it refuses a port that is already in use, so it never measures the wrong server.

## How much load can it take: `tune`

`kvscope tune [URL]` load-tests a running server and answers *what request rate can it sustain
while 90% of requests meet TTFT ≤ 2 s and TPOT ≤ 100 ms* (set your own with `--slo-ttft`,
`--slo-tpot`, `--target`), and *what stops it from doing more*:

```console
$ kvscope tune http://localhost:8000 --input-len 256 --output-len 512
Goodput sweep (open loop, Poisson arrivals, 20s per rate)
   req/s  attained  [95% CI]   goodput  TTFT p90  TPOT p90   run wait   KV  preempt
    1.53     100%  [100%-100%]     1.53    0.45s     2.6ms     4    3   99%      22
    2.60     100%  [100%-100%]     2.60    0.54s     3.4ms     5    4  100%      50
    2.94     100%  [100%-100%]     2.94    1.69s     3.4ms     5    8  100%      80  ◀ max sustainable
    3.06      55%  [43%- 68%]     1.69    2.96s     3.4ms     5   11  100%      82  queue growing

Bottleneck: KV cache memory
  • At 3.06 req/s attainment drops to 55% (TTFT misses): the scheduler preempted 82 requests
    with KV at 100%. KV memory is the limit and preempted work is recomputed.

What to change
  → Give the KV cache more memory: raise --gpu-memory-utilization, lower --max-model-len, …
```

<sub>vLLM 0.32 on A800 with the KV cache cut to 128 blocks. Giving it 2,048 blocks, as suggested, raised the max sustainable rate from 2.94 to 32.4 req/s.</sub>

It is built to give numbers you can trust:

- **Open-loop Poisson arrivals**, with latency measured from the scheduled arrival, so a slow
  server cannot slow the client down and hide its own queueing (no coordinated omission).
- **Goodput under SLOs** (as in DistServe), with a confidence interval that accounts for
  requests sharing batches (batch means).
- **Adaptive windows**: each rate runs until its 99% interval clears the target, so easy
  rates take seconds and the rates near capacity get the time they need. The rate about to be
  reported is then re-run with a long window. Six runs of the same 7B server now agree within
  ±3% (fixed 20 s windows: ±10%).
- **A steady-state check**: just above capacity a queue grows for a while before latency
  breaks, so a short test looks fine. Rates whose queue keeps growing do not count.
- **Attribution from the scheduler's own metrics**: preemptions, queueing, KV occupancy and
  which SLO failed separate KV memory, the batch cap, prefill and decode compute.
- **A Little's-law self-check** that flags other traffic on the server or a broken measurement.

The method is written up in [docs/tune-methodology.md](docs/tune-methodology.md). Every run can
save a JSON report (`--out`) with all settings, percentiles and scheduler samples.

## Agents: does it recover after a burst? `agent`

Agent traffic is sessions that resend their growing context every turn. Prefix caching makes
that cheap until a burst evicts sessions; then every next turn recomputes its whole context,
which keeps the cache full, and the server can stay degraded after load falls back. Recent
papers call it a metastable trap. A Poisson load test never shows it; this does:

```bash
kvscope agent http://localhost:8000 --session-rate 0.5 --surge 3 --slo-ttft 2 --slo-tpot 0.05
```

It runs steady sessions, a surge, then the steady rate again, and answers RECOVERED (and
when) or TRAPPED (exit code 4), with prefix hit rate, KV usage and queue before and after.
The live dashboard flags the same signature as it happens. On a fake engine with a small
prefix cache, 8 seconds of 3x sessions took SLO attainment from 100% to 1% for good, while
the same run without the surge, or with 5x the cache, stayed healthy
([details](docs/validation/agent-trap.md)).

## How good is the twin? Against Vidur, pre-registered

Both simulators' predictions were committed before measuring. The setup:
- Llama-3-8B on vLLM 0.32, A800;
- eight scenarios (prompt-heavy, decode-heavy, bursty, tight SLOs);
- truth from two `tune` runs each.

| | kvscope twin | [Vidur](https://github.com/microsoft/vidur) |
|---|---|---|
| mean absolute error | **10.0%** | 13.0% |
| closer to the measurement | **6 / 8** | 2 / 8 |
| within 15% | 6 / 8 | **7 / 8** |
| setup | 8 GPU-minutes of calibration | none (shipped A100 profiles) |
| time per prediction | **~5 s** | ~5 min |

Vidur wins the two decode-heavy scenarios, and kvscope wins the prompt-heavy ones, where
Vidur misses by up to 37%. Since then the twin dropped its per-arrival cost: a pre-registered confirmation took MAE
from 12.6% to 6.9% on 8 new scenarios ([confirm](docs/validation/confirm)).

**Rematch, kvscope 0.7.0, eight new scenarios, also pre-registered**
([rematch](docs/validation/rematch/README.md)):
- kvscope 10.3% vs Vidur 16.4% mean error; kvscope closer on 6 of 8.
- kvscope's 80% intervals covered only 3 of 8.
  - The calibration session behind them ran about 10% low on every scenario.
  - Calibrations taken later the same day scored 4.5% on the same eight
    ([ctxtable](docs/validation/ctxtable/README.md)).
  - So the intervals do not yet account for session-to-session drift. Details and caveats:
[docs/validation/vidur-results.md](docs/validation/vidur-results.md). Every twin change is
scored on all 38 measured scenarios with
[twin_bench.py](docs/validation/twin_bench.py) before it lands.

## Check the twin on your server: `validate`

Every twin number comes with an 80% interval. By default it is computed from 18 predictions
we committed before measuring them on an A800 (split conformal: leave-one-out, 15 of 18 fall
inside). On other hardware, check the twin yourself, the same way:

```bash
kvscope validate plan cal.json --scenarios scenarios.jsonl --out plan.json   # predictions, with a checksum
kvscope validate run plan.json http://localhost:8000 --out-dir runs         # measures each scenario with tune
kvscope validate score plan.json runs --out checks.json                     # scorecard
kvscope twin report cal.json --validation checks.json ...                   # intervals from your checks
```

With five or more checks, `--validation` also corrects the twin by its median error on your
server, so it learns from every scenario you measure. A plan edited after it was made is
refused.

## More from `tune`, and kvscope in Grafana

- **Real traces**: `kvscope tune --trace mooncake.jsonl` replays a trace's lengths and burst
  pattern, scaled to each tested rate. Mooncake traces carry prefix block hashes; kvscope
  gives equal hashes equal text, so the trace's prefix sharing reaches the cache. BurstGPT CSV
  and plain `time,input_len,output_len` files work too.
- **Energy**: `kvscope tune --gpu-power` (on the GPU host) samples nvidia-smi and reports
  watts, output tokens per joule and joules per SLO-meeting request at each rate.
- **Speculative decoding**: the dashboard shows draft acceptance and tokens per verify step,
  and warns when acceptance is low at a large batch, where speculation can cost more than it
  saves.
- **Prometheus**: `kvscope exporter http://localhost:8000 --port 9400` serves what kvscope
  derives (prefix hit rate per interval, status, preemptions/s, the trap flag) for Grafana
  and alerts, e.g. `kvscope_trap == 1`.

## Catch slowdowns in CI: `compare`

Did the vLLM upgrade, the new image or the changed flag cost capacity? Save a `tune` report
once, then gate later runs on it:

```bash
kvscope tune http://localhost:8000 --slo-ttft 1 --slo-tpot 0.05 --out baseline.json
# later, after the change:
kvscope tune http://localhost:8000 --slo-ttft 1 --slo-tpot 0.05 --baseline baseline.json
kvscope compare baseline.json after.json      # or compare two saved reports
```

Exit code 3 when max sustainable rate fell by more than `--tolerance` (10% by default: one
`tune` run varies by several percent), 2 when the two runs used different workloads or SLOs
(nothing to compare), 0 otherwise. In a GitHub Actions job on a GPU runner:

```yaml
- run: pipx run kvscope tune "$URL" --slo-ttft 1 --slo-tpot 0.05 --baseline perf/baseline.json --out after.json
```

## Predict without load: `twin` (experimental)

`tune` answers for the workload you run. `kvscope twin` answers for the ones you have not run yet.
It calibrates a running server once, in about two minutes, through its API and `/metrics`:
decode step against batch size, prefill cost, the extra cost an arrival adds to a busy engine,
and the API server's CPU per request. It then simulates continuous batching (chunked prefill,
the batch cap, KV blocks and preemption, and the API server as its own queue) to predict the
highest request rate that meets your SLOs, for any workload and for configs you have not started:

```console
$ kvscope twin calibrate http://localhost:8000 --out cal.json
$ kvscope twin predict cal.json --input-len 1024 --output-len 256 --dist lognormal \
    --slo-ttft 1 --slo-tpot 0.04 --max-num-seqs 32,1024
workload: 1024 in / 256 out tokens (lognormal); SLO TTFT <= 1s, TPOT <= 40ms for 90% of requests
  max-num-seqs    32  max-num-batched-tokens   8192:     5.32 req/s
  max-num-seqs  1024  max-num-batched-tokens   8192:     7.42 req/s  <- best
```

<sub>Qwen2.5-7B on one A800. `kvscope tune` measured 5.55 and 7.17 req/s for these two configs.</sub>

How far to trust it: on the latest pre-registered held-out set (10 scenarios, predictions
committed before anything was measured) it was within 9% on average, 8 of 10 within 15%.
Qwen2.5-7B and 1.5B were within 6% on every scenario. Qwen2.5-0.5B was 8-25% under the real
capacity: conservative, not optimistic. Three earlier held-out sets missed the bar (15-17% mean
error). Each miss was diagnosed and fixed, and the fixes are documented:
- On small models the engine is CPU-bound: scheduling a step costs about 50 us per running
  sequence, and this overlaps the GPU's work instead of adding to it.
- A calibration term picked up API-server hiccups, so repeated calibrations disagreed by up to
  30%.

It is experimental. Confirm the config you choose with `kvscope tune`. Several calibration
files give a range instead of one number. The method, all four held-out tests and the
failures are in [docs/validation/](docs/validation/).

## Live dashboard: what it tells you

| | |
| :--- | :--- |
| **Status** | `IDLE`, `HEALTHY`, `QUEUEING` or `PREEMPTING`. A full KV cache alone is not a problem — the engines are built to run it full — so the status comes from preemptions and the queue. |
| **Diagnosis** | What is wrong and the next step, with the engine's own flags. For example: *"Preempting 9.3 req/s: the KV cache cannot hold every running request… Give it more KV memory (`--gpu-memory-utilization`) or admit fewer requests at once (`--max-num-seqs`)."* |
| **KV cache, prefix hit rate, requests** | Usage with a trend line, prefix-cache hits, running / waiting, and preemptions per second over the last 10 s. |
| **Engines** | One row per vLLM data-parallel engine or SGLang DP rank. The headline shows the fullest one, and kvscope warns when they are unbalanced. |
| **KV lifecycle, tiers & transfer** | When the server exposes them: hit rate of an external KV tier (LMCache, CPU offload), SGLang HiCache host-tier usage, PD-disaggregation transfer speed and latency, and how long KV blocks live before eviction. |

## Find what breaks prefix caching: `prefix-xray`

A timestamp, a request ID or reordered tool schemas near the top of a prompt turns off prefix
caching for everything after it. Give `prefix-xray` two prompts (text or OpenAI chat JSON)
and, with `--url`, your server's own tokenizer and chat template:

```console
$ kvscope prefix-xray prompt_a.json prompt_b.json --url http://localhost:8000
  Shared prefix (LCP): 13.1% (33 / 251 tokens, 104 chars)
  Divergence offset  : byte 104 | token #33
  Culprit detected   : timestamp_jitter
  Reusable from cache: 2 full blocks of 16 tokens (32 tokens)
  Recomputed prefill : 218 tokens per request (~54.5 ms TTFT, ~30.52 TFLOPs @ 70B, estimated)
  Tokens: exact, from server (qwen2.5-0.5b) with its chat template.

  Fix: Remove per-second timestamps from the system prompt (or move dynamic date/time
       into the final user turn, or quantize to day/hour buckets).
```

The chat template matters: without `--url`, the same two prompts appear to share 178 tokens,
because Qwen's template puts the system prompt (where the timestamp is) before the tool
definitions. Culprits detected: `timestamp_jitter`, `request_id_or_uuid`,
`reordered_json_tools`, `whitespace_drift`, `dynamic_system_prompt`.

### On live traffic: `kvscope proxy`

Run the same check on every `/v1/chat/completions` request and read a summary from
`GET /kvscope/stats` (culprit counts, average shared prefix, recomputed tokens):

```bash
kvscope proxy --listen 127.0.0.1:8011 --upstream http://127.0.0.1:8000
```

### From your coding agent: MCP

`kvscope mcp` is a stdio MCP server with `check_prefix_stability` and `inspect_kv_metrics`
(which returns the same status and hints as the dashboard):

```json
{ "mcpServers": { "kvscope": { "command": "kvscope", "args": ["mcp"] } } }
```

## Supported metrics

Checked against vLLM and SGLang `main` in December 2026, and run against vLLM 0.32.0 and
SGLang 0.5.6.post2.

| Engine | Core | KV tiers & transfer (shown only when exposed) |
| :--- | :--- | :--- |
| **vLLM** (V1) | `kv_cache_usage_perc`, `num_requests_running` / `waiting`, `num_preemptions_total`, `prefix_cache_hits_total` / `queries_total` (older `gpu_*` names also accepted) | `external_prefix_cache_hits_total` / `queries_total` (KV connectors), `kv_block_lifetime_seconds`, `kv_block_idle_before_evict_seconds`, `kv_block_reuse_gap_seconds` (start vLLM with `--kv-cache-metrics`) |
| **SGLang** | `token_usage`, `cache_hit_rate`, `num_running_reqs`, `num_queue_reqs`, retractions (`num_retracted_requests_total` on main, the `num_retractions` histogram on 0.5.x) | `hicache_host_used_tokens` / `total_tokens`, `kv_transfer_speed_gb_s`, `kv_transfer_latency_ms` |
| **[paged-infer](https://github.com/tyfuser/paged-infer)** | `paged_infer_kv_cache_utilization`, `paged_infer_prefix_cache_hit_ratio`, `paged_infer_requests_running` / `waiting`, `paged_infer_preemptions_total` | — |

## Tested against

Every release is run against real servers on A800 GPUs, not only unit tests:

| | vLLM 0.32.0 | SGLang 0.5.6.post2 |
| :--- | :---: | :---: |
| Dashboard, status, hints | ✅ | ✅ |
| Per-engine view (2 data-parallel engines) | ✅ | unit tests |
| External KV tier (CPU offload connector) | ✅ | — |
| HiCache / PD transfer | — | unit tests |
| `prefix-xray --url` (exact tokens) | ✅ with chat template | ✅ plain prompt (0.5.x `/tokenize` has no chat support) |
| `proxy`, interactive mode | ✅ | not run yet |
| `tune`: attribution on known bottlenecks | ✅ batch cap, KV memory, decode, prefill | ✅ runs; no ground truth yet |
| `tune`: latency vs. `vllm bench serve` | ✅ TPOT within 6%, TTFT +7 ms | — |
| `twin` predictions vs. `tune` (pre-registered held-out) | latest held-out set: 9% mean, 8/10 within 15% (7B, 1.5B ≤ 6%; 0.5B 8-25% under); earlier sets 15-17% | not run yet |
| `autotune` (Docker-launched server) | ✅ 5.9× from a restrictive start; on 7B defaults, correctly finds nothing to gain | not run yet |

Details and raw numbers: [docs/validation.md](docs/validation.md).

## Limits

- kvscope shows what the engine exports. It does not measure KV fragmentation, because no
  engine exports it.
- `tune` and `autotune` send real load and push the server past capacity: run them against a
  server you own. Validated so far on one A800 with 0.5B and 7B models; see
  [docs/validation.md](docs/validation.md) for what is and is not covered.
- `twin` is experimental: validated on one A800 with vLLM 0.32 and Qwen2.5 0.5B/1.5B/7B, single
  GPU, synthetic length distributions. It needs a server it can calibrate while otherwise idle.
- Hints are rules of thumb built on those metrics. They point at the usual cause; your
  workload may have another.
- The [browser playground](https://tyfuser.github.io/kvscope/) is a simulation for
  explaining the concepts; it is not connected to a server.

## Contributing

Bug reports with your engine version and the relevant `/metrics` lines help the most.
See [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).

## License

[MIT](LICENSE)
