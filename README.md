<h1 align="center">kvscope</h1>

<p align="center">
  Capacity planning and debugging for vLLM and SGLang servers.
</p>

<p align="center">
  <a href="https://pypi.org/project/kvscope/"><img src="https://img.shields.io/pypi/v/kvscope?color=2f81f7" alt="PyPI"></a>
  <a href="https://pypi.org/project/kvscope/"><img src="https://img.shields.io/pypi/pyversions/kvscope" alt="Python versions"></a>
  <a href="https://github.com/tyfuser/kvscope/actions/workflows/ci.yml"><img src="https://github.com/tyfuser/kvscope/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

## The problem

You serve a model with vLLM. Sooner or later someone asks how many requests per second
this GPU can take before latency gets bad. The follow-up questions come right after:
- why not more?
- which flag would help?
- what happens if prompts get twice as long?
- what if we switch to a bigger model?
- how many GPUs do we need for next month's peak?

The usual way to answer is a load test:
1. Pick a rate, run `vllm bench serve`, and look at p90 latency.
2. Try another rate.
3. Restart with different flags and do it again.

Each question costs an hour or more of GPU time, and the answers are noisier than they
look. Run the same 7B server twice and you can get 6.6 req/s one time and 8.4 the next.

Monitoring doesn't help much either. `nvidia-smi` shows 90% memory whether the server is
fine or thrashing, because the engine reserves its KV cache at startup.

kvscope is a command-line tool for these questions. It does three things:

1. **Measure.** `tune` finds the highest request rate a server sustains while your latency
   SLOs hold, and names what stops it from going higher: KV memory, the batch cap, prefill or
   decode.
2. **Predict.** `twin` calibrates a server in about two minutes, then simulates vLLM's
   scheduler to predict that same number:
   - for workloads you haven't run;
   - for flags you haven't tried;
   - for bursty traffic.

   A what-if takes seconds instead of a load test.
3. **Watch.** In production, `headroom` reads the server's `/metrics` and tells you how much
   more of today's traffic fits before the SLOs break, with no load test. The same numbers go
   to a live page and to Prometheus.

kvscope talks to the server through its OpenAI API and its Prometheus `/metrics`. Nothing
gets installed on the server, and kvscope itself uses only the Python standard library.

<p align="center">
  <a href="docs/examples/twin-report-7b.html"><img src="docs/img/twin-report.png" alt="kvscope twin report for Qwen2.5-7B on an A800" width="860"></a>
  <br><sub><code>kvscope twin report</code> for Qwen2.5-7B on one A800: what it sustains, what limits it, what each flag is worth. <a href="docs/examples/twin-report-7b.html">The page</a> is a single HTML file.</sub>
</p>

## Does the prediction hold up?

A simulator is only useful if its numbers are right. So every accuracy claim below was
**pre-registered**:
1. The predictions were committed to this repository before the scenarios were measured.
2. The scenarios were then measured on real GPUs.
3. The predictions were scored as they stood, failures included.

- **Against [Vidur](https://github.com/microsoft/vidur)** (Microsoft's LLM inference
  simulator): two rounds of eight scenarios each, on Llama-3-8B.

  | | kvscope | Vidur |
  |---|---|---|
  | Mean error, round 1 | **10.0%** | 13.0% |
  | Mean error, round 2 | **10.3%** | 16.4% |
  | Closer to the measurement | 12 of 16 scenarios | the other 4 |
  | Time per prediction | about 5 seconds | about 5 minutes |

  Vidur needs no calibration, but it relies on GPU profiles it ships; here its A100 profiles
  stood in for the A800, which has the same compute and memory bandwidth.
- **The 24 checks behind the default confidence interval:** mean error 7.6%, and 21 of 24
  within 15%.
- **What hasn't worked:**
  - In round 2, kvscope's 80% intervals covered only 3 of the 8 scenarios. The calibration
    session behind those predictions ran about 10% low on everything. Calibrations of the
    same server taken later that day scored 4.5%. How much calibration sessions drift is
    being measured now ([drift](docs/validation/drift/README.md)).
  - Three earlier held-out sets missed, at 15-17% mean error, before the causes were found
    and fixed.

All of it is in [docs/validation/](docs/validation/), including the scripts that score it.

The tested setup: A800 GPUs, vLLM 0.32, and the models Qwen2.5-0.5B/1.5B/7B and Llama-3-8B.
On other hardware, `kvscope validate` runs the same kind of check on your own server.

## Install

```bash
pipx install kvscope        # or: uv tool install kvscope   /   pip install kvscope
```

Python 3.9+. To try it without a GPU:

```bash
uvx kvscope twin report --demo     # the twin's report, from calibrations that ship with kvscope
uvx kvscope --demo                 # the live dashboard, on a scripted workload
```

## Which command answers what

| Question | Command |
|---|---|
| What's happening in my server right now? | `kvscope` (live dashboard) |
| How many req/s does it sustain under my SLOs, and what limits it? | `kvscope tune` |
| Same, for workloads and flags I haven't run | `kvscope twin calibrate`, then `twin predict` / `twin report` |
| Is the twin right on my server? | `kvscope twin check` (your `vllm bench serve` runs), `kvscope validate` |
| How many replicas for a peak, at what cost per million tokens? | `kvscope twin plan` |
| How much more of today's production traffic fits? | `kvscope headroom`, `kvscope exporter` |
| How many replicas does the fleet need right now? (Kubernetes) | `kvscope headroom --prometheus`, `kvscope exporter --prometheus` |
| Find better flags for me | `kvscope autotune -- <your serve command>` |
| Where does a step's time go: weights, KV cache or CPU? | `kvscope profile` |
| fp8, TP or a new GPU: which is worth it? | `kvscope twin advise` |
| Is config B really better than A, or is it noise? | `kvscope ab` |
| Did this upgrade cost capacity? (CI) | `kvscope tune --baseline`, `kvscope compare` |
| Why is prefix caching not hitting? | `kvscope prefix-xray`, `kvscope proxy` |
| Does the server recover after a burst of agent sessions? | `kvscope agent` |

`kvscope --help` lists them all.

## `tune`: what a server sustains, and why not more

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

<sub>vLLM 0.32 on an A800, with the KV cache cut to 128 blocks. With 2,048 blocks, as suggested, the max sustainable rate went from 2.94 to 32.4 req/s.</sub>

The default SLO is 90% of requests within TTFT ≤ 2 s and TPOT ≤ 100 ms. Set your own with
`--slo-ttft`, `--slo-tpot` and `--target`.

A naive load test gets several things wrong, and `tune` is built around them:

- **Arrivals are open-loop Poisson, and latency counts from the scheduled arrival.** A slow
  server can't slow the client down and hide its own queue.
- **Each rate runs until the answer is statistically clear.** Easy rates take seconds, and
  rates near capacity get more time. The final answer is re-run with a long window. Six runs
  of the same 7B server agree within ±3%; with fixed 20 s windows they agreed within ±10%.
- **A rate only passes if its queue isn't growing.** Just past capacity, the queue grows for
  a while before latency breaks, so a short test can look fine.
- **The bottleneck comes from the scheduler's own metrics**: preemptions, queue length, KV
  occupancy, and which SLO failed.

The method is in [docs/tune-methodology.md](docs/tune-methodology.md). `--out report.json`
saves everything: settings, percentiles and scheduler samples.

## `twin`: predict without a load test

```bash
kvscope twin calibrate http://localhost:8000 --out cal.json      # about 2 minutes, on an idle server
kvscope twin report cal.json --input-len 1024 --output-len 256 --dist lognormal --slo-ttft 1 --slo-tpot 0.04
```

Calibration measures a few things through the API and `/metrics`:
- how decode step time grows with batch size and context length;
- what prefill costs;
- how much CPU the API server spends per request.

The twin then simulates continuous batching the way vLLM v1 does it: chunked prefill, the
batch cap, KV blocks, preemption, and the API server as its own queue. From that it finds
the highest rate that meets your SLOs.

The report (screenshot above) shows:
- **What it sustains and what limits it.** For this 7B, the limit is decode compute, which no
  flag fixes.
- **What each change is worth:**
  - more KV memory buys nothing here;
  - halving the prompts buys +71% (measured: +74%).
- **24 configs of batch cap × token budget** that you never had to start. A config counts as
  a win only when the predicted gain is above 10%, because the twin's error is around 9%
  ([why](docs/validation/knobs-results.md)).
- **What bursty traffic costs.** Production traffic is burstier than a Poisson load test. The
  twin says up to −54% here, while −37% was measured, so treat it as an upper bound
  ([results](docs/validation/burst-results.md)).

Other ways to use it:
- `twin predict cal.json --max-num-seqs 32,1024` compares configs from the command line.
- `twin plan cal.json --peak-rate 120 --gpu-hour-cost 2` turns a peak rate into replicas,
  GPUs and a cost per million output tokens.
- `--trace` replays a recorded trace (Mooncake JSONL, BurstGPT CSV) instead of synthetic
  lengths and Poisson arrivals. This is new and not yet checked against a measurement.
- With several calibration files, you get a range instead of a single number.

Every number is a prediction with an 80% interval. Confirm the config you pick with
`kvscope tune`.

**Another model or GPU, without calibrating it.** Use `--as-model` to carry a calibration over
to a model you haven't calibrated: pass its `config.json`, plus the calibrated model's with
`--from-config`. `--gpu H100` does the same for another GPU. Each part of the step time is
scaled by how its roofline bound changes:
- weights read per step;
- compute per token;
- KV bytes per cached token;
- memory left for the KV cache.

Between models of similar size this works about as well as a calibration does. Checked
leave-one-model-out on A800:
- Llama-3-8B predicted from Qwen2.5-7B's calibration: 6.3% mean error. Its own calibration
  scores 7.3%.
- Qwen2.5-7B predicted from Llama-3-8B's: 3.9%. Its own scores 4.3%.

It fails from a large model to a small one: 0.5B predicted from 7B's calibration is 36% low,
because the small model's step time is mostly CPU. Other GPUs use datasheet peaks and are
unvalidated.

## `headroom`: how much more traffic fits, right now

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

`headroom` sends no load. From the server's own counters it reads:
- the request rate and how bursty it is;
- the prompt and output lengths;
- the share of requests that met each SLO.

The twin, calibrated once on the same model and GPU (on a staging replica, for example),
then says what that traffic sustains.

Checked on live vLLM in two pre-registered rounds
([results](docs/validation/headroom-results.md)):
- The verdict (OK / TIGHT / OVER) was right in 10 of 10 runs, and the rate it read was within
  7% every time.
- Round 1 failed: it misread the TPOT share when the SLO fell inside one of vLLM's coarse
  histogram buckets. That was fixed, and round 2 passed.

**Shared prefixes.** With `--prefix-len N --prefix-groups K`, every prompt starts with
one of K fixed texts of N tokens, like a system prompt. Mooncake traces carry their own prefix
hashes. The twin models vLLM's prefix cache: hits skip prefill and share KV, and unused
entries are evicted least recently used first. A 1536-token shared prefix on 2048-token
prompts roughly doubles Llama-3-8B's predicted capacity. This is pre-registered, not yet
measured.

**Tensor parallelism.** `--tp 2 --from-config config.json` predicts the same model at TP=2
from a TP=1 calibration. It splits the weights, compute and KV heads, and adds the
all-reduce cost. `kvscope twin link` fits that cost from one model calibrated at TP=1 and
TP=2 on your cluster. A TP server can also be calibrated directly.

**What is worth doing?** `kvscope twin advise` ranks the levers for your workload and SLO,
per GPU: fp8 weights, fp8 KV cache, TP2 vs two replicas, another GPU.

```
kvscope twin advise · Meta-Llama-3-8B-Instruct on A800 · 1024 in / 256 out tokens (fixed)
  now                                            6.08 req/s   (gains are per GPU)
  move to H100                                  14.49 req/s  +138%
  fp8 weights + fp8 KV cache                     8.49 req/s   +40%
  fp8 KV cache (--kv-cache-dtype fp8)            7.31 req/s   +20%
  fp8 weights (--quantization fp8)               7.15 req/s   +18%
  TP2 instead of 2 replicas                     11.47 req/s    -6%
```

These are roofline estimates, not yet checked against measured gains.

**Calibration drift.** With `--online` (and `--watch`), `headroom` keeps correcting the
twin from live traffic. Each window it compares the live mean TPOT with what the twin
simulates for the same traffic, and scales its decode cost by the ratio. This is not yet
validated on a GPU.

**Live page and Prometheus.** `kvscope exporter` serves a page and metrics:

```bash
kvscope exporter http://localhost:8000 --twin cal.json --port 9400   # then open http://localhost:9400/
```

<p align="center">
  <img src="docs/img/live.png" alt="kvscope live page: share of capacity in use, request rate, KV cache, running and waiting requests, prefix hits, SLOs met" width="760">
  <br><sub>The live page, here on synthetic traffic. Ten minutes of history per widget; works on a phone; JSON at <code>/api/state</code>.</sub>
</p>

The same numbers are at `/metrics` for Prometheus, and the repository has ready-made pieces:
- a [Grafana dashboard](docs/grafana/kvscope-dashboard.json);
- [alert rules](docs/grafana/kvscope-alerts.yml), so you get "headroom below 20%" before the
  peak rather than SLO pages during it;
- a [KEDA example](docs/grafana/keda-scaledobject.yaml) that autoscales on it.

**A whole fleet, from Prometheus.** On Kubernetes (llm-d, the vLLM production stack, KServe)
Prometheus already scrapes every replica, so kvscope can read them all from there:

```bash
kvscope headroom --prometheus http://prometheus:9090 --selector 'model_name="Qwen/Qwen2.5-7B-Instruct"' \
    --by pod --twin cal.json --slo-ttft 1 --slo-tpot 0.05
```
```
kvscope headroom · fleet of 3 replicas
  vllm-7b-0                      2.10 req/s  capacity    7.44  headroom  +72%  OK
  vllm-7b-1                      6.60 req/s  capacity    7.44  headroom  +11%  TIGHT
  vllm-7b-2                      2.30 req/s  capacity    7.44  headroom  +69%  OK
  fleet      11.00 req/s of 22.3 sustainable (80% interval 19.5-25.5)
  headroom   +51%
  replicas   2 needed for this traffic with 20% spare (3 if capacity is at the interval's low end); running 3
OK: room to grow.
  - vllm-7b-1 is near capacity while the fleet is not: the load is unevenly spread (router, session affinity, or one slow replica)
```

<sub>Example output on made-up traffic. Checked end to end with a real Prometheus over three vLLM replicas on A800s ([results](docs/validation/fleet/README.md)): rates within 2%, the fleet logic as predicted. Not yet run on a Kubernetes cluster.</sub>

`kvscope exporter --prometheus …` exports the same numbers, including
`kvscope_fleet_replicas_needed`, so one process can drive KEDA for the whole Deployment
([example](docs/grafana/keda-fleet.yaml)). [deploy/kubernetes](deploy/kubernetes/) has the
manifests: a Job that calibrates the twin, and the fleet exporter with its Service and
ServiceMonitor.

## `autotune`: let it find better flags

Give `autotune` the command you already use to start the server. It then repeats a loop:
1. start the server and measure it with `tune`;
2. change the one flag behind the bottleneck;
3. restart, and keep the change only if the sustainable rate went up.

```console
$ kvscope autotune -- docker run --rm --gpus '"device=1"' --network host … vllm/vllm-openai:v0.32.0 \
      --model Qwen2.5-0.5B-Instruct --max-num-seqs 8
  trial  change                    sustainable   bottleneck              decision
      1  (your command)              23.36 req/s   engine batch-size cap   baseline
      2  --max-num-seqs 16           40.99 req/s   engine batch-size cap   kept (+75%)
      3  --max-num-seqs 32           63.34 req/s   engine batch-size cap   kept (+55%)
      4  --max-num-seqs 64          101.36 req/s   engine batch-size cap   kept (+60%)
      5  --max-num-seqs 128         137.59 req/s   prefill compute (TTFT)  kept (+36%)

Best: 137.59 req/s, 5.9x the max sustainable rate of your command
```

<sub>A real run on one A800. The starting command was made restrictive on purpose, to show the loop. On a 7B with default flags it correctly finds nothing to gain.</sub>

It isn't a grid search. It only tries the flags that act on the current bottleneck:
- the batch cap;
- KV memory;
- the prefill token budget;
- with `--allow-fp8-kv`, an fp8 KV cache.

It stops when what's left is compute.

A small gain can be noise, so it re-measures both configs. It keeps a change only if every
run of the new config beats every run of the old one.

## `profile`: where a step's time goes

```bash
vllm serve M --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/traces", "torch_profiler_with_stack": false, "ignore_frontend": true}'
kvscope profile http://localhost:8000 --trace-dir /traces --batch 1,8,32,128
```

Holding steady decode at each batch size, it records about 1.5 s with vLLM's own torch
profiler. It then splits each step into:
- GEMM, which is mostly reading the weights;
- attention, which is reading the KV cache;
- communication;
- sampling;
- GPU idle time, which is the CPU's share: scheduling, input preparation, launch gaps.

It turns these into advice:
- mostly GEMM at a small batch: quantize the weights;
- mostly attention: use an fp8 KV cache or shorter contexts;
- a lot of idle time: the CPU sets the pace, which is why small models scale worse than
  their FLOPs suggest.

`--trace FILE` analyses traces you already have.

## `ab`: is B really better than A?

```bash
kvscope ab --a "vllm serve M" --b "vllm serve M --kv-cache-dtype fp8" --repeats 2
```

Use it for a vLLM upgrade, a quantized model, a flag or a new GPU.
- It runs both under the same workload, SLOs and seeds.
- On one GPU it runs them in the order A B B A, so drift favours neither side.
- It only calls a difference when the gap is bigger than the run-to-run spread.

One `tune` of a 7B moves 3-10% between seeds, so a single before/after can't tell you much.

## `compare`: catch capacity regressions in CI

```bash
kvscope tune http://localhost:8000 --slo-ttft 1 --slo-tpot 0.05 --out baseline.json
# after the change:
kvscope tune http://localhost:8000 --slo-ttft 1 --slo-tpot 0.05 --baseline baseline.json
```

Exit codes:
- 3: the max sustainable rate fell by more than `--tolerance` (10% by default);
- 2: the two runs used different workloads or SLOs;
- 0: otherwise.

In GitHub Actions, on a runner that can reach a test server (usually a self-hosted GPU runner):

```yaml
- uses: actions/download-artifact@v4          # last good run's report, if you keep one
  with: {name: kvscope-baseline}
  continue-on-error: true
- uses: tyfuser/kvscope@v0.8.0
  with:
    url: http://localhost:8000
    baseline: kvscope-tune.json               # leave out on the first run
    slo-ttft: "1"
    slo-tpot: "0.05"
    args: --input-len 1024 --output-len 256 --dist lognormal
```

The job fails on a regression and writes the sweep to the job summary. Its outputs are
`max-sustainable-rate` and `change`.

## `validate`: check the twin on your own hardware

The default intervals come from checks on A800s. If you already have `vllm bench serve` runs
of your server (saved with `--save-result --save-detailed`), check the twin against them
first. It costs no GPU time:

```bash
kvscope twin check cal.json bench-*.json --slo-ttft 1 --slo-tpot 0.05
```

For each run it replays the exact requests (arrival times and lengths) in the twin and puts
the measured and simulated SLO attainment and p90 TTFT/TPOT side by side. With runs on both
sides of the target, it also compares the measured capacity with the twin's.

For a stricter test, run a pre-registered check:

```bash
kvscope validate plan cal.json --scenarios scenarios.jsonl --out plan.json   # predictions, checksummed
kvscope validate run plan.json http://localhost:8000 --out-dir runs         # measure each scenario
kvscope validate score plan.json runs --out checks.json                     # scorecard
kvscope twin report cal.json --validation checks.json ...                   # intervals from your checks
```

With five or more checks, `--validation` also corrects the twin by its median error on your
server. If a plan was edited after it was made, it is refused.

## Live dashboard

<p align="center">
  <img src="https://raw.githubusercontent.com/tyfuser/kvscope/main/docs/kvscope.svg" alt="kvscope recorded against vLLM 0.32 with two data-parallel engines and CPU KV offload" width="860">
  <br><sub>A real capture: vLLM 0.32, Qwen2.5-0.5B, two data-parallel engines on A800, KV cache limited to 400 blocks per engine, CPU offload, 32 clients.</sub>
</p>

`kvscope` with no arguments finds a vLLM or SGLang server on :8000 or :30000. It shows:
- **a status:** idle, healthy, queueing or preempting. A full KV cache alone is normal, so
  the status comes from preemptions and the queue.
- **a diagnosis in plain words**, naming the engine flag to change;
- **KV usage, prefix hit rate, running and waiting requests, and preemptions per second;**
- **one row per data-parallel engine**, with a warning when they're unbalanced;
- **KV offload tiers and PD transfer**, when the server exports them.

Keys: `q` quit, `p` pause, `r` reset, `?` help. For scripts: `kvscope URL --once --json`.

## Prefix caching: `prefix-xray` and `proxy`

A timestamp, a request ID or reordered tool schemas near the top of a prompt turns prefix
caching off for everything after it. `prefix-xray` compares two prompts with your server's
own tokenizer and chat template, and tells you where they diverge and why:

```console
$ kvscope prefix-xray prompt_a.json prompt_b.json --url http://localhost:8000
  Shared prefix (LCP): 13.1% (33 / 251 tokens, 104 chars)
  Culprit detected   : timestamp_jitter
  Recomputed prefill : 218 tokens per request (~54.5 ms TTFT)

  Fix: Remove per-second timestamps from the system prompt (or move dynamic date/time
       into the final user turn, or quantize to day/hour buckets).
```

The other ways to run the same check:
- `kvscope proxy` runs it on live `/v1/chat/completions` traffic.
- `kvscope mcp` exposes it, and the dashboard's diagnosis, to coding agents over MCP.

## Agents: does the server recover after a burst?

Agent sessions resend their growing context every turn, and prefix caching keeps that cheap.
A burst can break this:
1. The burst evicts the cached sessions.
2. Each session's next turn recomputes its whole context.
3. The recomputation keeps the cache full, so the server can stay degraded after the load
   drops.

A Poisson load test never shows this. `kvscope agent` runs steady sessions, then a surge,
then the steady rate again, and reports RECOVERED or TRAPPED
([details](docs/validation/agent-trap.md)).

## Supported engines and metrics

Checked against vLLM and SGLang `main` in December 2026, and run against vLLM 0.32.0 and
SGLang 0.5.6.post2.

| Engine | Core | KV tiers & transfer (when exposed) |
| :--- | :--- | :--- |
| **vLLM** (V1) | `kv_cache_usage_perc`, `num_requests_running` / `waiting`, `num_preemptions_total`, `prefix_cache_hits_total` / `queries_total` | `external_prefix_cache_hits_total` / `queries_total`, `kv_block_lifetime_seconds`, `kv_block_idle_before_evict_seconds`, `kv_block_reuse_gap_seconds` (with `--kv-cache-metrics`) |
| **SGLang** | `token_usage`, `cache_hit_rate`, `num_running_reqs`, `num_queue_reqs`, retractions | `hicache_host_used_tokens` / `total_tokens`, `kv_transfer_speed_gb_s`, `kv_transfer_latency_ms` |
| **[paged-infer](https://github.com/tyfuser/paged-infer)** | `paged_infer_kv_cache_utilization`, `paged_infer_prefix_cache_hit_ratio`, `paged_infer_requests_running` / `waiting`, `paged_infer_preemptions_total` | — |

The dashboard, `tune` and `prefix-xray` run against both engines. `autotune`, the twin and
`headroom` have only been validated on vLLM. Raw numbers for every release:
[docs/validation.md](docs/validation.md).

## Limits

- **The twin has only been tested in one setup:** A800 GPUs, vLLM 0.32, a single GPU per
  server, synthetic length distributions, and the models Qwen2.5-0.5B/1.5B/7B and
  Llama-3-8B. On anything else, check it with `validate` before trusting it.
- **Calibration needs an otherwise idle server.** Calibration sessions can disagree with each
  other, which is being measured now.
- **`tune` and `autotune` push the server past capacity.** Run them only against a server you
  own.
- **kvscope can only show what the engine exports.** For example, no engine exports KV
  fragmentation.
- **The hints are rules of thumb.** They point at the usual cause, and your workload may
  have another.

More: [what we learned measuring vLLM](docs/findings.md) · [where the twin sits among
simulators](docs/related-work.md) · [changelog](CHANGELOG.md) ·
[contributing](CONTRIBUTING.md). Bug reports with the engine version and the relevant
`/metrics` lines help the most.

## License

[MIT](LICENSE)
