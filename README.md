<h1 align="center">kvscope</h1>

<p align="center">
  Predict a vLLM server's capacity under your latency SLOs, and what limits it, from a few minutes of calibration.
</p>

<p align="center">
  <a href="https://pypi.org/project/kvscope/"><img src="https://img.shields.io/pypi/v/kvscope?color=2f81f7" alt="PyPI"></a>
  <a href="https://pypi.org/project/kvscope/"><img src="https://img.shields.io/pypi/pyversions/kvscope" alt="Python versions"></a>
  <a href="https://github.com/tyfuser/kvscope/actions/workflows/ci.yml"><img src="https://github.com/tyfuser/kvscope/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

## In one minute

Calibrate a vLLM server once (4-8 minutes, on an idle replica). After that, kvscope
answers "how many requests per second, under my latency SLOs, and what limits it?" for
workloads and flags you haven't run, in a few seconds each, without touching the GPU:

```console
$ kvscope twin calibrate http://localhost:8000 --out cal.json
$ kvscope twin predict cal.json --input-len 1024 --output-len 256 --slo-ttft 2 --slo-tpot 0.1
  max-num-seqs  1024  max-num-batched-tokens   8192:     8.55 req/s  80% interval 7.48-9.77
limited by: total token throughput (the server is saturated)
  15% more traffic and the running batch grows from ~88 to ~457 ... Looser SLOs buy little here
```

On real GPUs, with the predictions committed before anything was measured: halving the
prompts was predicted to add 71% capacity and measured at +74%; more KV memory was predicted
to add nothing and measured at nothing ([knobs](docs/validation/knobs-results.md)).

Check it on your own server, with no GPU time, against `vllm bench serve --save-result`
runs you already have: `kvscope twin check cal.json bench-*.json` (files saved with
`--save-detailed` also give SLO attainment and p90s; without it, medians).

Try it without a GPU:

```bash
uvx kvscope twin predict --demo --input-len 1024 --output-len 256
uvx kvscope twin report --demo --input-len 1024 --output-len 256 --out report.html
```

## Why

Someone asks how many requests per second this GPU takes before latency gets bad, then:
why not more, which flag would help, what if prompts double, how many GPUs for next month's
peak. The usual answer is a load test per question: an hour or more of GPU time each, and
noisier than it looks (the same 7B server measured 6.6 req/s one time and 8.4 the next).

kvscope does three things:

1. **Predict** (`twin`): calibrate once, then simulate vLLM v1's scheduler (chunked
   prefill, the batch cap, KV blocks and preemption, prefix caching, the API server as its own
   CPU queue) to predict SLO capacity, what limits it, and what each knob is worth.
2. **Measure** (`tune`): find the highest rate the server itself sustains under your SLOs,
   with open-loop arrivals, latency counted from the scheduled send time, and long
   confirmation windows, and name the bottleneck from the scheduler's metrics.
3. **Check** (`twin check`, `validate`): score the twin against measurements on your hardware.

It talks to the server through its OpenAI API and Prometheus `/metrics`, installs nothing on
the server, and uses only the Python standard library.

<p align="center">
  <a href="docs/examples/twin-report-7b.html"><img src="docs/img/twin-report.png" alt="kvscope twin report for Qwen2.5-7B on an A800" width="860"></a>
  <br><sub><code>kvscope twin report</code> for Qwen2.5-7B on one A800: what it sustains, what limits it, what each flag is worth. <a href="docs/examples/twin-report-7b.html">The page</a> is a single HTML file.</sub>
</p>

## How accurate is it?

Every number here was **pre-registered**: predictions committed to this repository before the
scenarios were measured, then scored as they stood, failures included. One table, used
everywhere: all 56 checks of the twin as it now is, on a server calibrated directly.

| round (2026-12) | scenarios | mean error | worst |
|---|---|---|---|
| held-out set 4 (Qwen2.5-7B) | 2 | 3.7% | 5.8% |
| bursty traffic, CV 1 (7B) | 2 | 3.8% | 5.9% |
| knob changes (7B) | 4 | 7.1% | 12.3% |
| four models, 0.5B to 8B | 8 | 6.9% | 15.5% |
| Vidur rematch (Llama-3-8B) | 8 | 10.4% | 25.1% |
| after the calibration fix (Llama-3-8B) | 8 | 4.2% | 12.5% |
| tensor parallel, TP=2 (Llama-3-8B) | 4 | 4.6% | 7.5% |
| shared-prefix workloads (Llama-3-8B) | 4 | 10.6% | 21.7% |
| **RTX 5090**, second machine (Llama-3-8B, Qwen2.5-7B/1.5B) | 16 | 8.5% | 21.5% |
| **RTX PRO 5000**, third machine (same models) | 16 | 7.9% | 18.9% |
| RTX PRO 5000 again, after the decode-context fix | 16 | 5.0% | 11.1% |
| RTX PRO 5000, third round | 16 | 6.9% | 11.9% |
| **RTX 5880 Ada**, fourth machine (same models) | 16 | 8.6% | 22.2% |
| **all** | **120** | **7.2%** | 109 of 120 within 15% |

- **The 80% interval** is built from the first 56 points (all but the RTX PRO 5000 rounds). In a
  time-ordered backtest (each round's
  interval built only from earlier rounds) it held 77% of the truths, not 80%
  ([intervals](docs/validation/intervals/README.md)). The twin under-predicts more often than
  it over-predicts.
- **Against [Vidur](https://github.com/microsoft/vidur)**, on the same 16 Llama-3-8B scenarios:
  10.0% vs 13.0% and 10.3% vs 16.4% mean error. Caveat: kvscope was calibrated on the A800,
  Vidur used its shipped A100 profiles; Vidur was closer on 4 of the 16.
- **The ground truth itself is noisy:** repeated `tune` runs of one server differ by 3-10%,
  so errors much below that cannot be told apart.
- **What failed:** three early held-out sets (15-17% error) before their causes were fixed;
  carrying a calibration to another TP size (13-16%, and the wrong call on TP2 vs two
  replicas); bursty-traffic losses (predicted -54%, measured -37%). Those features are marked
  experimental.
- **Tested setup:** A800, RTX 5090 and RTX PRO 5000 (each calibrated on itself), vLLM 0.32,
  Qwen2.5-0.5B/1.5B/7B and Llama-3-8B, synthetic length distributions. Carrying an A800
  calibration to the 5090 (`--gpu`) failed: 58% too low
  ([rtx5090](docs/validation/rtx5090/README.md)). On two more GPUs (RTX PRO 5000, RTX 5880
  Ada), `--gpu` passed on one (14%) and failed on the other (67%)
  ([gpus2](docs/validation/gpus2/README.md)). On their own calibrations, after the
  large-batch and mixed-step fixes, the PRO 5000 passed (7.9%) and the 5880 missed the 10% bar
  at 10.2% ([engconfirm3](docs/validation/engconfirm3/README.md)). After the decode-context fix,
  the PRO 5000 passed again (5.0%, 16 of 16 inside the interval). The 5880 came in at 9.3%, but with a
  +8.5% bias and 11 of 16 inside the interval, so it did not meet the bar
  ([engconfirm4](docs/validation/engconfirm4/README.md)). In a third round both passed: PRO 5000
  6.9%, 5880 8.6% with 15 of 16 inside, though the 5880 is still biased high (up to 22%)
  ([engconfirm5](docs/validation/engconfirm5/README.md)). In that round a simpler context cost
  did as well (7.2% vs 7.7%), so it is now the default. Elsewhere, `kvscope twin check` and
  `kvscope validate` run the same kind of check on your server.

Everything, with the scripts that score it, is in [docs/validation/](docs/validation/).

## Install

```bash
pipx install kvscope        # or: uv tool install kvscope   /   pip install kvscope
```

Python 3.9+.

## Which command answers what

| Question | Command |
|---|---|
| How many req/s under my SLOs, what limits it, for workloads and flags I haven't run? | `kvscope twin calibrate`, then `twin predict` / `twin report` |
| Is the twin right on my server? | `kvscope twin check` (your `vllm bench serve` runs), `kvscope validate` |
| What does the server itself sustain, and why not more? | `kvscope tune` |
| How much more of today's production traffic fits? | `kvscope headroom`, `kvscope exporter` |
| Did this upgrade cost capacity? (CI) | `kvscope tune --baseline` |
| Find better flags for me | `kvscope autotune -- <your serve command>` (slow: 15-45 min) |
| Is config B really better than A, or is it noise? | `kvscope ab` |
| Where does a step's time go? | `kvscope profile` |
| Why is prefix caching not hitting? | `kvscope prefix-xray` |
| What's happening in my server right now? | `kvscope` (live dashboard) |

**Experimental** (they run only with `--experimental`, and say why): `twin advise`
(fp8 / GPU / TP gains, roofline estimates), `twin --gpu` and `--tp` transfer, `twin --trace`,
`headroom --online`, `agent`, `proxy`, `mcp`.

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
kvscope twin calibrate http://localhost:8000 --out cal.json      # 4-8 minutes, on an idle server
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
- `--trace --experimental` replays a recorded trace (Mooncake JSONL, BurstGPT CSV) instead
  of synthetic lengths and Poisson arrivals. Not yet checked against a measurement.
- With several calibration files, you get a range instead of a single number.

Every number is a prediction with an 80% interval. Confirm the config you pick with
`kvscope tune`.

**Another model or GPU, without calibrating it.** Use `--as-model` to carry a calibration over
to a model you haven't calibrated: pass its `config.json`, plus the calibrated model's with
`--from-config`. `--gpu H100 --experimental` does the same for another GPU (unvalidated). Each part of the step time is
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
entries are evicted least recently used first. Pre-registered on Llama-3-8B: 10.6% mean
error, against 43.8% for the same twin without prefix modelling; its intervals held only 2 of
4 truths, both misses on the longest prefixes ([prefix](docs/validation/prefix/README.md)).

**Tensor parallelism.** Calibrate the TP server directly: at TP=2 that scored 4.6% mean
error ([tp](docs/validation/tp/README.md)). Carrying a TP=1 calibration to TP=2
(`--tp 2 --experimental`) scored 13-16% and called TP2 vs two replicas wrong on one of three
scenarios, so it is experimental.

**What is worth doing?** `kvscope twin advise --experimental` estimates per-GPU gains from
fp8 weights, an fp8 KV cache, TP2 vs two replicas and other GPUs, by roofline. None of these
is checked against measured gains yet, so do not buy hardware on them; confirm with `kvscope ab`.

**Calibration drift.** With `--online --experimental` (and `--watch`), `headroom` keeps
correcting the twin from live traffic. Each window it compares the live mean TPOT with what the twin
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

## `tune --baseline`: catch capacity regressions in CI

```bash
kvscope tune http://localhost:8000 --slo-ttft 1 --slo-tpot 0.05 --out baseline.json
# after the change:
kvscope tune http://localhost:8000 --slo-ttft 1 --slo-tpot 0.05 --baseline baseline.json
```

Exit codes:
- 3: the max sustainable rate fell by more than `--tolerance` (15% by default; see [abcheck](docs/validation/abcheck/README.md));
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

The default intervals come from checks on A800 and RTX 5090 GPUs. If you already have `vllm
bench serve` runs of your server (saved with `--save-result`), check the twin against them
first. It costs no GPU time:

```bash
kvscope twin check cal.json bench-*.json --slo-ttft 1 --slo-tpot 0.05
```

For each run saved with `--save-detailed` it replays the exact requests (arrival times and
lengths) in the twin and puts the measured and simulated SLO attainment and p90 TTFT/TPOT side
by side. With runs on both sides of the target, it also compares the measured capacity with
the twin's. A run saved without `--save-detailed` is compared on median TTFT and TPOT, with
the twin running the same number of requests at the same rate and the mean lengths.

For a stricter test, run a pre-registered check:

```bash
kvscope validate plan cal.json --scenarios scenarios.jsonl --out plan.json   # predictions, checksummed
kvscope validate run plan.json http://localhost:8000 --out-dir runs         # measure each scenario
kvscope validate score plan.json runs --out checks.json                     # scorecard
kvscope twin report cal.json --validation checks.json ...                   # intervals from your checks
```

The plan marks a scenario **soft** when the twin sees attainment falling slowly past its
capacity. One measurement is noisy there (two runs of one scenario gave 1.48 and 1.95 req/s), so
`validate run` measures it 4 times and the scorecard uses the mean
([longprompt](docs/validation/longprompt/README.md)).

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

## Prefix caching: `prefix-xray`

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

`kvscope proxy --experimental` runs it on live `/v1/chat/completions` traffic, and
`kvscope mcp --experimental` exposes it to coding agents over MCP.

## Experimental: does the server recover after a burst of agent sessions?

Agent sessions resend their growing context every turn, and prefix caching keeps that cheap.
A burst can break this:
1. The burst evicts the cached sessions.
2. Each session's next turn recomputes its whole context.
3. The recomputation keeps the cache full, so the server can stay degraded after the load
   drops.

A Poisson load test never shows this. `kvscope agent` runs steady sessions, then a surge,
then the steady rate again, and reports RECOVERED or TRAPPED. Its pre-registered test failed,
including a TRAPPED verdict on a control run with no surge
([results](docs/validation/agent-trap-results.md)), so it runs only with `--experimental`.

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

- **The twin has been tested in three setups:** A800, RTX 5090 and RTX PRO 5000, vLLM 0.32, a
  single GPU per server (plus TP=2 on A800), synthetic length distributions, and the models
  Qwen2.5-0.5B/1.5B/7B and Llama-3-8B. On an RTX 5880 Ada (a vGPU) its error was 8.6% in the
  latest round, but it over-predicts there: up to 22% too high. On anything else, check it with `validate`
  before trusting it.
- **Calibration needs an otherwise idle server;** `twin calibrate` waits for one and refuses
  a busy one. One calibration varies by about 2%; sessions on different GPUs and hours varied
  by 1.3% SD ([drift](docs/validation/drift/README.md)), so pass three calibrations.
- **A new vLLM version or GPU needs a new calibration,** and the twin's accuracy there is
  unknown until checked: the scheduler changes between releases.
- **`tune` and `autotune` push the server past capacity.** Run them only against a server you
  own.
- **kvscope can only show what the engine exports.** For example, no engine exports KV
  fragmentation.
- **The hints are rules of thumb.** They point at the usual cause, and your workload may
  have another.

More: [the twin's technical report](docs/report/kvscope-twin.md) · [what we learned measuring vLLM](docs/findings.md) · [where the twin sits among
simulators](docs/related-work.md) · [changelog](CHANGELOG.md) ·
[contributing](CONTRIBUTING.md). Bug reports with the engine version and the relevant
`/metrics` lines help the most.

## License

[MIT](LICENSE)
