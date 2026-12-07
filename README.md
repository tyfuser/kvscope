<h1 align="center">kvscope</h1>

<p align="center">
  <b><code>nvtop</code> for the KV cache of your LLM server.</b><br>
  Is your vLLM / SGLang server preempting, queueing, or missing the prefix cache? kvscope shows it live and tells you which flag to change.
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

Or try it without installing: `uvx kvscope --demo`. Python 3.9+, standard library only.

## Quick start

```bash
kvscope                          # finds vLLM / SGLang on localhost:8000 or :30000
kvscope http://gpu-box:8000      # a remote server
kvscope --demo                   # scripted replay, no GPU needed
```

Keys: `q` quit · `p` pause · `r` reset history · `?` help. For scripts: `kvscope URL --once --json`.

## What it tells you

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

## Limits

- kvscope shows what the engine exports. It does not measure KV fragmentation, because no
  engine exports it.
- Hints are rules of thumb built on those metrics. They point at the usual cause; your
  workload may have another.
- The [browser playground](https://tyfuser.github.io/kvscope/) is a simulation for
  explaining the concepts; it is not connected to a server.

## Contributing

Bug reports with your engine version and the relevant `/metrics` lines help the most.
See [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).

## License

[MIT](LICENSE)
