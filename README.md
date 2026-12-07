<h1 align="center">kvscope</h1>

<p align="center">
  <b><code>nvtop</code> for the KV cache of your LLM server.</b><br>
  See KV usage per engine, preemptions, prefix-cache hits, KV offload and PD transfer for vLLM and SGLang, live in your terminal.
</p>

<p align="center">
  <a href="https://pypi.org/project/kvscope/"><img src="https://img.shields.io/pypi/v/kvscope?color=2f81f7" alt="PyPI"></a>
  <a href="https://pypi.org/project/kvscope/"><img src="https://img.shields.io/pypi/pyversions/kvscope" alt="Python versions"></a>
  <a href="https://github.com/tyfuser/kvscope/actions/workflows/ci.yml"><img src="https://github.com/tyfuser/kvscope/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/tyfuser/kvscope/main/docs/kvscope.svg" alt="kvscope recorded against vLLM 0.32 with two data-parallel engines and CPU KV offload" width="860">
  <br><sub>Recorded against a real vLLM 0.32 server (Qwen2.5-0.5B, 2 data-parallel engines on A800, KV cache limited to 400 blocks per engine, CPU offload connector, 32 clients).</sub>
</p>

`nvidia-smi` shows the same 90%+ memory use whether your server is healthy or thrashing,
because vLLM and SGLang reserve the KV cache up front. The numbers that matter (how full the
KV cache really is, whether requests are being preempted, whether prefix caching is hitting)
are already in the server's Prometheus `/metrics`. kvscope reads them and shows them in one
screen, with **no dependencies** and nothing to install on the server.

## Install

```bash
pipx install kvscope        # or: uv tool install kvscope   /   pip install kvscope
```

Or run it once without installing: `uvx kvscope --demo`. Python 3.9+, standard library only.

## Quick start

```bash
kvscope --url http://localhost:8000      # vLLM (auto-detected)
kvscope --url http://localhost:30000     # SGLang: start it with --enable-metrics
kvscope --demo                           # scripted replay, no GPU needed
kvscope --url http://localhost:8000 --once --json   # one snapshot for scripts
```

## What it shows

| Panel | What you learn |
| :--- | :--- |
| **KV usage + trend** | How full the KV cache is, and an OOM ETA from the recent slope |
| **Prefix hit rate** | Share of prompt tokens served from the prefix cache, over the last refresh |
| **Running / waiting / preemptions** | Queue build-up and preemptions per second (SGLang: retractions) |
| **Per engine replica** | One row per vLLM data-parallel engine or SGLang DP rank. The headline is the **max**, so one engine near OOM is never averaged away |
| **KV lifecycle, tiers & transfer** | Only when the server exposes it: hit rate of an external KV tier (LMCache, CPU offload), SGLang HiCache host-tier usage, PD-disaggregation KV transfer speed and latency, and how long KV blocks live before eviction |

## Find out why prefix caching misses: `prefix-xray`

A timestamp, a request ID or reordered JSON tool schemas near the top of a prompt silently
turns off prefix caching for everything after it. Give `prefix-xray` two prompts (text or
OpenAI chat JSON) and it shows where they diverge and why:

```console
$ kvscope prefix-xray examples/prompt_a.json examples/prompt_b.json
  Shared prefix (LCP): 69.5% (178 / 256 tokens, 541 chars)
  Divergence offset  : byte 541 | token #178
  Culprit detected   : timestamp_jitter
  Wasted prefill     : 78 tokens (~19.5 ms TTFT, ~10.92 TFLOPs @ 70B)

  Fix: Remove per-second timestamps from the system prompt (or move dynamic date/time
       into the final user turn, or quantize to day/hour buckets).
```

Detected culprits: `timestamp_jitter`, `request_id_or_uuid`, `reordered_json_tools`,
`whitespace_drift`. The byte offset is exact; token offsets use a built-in approximate
tokenizer, and the wasted-time figures are estimates from `--prefill-tps` and `--model-params-b`.

### Watch live traffic: `kvscope proxy`

Put the proxy in front of your server to run the same check on every
`/v1/chat/completions` request, and read the results from `GET /kvscope/stats`:

```bash
kvscope proxy --listen 127.0.0.1:8001 --upstream http://127.0.0.1:8000
```

### Use it from your coding agent: MCP

`kvscope mcp` is a stdio MCP server with two tools, `check_prefix_stability` and
`inspect_kv_metrics`:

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

## Limits

- kvscope shows what the engine exports. It does not measure KV fragmentation, because no
  engine exports it.
- SGLang HiCache and PD-transfer panels are covered by unit tests built from upstream metric
  definitions, not yet by a live run. Reports from real deployments are very welcome.
- The [browser playground](https://tyfuser.github.io/kvscope/) is a simulation for
  explaining the concepts; it is not connected to a server.

## Contributing

Bug reports with your engine version and the relevant `/metrics` lines help the most.
See [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).

## License

[MIT](LICENSE)
