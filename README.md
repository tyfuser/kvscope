# kvscope

[![CI](https://github.com/tyfuser/kvscope/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/kvscope/actions/workflows/ci.yml)
[![Interactive Playground](https://img.shields.io/badge/kvscope-60%20FPS%20Live%20Playground-38bdf8)](https://tyfuser.github.io/kvscope/)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

> **Try the [Interactive 60 FPS `kvscope` + `prefix-xray` Playground →](https://tyfuser.github.io/kvscope/)** — Watch 256 physical KV-cache blocks fill up under 1-token timestamp jitter, trigger an OOM preemption storm, enable APC/RadixCache, and debug live prompt diffs in your browser!

**`nvtop` for the KV cache of vLLM, SGLang & [`paged-infer`](https://github.com/tyfuser/paged-infer) servers: KV usage per engine replica, preemption storms, KV offload tiers and PD transfer, plus a debugger for silent prefix-cache misses (`prefix-xray`).**

In production LLM serving, `nvidia-smi` shows **95% GPU memory used** whether your cluster is healthy or silently thrashing in a KV-cache preemption storm. Even worse, a **single volatile token** early in a system prompt (a timestamp, random `request_id`, reordered JSON tool schema, or trailing space) silently invalidates Automatic Prefix Caching (vLLM APC) and RadixAttention (SGLang) — multiplying prefill FLOPs and TTFT by 5–10× with zero error logs.

`kvscope` is a **zero-dependency** Python CLI + MCP server that gives you:
1. **Real-time KV-Cache Terminal Dashboard (`kvscope`)** — auto-detects Prometheus `/metrics` from **vLLM**, **SGLang**, and **`paged-infer`**, rendering KV-cache usage (per engine replica when you run data parallel), prefix-cache hit rate, preemption rate, sparkline trend, **OOM ETA**, and — when the server exposes them — KV offload tiers (vLLM KV connectors such as LMCache / CPU offloading, SGLang HiCache), PD-disaggregation KV transfer speed, and KV block lifetime / idle-before-evict.
2. **`prefix-xray` Silent Prefix-Miss Debugger** — compares 2+ prompts or OpenAI chat JSON payloads to pinpoint the **exact byte & token offset** where prefix caching breaks, diagnoses the culprit (`timestamp_jitter`, `reordered_json_tools`, `request_id_or_uuid`, `whitespace_drift`), estimates wasted TTFT & TFLOPs, and outputs a colorized diff + concrete fix.
3. **Zero-Dep MCP Server (`kvscope mcp`)** — lets Cursor, Claude Code, and Antigravity run `check_prefix_stability` and `inspect_kv_metrics` directly inside your coding loop.

---

## Architecture

```text
  vLLM / SGLang / paged-infer (/metrics)        OpenAI Chat JSON / Multi-Turn Prompts
                 │                                                │
                 ▼                                                ▼
      ┌────────────────────┐                          ┌───────────────────────┐
      │   kvscope.scraper    │                          │   kvscope.prefix_xray   │
      │ • Auto-detects eng │                          │ • Exact byte/tok LCP  │
      │ • Preemption rate  │                          │ • Culprit classifier  │
      │ • Linear OOM ETA   │                          │ • TTFT & TFLOPs waste │
      └─────────┬──────────┘                          └───────────┬───────────┘
                │                                                 │
                ▼                                                 ▼
      ┌────────────────────┐                          ┌───────────────────────┐
      │   kvscope.tui (CLI)  │                          │  kvscope.mcp_server     │
      │ • Per-engine view  │                          │ • check_prefix_stab.  │
      │ • Sparkline + ETA  │                          │ • inspect_kv_metrics  │
      └────────────────────┘                          └───────────────────────┘
```

---

## Install & Quick Start (Zero Dependencies)

Requires Python 3.9+ with **zero runtime dependencies**.

```bash
pip install git+https://github.com/tyfuser/kvscope.git
```

### 1. Run `kvscope --demo` (No GPU Required!)

```bash
kvscope --demo --once
```

```text
kvscope — nvtop for LLM KV-Cache & Prefix Stability  [engine: vllm | target: demo (vllm)]
==============================================================================
  Status : [OOM_IMMINENT]  KV Pressure & Queue Buildup

  KV-Cache Usage  : [████████████████████████░░░░]  84.0%   Trend: ▄▄▅▆▇
  Prefix Hit Rate : [███░░░░░░░░░░░░░░░░░░░░░░░░░]  11.0%

  Requests Running: 31    Waiting Queue: 9     Preemptions: 4 (1.50/s)
  OOM ETA         : 2.2s

  Example prefix-busting culprits (demo data; run `kvscope prefix-xray` on your prompts):
    • timestamp_jitter (tok #18, -79% hit rate): System prompt embeds `Current time: 2026-12-03T04:12:09Z` at token 18
    • reordered_json_tools (tok #142, -64% hit rate): Tool schema keys serialized with non-deterministic dict order
    • request_id_or_uuid (tok #31, -82% hit rate): `request_id=req_9f4a...` injected before shared RAG context
==============================================================================
```

### 2. Monitor a Live vLLM, SGLang, or `paged-infer` Server

```bash
# Auto-detects vLLM, SGLang, or paged-infer from /metrics
kvscope --url http://localhost:8000
kvscope --url http://localhost:30000 --interval 0.5
kvscope --url http://localhost:8000 --once --json
```

Supported Prometheus metrics (checked against vLLM and SGLang main in December 2026):

| Engine | Core | KV tiers & transfer (shown only when exposed) |
| :--- | :--- | :--- |
| **vLLM** (V1) | `kv_cache_usage_perc`, `num_requests_running` / `waiting`, `num_preemptions_total`, `prefix_cache_hits_total` / `queries_total` (older `gpu_*` names also accepted) | `external_prefix_cache_hits_total` / `queries_total` (KV connectors), `kv_block_lifetime_seconds`, `kv_block_idle_before_evict_seconds`, `kv_block_reuse_gap_seconds` (start vLLM with `--kv-cache-metrics`) |
| **SGLang** | `token_usage`, `cache_hit_rate`, `num_running_reqs`, `num_queue_reqs`, retractions (SGLang's name for preemption: `num_retracted_requests_total` on main, the `num_retractions` histogram on v0.5.x) | `hicache_host_used_tokens` / `total_tokens`, `kv_transfer_speed_gb_s`, `kv_transfer_latency_ms` |
| **`paged-infer`** | `paged_infer_kv_cache_utilization`, `paged_infer_prefix_cache_hit_ratio`, `paged_infer_requests_running` / `waiting`, `paged_infer_preemptions_total` | — |

**Multiple engine replicas.** vLLM data-parallel engines (label `engine`) and SGLang DP ranks (label `dp_rank`) each get their own row. The headline KV usage is the **maximum** across replicas, so one replica near OOM is never averaged away by idle ones.

Rates such as prefix-cache hit rate and the histogram averages are computed over the last refresh interval, not since server start.

Real output against **vLLM v0.32** (Qwen2.5-0.5B, 2 data-parallel engines on A800, KV cache deliberately limited to 400 blocks per engine, 32 concurrent clients, half of them with a timestamp in the system prompt):

```text
kvscope — nvtop for LLM KV-Cache & Prefix Stability  [engine: vllm | target: http://127.0.0.1:18000]
==============================================================================
  Status : [PREEMPTION_STORM]

  KV Usage (max)  : [█████████████████████████░░░]  90.2%   Trend: ███▇
  Prefix Hit Rate : [███████████████░░░░░░░░░░░░░]  54.3%

  Requests Running: 15    Waiting Queue: 16    Preemptions: 763 (21.87/s)
  OOM ETA         : stable (∞)

  Per engine replica (2 replicas)
       0 [██████████████████░░]  90.2%  run 6    wait 9
       1 [█████████████████░░░]  86.5%  run 9    wait 7

  KV lifecycle, tiers & transfer
    Avg block lifetime          : 490 ms
    Avg idle before evict       : 466 ms
    Avg block reuse gap         : 121 ms
==============================================================================
```

With vLLM's `SimpleCPUOffloadConnector` enabled, the same section also shows `External KV hit (connector)`, the share of prefix lookups served from the CPU tier.

### 3. Diagnose Silent Prefix-Cache Misses with `prefix-xray`

```bash
kvscope prefix-xray examples/prompt_a.json examples/prompt_b.json
```

Outputs the exact byte offset and an approximate token offset (built-in tokenizer, no model download) of the divergence, culprit classification, estimated wasted TTFT (ms) and TFLOPs, unified diff, and an actionable fix.

---

## MCP Server (Cursor / Claude Code / Antigravity)

Expose `check_prefix_stability(prompts)` and `inspect_kv_metrics(url)` as a zero-dependency JSON-RPC 2.0 stdio MCP server:

```json
{
  "mcpServers": {
    "kvscope": {
      "command": "kvscope",
      "args": ["mcp"]
    }
  }
}
```

Or run directly via `python3 -m kvscope.mcp_server`.

---

## Development

```bash
PYTHONPATH=src pytest -v
```

## License

MIT — Copyright (c) 2026 Yifan Tang.
