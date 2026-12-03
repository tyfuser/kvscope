# kvtop

[![CI](https://github.com/tyfuser/kvtop/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/kvtop/actions/workflows/ci.yml)
[![Interactive Playground](https://img.shields.io/badge/kvtop-60%20FPS%20Live%20Playground-38bdf8)](https://tyfuser.github.io/kvtop/)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

> **Try the [Interactive 60 FPS `kvtop` + `prefix-xray` Playground →](https://tyfuser.github.io/kvtop/)** — Watch 256 physical KV-cache blocks fill up under 1-token timestamp jitter, trigger an OOM preemption storm, enable APC/RadixCache, and debug live prompt diffs in your browser!

**`nvtop` for vLLM, SGLang & [`paged-infer`](https://github.com/tyfuser/paged-infer) KV-cache fragmentation, preemption storms, and silent prefix-cache misses (`prefix-xray`).**

In production LLM serving, `nvidia-smi` shows **95% GPU memory used** whether your cluster is healthy or silently thrashing in a KV-cache preemption storm. Even worse, a **single volatile token** early in a system prompt (a timestamp, random `request_id`, reordered JSON tool schema, or trailing space) silently invalidates Automatic Prefix Caching (vLLM APC) and RadixAttention (SGLang) — multiplying prefill FLOPs and TTFT by 5–10× with zero error logs.

`kvtop` is a **zero-dependency** Python CLI + MCP server that gives you:
1. **Real-time KV-Cache Terminal Dashboard (`kvtop`)** — auto-detects Prometheus `/metrics` from **vLLM**, **SGLang**, and **`paged-infer`**, rendering KV block utilization, prefix-cache hit rate, preemption rate, sparkline trend, and **OOM ETA**.
2. **`prefix-xray` Silent Prefix-Miss Debugger** — compares 2+ prompts or OpenAI chat JSON payloads to pinpoint the **exact byte & token offset** where prefix caching breaks, diagnoses the culprit (`timestamp_jitter`, `reordered_json_tools`, `request_id_or_uuid`, `whitespace_drift`), estimates wasted TTFT & TFLOPs, and outputs a colorized diff + concrete fix.
3. **Zero-Dep MCP Server (`kvtop mcp`)** — lets Cursor, Claude Code, and Antigravity run `check_prefix_stability` and `inspect_kv_metrics` directly inside your coding loop.

---

## Architecture

```text
  vLLM / SGLang / paged-infer (/metrics)        OpenAI Chat JSON / Multi-Turn Prompts
                 │                                                │
                 ▼                                                ▼
      ┌────────────────────┐                          ┌───────────────────────┐
      │   kvtop.scraper    │                          │   kvtop.prefix_xray   │
      │ • Auto-detects eng │                          │ • Exact byte/tok LCP  │
      │ • Preemption rate  │                          │ • Culprit classifier  │
      │ • Linear OOM ETA   │                          │ • TTFT & TFLOPs waste │
      └─────────┬──────────┘                          └───────────┬───────────┘
                │                                                 │
                ▼                                                 ▼
      ┌────────────────────┐                          ┌───────────────────────┐
      │   kvtop.tui (CLI)  │                          │  kvtop.mcp_server     │
      │ • 64-block heatmap │                          │ • check_prefix_stab.  │
      │ • Sparkline + ETA  │                          │ • inspect_kv_metrics  │
      └────────────────────┘                          └───────────────────────┘
```

---

## Install & Quick Start (Zero Dependencies)

Requires Python 3.9+ with **zero runtime dependencies**.

```bash
pip install git+https://github.com/tyfuser/kvtop.git
```

### 1. Run `kvtop --demo` (No GPU Required!)

```bash
kvtop --demo --once
```

```text
kvtop — nvtop for LLM KV-Cache & Prefix Stability  [engine: vllm | target: demo (vllm)]
==============================================================================
  Status : [PREEMPTION_STORM]  KV Fragmentation & Queue Buildup

  KV-Cache Usage  : [████████████████████████░░░░]  84.0%   Trend: ▃▃▄▅▆▆
  Prefix Hit Rate : [███░░░░░░░░░░░░░░░░░░░░░░░░░]  11.0%

  Requests Running: 31    Waiting Queue: 9     Preemptions: 4 (1.50/s)
  OOM ETA         : 2.2s

  Physical KV Block Map (64-block sample) [█ shared  ▓ active  ▒ frag  ░ free]
  ████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
  ▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░

  Top Silent Prefix-Busting Culprits (prefix-xray):
    • timestamp_jitter (tok #18, -79% hit rate): System prompt embeds `Current time: 2026-12-03T04:12:09Z` at token 18
    • reordered_json_tools (tok #142, -64% hit rate): Tool schema keys serialized with non-deterministic dict order
    • request_id_or_uuid (tok #31, -82% hit rate): `request_id=req_9f4a...` injected before shared RAG context
==============================================================================
```

### 2. Monitor a Live vLLM, SGLang, or `paged-infer` Server

```bash
# Auto-detects vLLM, SGLang, or paged-infer from /metrics
kvtop --url http://localhost:8000
kvtop --url http://localhost:30000 --interval 0.5
kvtop --url http://localhost:8000 --once --json
```

Supported Prometheus metrics:
- **vLLM**: `vllm:gpu_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:num_preemptions_total`, `vllm:gpu_prefix_cache_hit_rate`
- **SGLang**: `sglang:token_usage`, `sglang:cache_hit_rate`, `sglang:num_queue_reqs`, `sglang:num_running_reqs`
- **`paged-infer`**: `paged_infer_kv_cache_utilization`, `paged_infer_prefix_cache_hit_ratio`, `paged_infer_requests_running`, `paged_infer_requests_waiting`

### 3. Diagnose Silent Prefix-Cache Misses with `prefix-xray`

```bash
kvtop prefix-xray examples/prompt_a.json examples/prompt_b.json
```

Outputs exact byte & token divergence offset, culprit classification, estimated wasted TTFT (ms) and TFLOPs, unified diff, and an actionable fix.

---

## MCP Server (Cursor / Claude Code / Antigravity)

Expose `check_prefix_stability(prompts)` and `inspect_kv_metrics(url)` as a zero-dependency JSON-RPC 2.0 stdio MCP server:

```json
{
  "mcpServers": {
    "kvtop": {
      "command": "kvtop",
      "args": ["mcp"]
    }
  }
}
```

Or run directly via `python3 -m kvtop.mcp_server`.

---

## Development

```bash
PYTHONPATH=src pytest -v
```

## License

MIT — Copyright (c) 2026 Yifan Tang.
