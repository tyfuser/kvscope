# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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

[Unreleased]: https://github.com/tyfuser/kvscope/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/tyfuser/kvscope/releases/tag/v0.2.0
