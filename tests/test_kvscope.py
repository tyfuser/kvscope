"""Test suite for kvscope (scraper, status and hints, prefix-xray, CLI, MCP, proxy)."""

from __future__ import annotations

import http.server
import io
import json
import threading
import urllib.request
from pathlib import Path

import pytest

from kvscope.cli import main
from kvscope.mcp_server import handle_request, run_mcp_server
from kvscope.prefix_xray import analyze_prompts, format_xray_report
from kvscope.proxy import create_proxy_server
from kvscope.scraper import (
    DemoWorkloadGenerator,
    MetricsScraper,
    classify_status,
    diagnose,
    discover_server,
    extract_kv_snapshot,
    normalize_metrics_url,
    parse_prometheus_text,
    scrape_url,
)
from kvscope.tui import render_dashboard

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


# --- Prometheus Scraping & Engine Detection Tests ---


def test_parse_vllm_prometheus_metrics() -> None:
    sample = """
# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage.
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc{model_name="Llama-3.3-70B"} 0.842
vllm:num_requests_running{model_name="Llama-3.3-70B"} 28
vllm:num_requests_waiting{model_name="Llama-3.3-70B"} 6
vllm:num_preemptions_total{model_name="Llama-3.3-70B"} 14
vllm:gpu_prefix_cache_hit_rate{model_name="Llama-3.3-70B"} 0.735
"""
    metrics = parse_prometheus_text(sample)
    snap = extract_kv_snapshot(metrics, timestamp=1000.0)
    assert snap.engine == "vllm"
    assert snap.kv_cache_usage == pytest.approx(0.842)
    assert snap.prefix_cache_hit_rate == pytest.approx(0.735)
    assert snap.requests_running == 28
    assert snap.requests_waiting == 6
    assert snap.preemptions_total == 14.0
    # One scrape cannot measure a preemption rate, so 6 waiting requests mean QUEUEING.
    assert snap.status == "QUEUEING"


def test_parse_sglang_prometheus_metrics() -> None:
    sample = """
sglang:token_usage{model="Qwen2.5-72B"} 0.91
sglang:cache_hit_rate{model="Qwen2.5-72B"} 0.88
sglang:num_queue_reqs{model="Qwen2.5-72B"} 5
sglang:num_running_reqs{model="Qwen2.5-72B"} 32
"""
    metrics = parse_prometheus_text(sample)
    snap = extract_kv_snapshot(metrics, timestamp=2000.0)
    assert snap.engine == "sglang"
    assert snap.kv_cache_usage == pytest.approx(0.91)
    assert snap.prefix_cache_hit_rate == pytest.approx(0.88)
    assert snap.requests_waiting == 5
    assert snap.requests_running == 32
    assert snap.status == "QUEUEING"


def test_parse_paged_infer_prometheus_metrics() -> None:
    sample = """
paged_infer_kv_cache_utilization 0.42
paged_infer_prefix_cache_hit_ratio 0.93
paged_infer_requests_running 12
paged_infer_requests_waiting 0
paged_infer_preemptions_total 0
"""
    metrics = parse_prometheus_text(sample)
    snap = extract_kv_snapshot(metrics, timestamp=3000.0)
    assert snap.engine == "paged-infer"
    assert snap.kv_cache_usage == pytest.approx(0.42)
    assert snap.prefix_cache_hit_rate == pytest.approx(0.93)
    assert snap.requests_running == 12
    assert snap.status == "HEALTHY"


def test_status_is_driven_by_preemptions_and_queue_not_kv_usage() -> None:
    # A full KV cache with nothing waiting is normal for vLLM / SGLang.
    assert classify_status(running=20, waiting=0, preemptions_per_sec=0.0) == "HEALTHY"
    assert classify_status(running=0, waiting=0, preemptions_per_sec=0.0) == "IDLE"
    assert classify_status(running=20, waiting=3, preemptions_per_sec=0.0) == "QUEUEING"
    assert classify_status(running=20, waiting=3, preemptions_per_sec=0.5) == "PREEMPTING"
    full = MetricsScraper("http://x").parse_snapshot(
        "vllm:kv_cache_usage_perc 0.99\nvllm:num_requests_running 20\n", timestamp=0.0
    )
    assert full.status == "HEALTHY" and full.hints == []


def test_preemption_rate_uses_a_window_not_one_interval() -> None:
    scraper = MetricsScraper("http://x")
    base = "vllm:kv_cache_usage_perc 0.99\nvllm:num_requests_running 10\nvllm:num_requests_waiting 4\n"
    for t, total in [(0, 0), (2, 10), (4, 20), (6, 20), (8, 20), (10, 20)]:
        snap = scraper.parse_snapshot(base + f"vllm:num_preemptions_total {total}\n", timestamp=float(t))
    # 20 preemptions over the last 10 s, although the last 3 intervals had none.
    assert snap.preemptions_per_sec == pytest.approx(2.0)
    assert snap.status == "PREEMPTING"
    text = " ".join(h["text"] for h in snap.hints)
    assert "--gpu-memory-utilization" in text and "--max-num-seqs" in text


def test_hints_use_engine_specific_flags_and_flag_imbalance() -> None:
    scraper = MetricsScraper("http://x")
    page = (
        'sglang:token_usage{dp_rank="0"} 0.95\nsglang:token_usage{dp_rank="1"} 0.40\n'
        'sglang:num_running_reqs{dp_rank="0"} 8\nsglang:num_queue_reqs{dp_rank="0"} 5\n'
        'sglang:num_running_reqs{dp_rank="1"} 3\nsglang:cache_hit_rate 0.05\n'
    )
    snap = scraper.parse_snapshot(page, timestamp=0.0)
    text = " | ".join(h["text"] for h in snap.hints)
    assert "--mem-fraction-static" in text
    assert "unbalanced" in text
    assert "prefix-xray" in text
    assert len(diagnose(snap)) <= 3


def test_queue_with_free_kv_points_at_batch_limit() -> None:
    snap = MetricsScraper("http://x").parse_snapshot(
        "vllm:kv_cache_usage_perc 0.3\nvllm:num_requests_running 256\nvllm:num_requests_waiting 40\n",
        timestamp=0.0,
    )
    assert any("batch limit" in h["text"] for h in snap.hints)


def test_demo_workload_generator_progression() -> None:
    gen = DemoWorkloadGenerator(engine="vllm")
    snaps = [gen.next_snapshot() for _ in range(len(gen._SCRIPT))]
    assert snaps[0].status == "HEALTHY"
    assert {"QUEUEING", "PREEMPTING"} <= {s.status for s in snaps}
    assert snaps[-1].status == "HEALTHY"
    assert len(snaps[0].per_engine) == 2
    assert "external_prefix_hit_rate" in snaps[0].kv_tiers
    sg = DemoWorkloadGenerator(engine="sglang")
    assert [sg.next_snapshot() for _ in range(7)][-1].preemptions_total > 0


# --- prefix-xray Diagnostic Tests ---


def test_prefix_xray_timestamp_jitter() -> None:
    p1 = (
        "System: You are an SRE assistant. Current time: 2026-12-03T04:12:09Z. "
        "Always check PagedAttention block tables and prefix hit rates."
    )
    p2 = (
        "System: You are an SRE assistant. Current time: 2026-12-03T04:12:14Z. "
        "Always check PagedAttention block tables and prefix hit rates."
    )
    rep = analyze_prompts([p1, p2])
    assert rep.culprit_category == "timestamp_jitter"
    assert rep.divergence_byte_offset > 40
    assert rep.divergence_token_offset > 10
    assert rep.wasted_prefill_tokens > 0
    assert rep.estimated_wasted_ttft_ms > 0
    rendered = format_xray_report(rep, color=False)
    assert "timestamp_jitter" in rendered
    assert "Unified Diff" in rendered


def test_prefix_xray_reordered_json_tools() -> None:
    payload_a = {
        "tools": [
            {"name": "search_docs", "params": {"query": "string"}},
            {"name": "query_metrics", "params": {"promql": "string"}},
        ],
        "messages": [{"role": "user", "content": "Check latency"}],
    }
    payload_b = {
        "tools": [
            {"name": "query_metrics", "params": {"promql": "string"}},
            {"name": "search_docs", "params": {"query": "string"}},
        ],
        "messages": [{"role": "user", "content": "Check latency"}],
    }
    rep = analyze_prompts([payload_a, payload_b])
    assert rep.culprit_category == "reordered_json_tools"
    assert rep.shared_prefix_ratio < 0.5


def test_prefix_xray_uuid_and_whitespace() -> None:
    u1 = "System: RAG helper | request_id=req_9f4a8c12-3b2a-4c11-9a01-112233445566\nContext: shared"
    u2 = "System: RAG helper | request_id=req_7d2e1b09-8f4c-4e22-8b02-667788990011\nContext: shared"
    rep_uuid = analyze_prompts([u1, u2])
    assert rep_uuid.culprit_category == "request_id_or_uuid"

    w1 = "System: Hello world.  \nAlways answer in markdown."
    w2 = "System: Hello world.\nAlways answer in markdown."
    rep_ws = analyze_prompts([w1, w2])
    assert rep_ws.culprit_category == "whitespace_drift"

    rep_same = analyze_prompts(["same prompt", "same prompt"])
    assert rep_same.culprit_category == "identical"
    assert rep_same.shared_prefix_ratio == 1.0


# --- CLI Tests ---


def test_cli_demo_once_and_prefix_xray(capsys: pytest.CaptureFixture[str]) -> None:
    rc_demo = main(["--demo", "--once", "--no-color"])
    assert rc_demo == 0
    out_demo = capsys.readouterr().out
    assert "kvscope" in out_demo
    assert "PREEMPTING" in out_demo
    assert "Diagnosis" in out_demo
    assert "OOM" not in out_demo

    rc_json = main(["--demo", "--once", "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out.strip())
    assert data["engine"] == "vllm"
    assert 0.0 <= data["kv_cache_usage"] <= 1.0

    rc_xr = main(
        [
            "prefix-xray",
            str(EXAMPLES_DIR / "prompt_a.json"),
            str(EXAMPLES_DIR / "prompt_b.json"),
            "--no-color",
        ]
    )
    assert rc_xr == 0
    out_xr = capsys.readouterr().out
    assert "timestamp_jitter" in out_xr


# --- MCP JSON-RPC 2.0 Server Tests ---


def test_mcp_tools_list_and_calls() -> None:
    init_resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "kvscope"

    list_resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {"check_prefix_stability", "inspect_kv_metrics"}

    # check_prefix_stability
    call_xr = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "check_prefix_stability",
                "arguments": {
                    "prompts": [
                        "System: Current time: 2026-12-03T04:00:01Z\nShared docs...",
                        "System: Current time: 2026-12-03T04:00:09Z\nShared docs...",
                    ]
                },
            },
        }
    )
    assert call_xr is not None
    assert call_xr["result"]["isError"] is False
    xr_payload = json.loads(call_xr["result"]["content"][0]["text"])
    assert xr_payload["culprit_category"] == "timestamp_jitter"

    # inspect_kv_metrics (demo)
    call_metrics = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "inspect_kv_metrics",
                "arguments": {"url": "demo", "engine": "sglang"},
            },
        }
    )
    assert call_metrics is not None
    assert call_metrics["result"]["isError"] is False
    m_payload = json.loads(call_metrics["result"]["content"][0]["text"])
    assert m_payload["engine"] == "sglang"
    assert m_payload["kv_cache_usage"] > 0


def test_mcp_stdio_loop() -> None:
    reqs = (
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
        + "\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "inspect_kv_metrics",
                    "arguments": {"url": "demo", "engine": "sglang"},
                },
            }
        )
        + "\n"
    )
    out = io.StringIO()
    rc = run_mcp_server(stdin=io.StringIO(reqs), stdout=out)
    assert rc == 0
    lines = [json.loads(ln) for ln in out.getvalue().strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["id"] == 10
    payload = json.loads(lines[1]["result"]["content"][0]["text"])
    assert payload["engine"] == "sglang"
    assert payload["hints"]


# --- vLLM V1 Windowed Delta, URL Security, TUI Label & Proxy Tests ---


def test_vllm_v1_windowed_delta_prefix_cache_rate() -> None:
    scraper = MetricsScraper("http://localhost:8000")

    # Scrape 1: first scrape falls back to cumulative ratio (900 / 1000 = 0.90)
    tick1 = """
vllm:kv_cache_usage_perc 0.45
vllm:prefix_cache_hits 900
vllm:prefix_cache_queries 1000
vllm:num_requests_running 10
vllm:num_requests_waiting 0
vllm:num_preemptions_total 0
"""
    s1 = scraper.parse_snapshot(tick1, timestamp=100.0)
    assert s1.engine == "vllm"
    assert s1.prefix_cache_hit_rate == pytest.approx(0.90)

    # Scrape 2: +20 hits over +200 queries -> windowed delta is 0.10 (NOT cumulative 920/1200=0.767!)
    tick2 = """
vllm:kv_cache_usage_perc 0.62
vllm:prefix_cache_hits 920
vllm:prefix_cache_queries 1200
vllm:num_requests_running 18
vllm:num_requests_waiting 2
vllm:num_preemptions_total 1
"""
    s2 = scraper.parse_snapshot(tick2, timestamp=102.0)
    assert s2.prefix_cache_hit_rate == pytest.approx(0.10)
    assert s2.preemptions_per_sec == pytest.approx(0.5)

    # Also verify legacy gpu_prefix_cache_hits_total / queries_total counter pair
    scraper_legacy = MetricsScraper("http://localhost:8000")
    l1 = scraper_legacy.parse_snapshot(
        "vllm:gpu_cache_usage_perc 0.5\nvllm:gpu_prefix_cache_hits_total 80\nvllm:gpu_prefix_cache_queries_total 100\n",
        timestamp=200.0,
    )
    assert l1.prefix_cache_hit_rate == pytest.approx(0.80)
    l2 = scraper_legacy.parse_snapshot(
        "vllm:gpu_cache_usage_perc 0.55\n"
        "vllm:gpu_prefix_cache_hits_total 90\n"
        "vllm:gpu_prefix_cache_queries_total 150\n",
        timestamp=202.0,
    )
    # delta: 10 / 50 = 0.20
    assert l2.prefix_cache_hit_rate == pytest.approx(0.20)


def test_scraper_rejects_non_http_url_schemes() -> None:
    for bad_url in ("file:///etc/passwd", "file:/etc/passwd", "ftp://example.com/metrics", ""):
        with pytest.raises(ValueError):
            normalize_metrics_url(bad_url)
        with pytest.raises(ValueError):
            scrape_url(bad_url)
        with pytest.raises(ValueError):
            MetricsScraper(bad_url)

    assert normalize_metrics_url("localhost:8000") == "http://localhost:8000/metrics"
    assert normalize_metrics_url("https://vllm.local:8443") == "https://vllm.local:8443/metrics"


def test_tui_has_no_fabricated_fragmentation_view(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--demo", "--once", "--no-color"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "frag" not in out
    assert "Block Map" not in out


def test_multi_engine_takes_worst_replica_not_average() -> None:
    sample = """
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.93
vllm:kv_cache_usage_perc{engine="1",model_name="m"} 0.10
vllm:num_requests_running{engine="0",model_name="m"} 30
vllm:num_requests_running{engine="1",model_name="m"} 2
vllm:num_requests_waiting{engine="0",model_name="m"} 7
vllm:num_requests_waiting{engine="1",model_name="m"} 0
"""
    scraper = MetricsScraper("http://localhost:8000")
    snap = scraper.parse_snapshot(sample, timestamp=1.0)
    assert snap.kv_cache_usage == pytest.approx(0.93)
    assert snap.status != "HEALTHY"
    assert snap.requests_running == 32 and snap.requests_waiting == 7
    assert [r["engine"] for r in snap.per_engine] == ["0", "1"]
    assert snap.per_engine[0]["kv_cache_usage"] == pytest.approx(0.93)
    assert snap.per_engine[1]["running"] == 2
    out = render_dashboard(snap, history=[], target="t", color=False)
    assert "Engines (2 replicas)" in out and "93.0%" in out and "10.0%" in out


def test_single_engine_has_no_per_engine_rows() -> None:
    sample = 'vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.5\n'
    snap = MetricsScraper("http://localhost:8000").parse_snapshot(sample, timestamp=1.0)
    assert snap.per_engine == []


def test_sglang_retractions_count_as_preemptions() -> None:
    scraper = MetricsScraper("http://localhost:30000")
    base = "sglang:token_usage 0.5\nsglang:num_running_reqs 4\n"
    scraper.parse_snapshot(base + "sglang:num_retracted_requests_total 10\n", timestamp=0.0)
    snap = scraper.parse_snapshot(base + "sglang:num_retracted_requests_total 14\n", timestamp=2.0)
    assert snap.preemptions_total == 14.0
    assert snap.preemptions_per_sec == pytest.approx(2.0)


def test_sglang_v05_retraction_histogram_counts_as_preemptions() -> None:
    sample = """
sglang:token_usage{tp_rank="0"} 0.77
sglang:num_retractions_bucket{le="0.0",tp_rank="0"} 382
sglang:num_retractions_count{tp_rank="0"} 391
sglang:num_retractions_sum{tp_rank="0"} 9
"""
    snap = MetricsScraper("http://localhost:30000").parse_snapshot(sample, timestamp=0.0)
    assert snap.preemptions_total == 9.0


def test_kv_tiers_vllm_connector_and_block_lifetime() -> None:
    scraper = MetricsScraper("http://localhost:8000")

    def page(ext_hits: int, ext_q: int, idle_sum: float, idle_n: int) -> str:
        return (
            'vllm:kv_cache_usage_perc{engine="0"} 0.4\n'
            f'vllm:external_prefix_cache_hits_total{{engine="0"}} {ext_hits}\n'
            f'vllm:external_prefix_cache_queries_total{{engine="0"}} {ext_q}\n'
            f'vllm:kv_block_idle_before_evict_seconds_sum{{engine="0"}} {idle_sum}\n'
            f'vllm:kv_block_idle_before_evict_seconds_count{{engine="0"}} {idle_n}\n'
            'vllm:kv_block_idle_before_evict_seconds_bucket{engine="0",le="1.0"} 3\n'
        )

    first = scraper.parse_snapshot(page(100, 400, 20.0, 10), timestamp=0.0)
    assert first.kv_tiers["external_prefix_hit_rate"] == pytest.approx(0.25)
    snap = scraper.parse_snapshot(page(190, 500, 20.5, 20), timestamp=1.0)
    # Windowed over the last interval: 90/100 hits, 0.5 s over 10 evictions.
    assert snap.kv_tiers["external_prefix_hit_rate"] == pytest.approx(0.9)
    assert snap.kv_tiers["block_idle_before_evict_s"] == pytest.approx(0.05)
    out = render_dashboard(snap, history=[], target="t", color=False)
    assert "KV lifecycle, tiers & transfer" in out and "90.0%" in out and "50 ms" in out


def test_kv_tiers_sglang_hicache_and_pd_transfer() -> None:
    sample = """
sglang:token_usage 0.6
sglang:hicache_host_used_tokens 300000
sglang:hicache_host_total_tokens 1200000
sglang:kv_transfer_speed_gb_s_sum 120.0
sglang:kv_transfer_speed_gb_s_count 10
sglang:kv_transfer_latency_ms_sum 45.0
sglang:kv_transfer_latency_ms_count 10
"""
    snap = MetricsScraper("http://localhost:30000").parse_snapshot(sample, timestamp=0.0)
    assert snap.kv_tiers["host_tier_usage"] == pytest.approx(0.25)
    assert snap.kv_tiers["kv_transfer_gb_s"] == pytest.approx(12.0)
    assert snap.kv_tiers["kv_transfer_latency_ms"] == pytest.approx(4.5)
    assert snap.to_dict()["kv_tiers"]["host_tier_usage"] == 0.25


def test_no_tier_section_when_metrics_absent() -> None:
    snap = MetricsScraper("http://localhost:8000").parse_snapshot("vllm:kv_cache_usage_perc 0.3\n", timestamp=0.0)
    assert snap.kv_tiers == {}
    assert "KV tiers" not in render_dashboard(snap, history=[], target="t", color=False)


def test_kvscope_proxy_live_interception() -> None:
    received_bodies: list[dict] = []

    class MockUpstreamHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received_bodies.append(json.loads(raw.decode("utf-8")))
            reply = json.dumps({"id": "cmpl-mock", "choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockUpstreamHandler)
    up_port = upstream.server_address[1]
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    log_buf = io.StringIO()
    proxy = create_proxy_server(
        listen="127.0.0.1:0",
        upstream=f"http://127.0.0.1:{up_port}",
        ring_size=16,
        log_stream=log_buf,
    )
    proxy_port = proxy.server_address[1]
    proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    proxy_thread.start()

    try:
        payload_1 = {
            "model": "llama-3.3-70b",
            "messages": [
                {
                    "role": "system",
                    "content": "You are an SRE assistant. Current time: 2026-12-03T09:00:01Z. Follow runbooks strictly.",
                },
                {"role": "user", "content": "Check GPU KV cache."},
            ],
        }
        payload_2 = {
            "model": "llama-3.3-70b",
            "messages": [
                {
                    "role": "system",
                    "content": "You are an SRE assistant. Current time: 2026-12-03T09:00:09Z. Follow runbooks strictly.",
                },
                {"role": "user", "content": "Check GPU KV cache."},
            ],
        }

        for payload in (payload_1, payload_2):
            req = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                assert resp.status == 200
                body = json.loads(resp.read().decode("utf-8"))
                assert body["id"] == "cmpl-mock"

        assert len(received_bodies) == 2

        with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/kvscope/stats", timeout=5.0) as resp:
            assert resp.status == 200
            stats = json.loads(resp.read().decode("utf-8"))

        assert stats["chat_completions_intercepted"] == 2
        assert stats["comparisons_run"] == 1
        assert stats["culprit_counts"]["timestamp_jitter"] == 1
        assert stats["total_wasted_prefill_tokens"] > 0
        assert stats["total_wasted_ttft_ms"] > 0
        assert len(stats["recent_events"]) == 1
        ev = stats["recent_events"][0]
        assert ev["culprit_category"] == "timestamp_jitter"
        assert ev["divergence_byte_offset"] > 0
        assert ev["divergence_token_offset"] > 0
        assert "timestamp_jitter" in log_buf.getvalue()
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


# --- Discovery, error messages and the interactive loop ---


class _MetricsHandler(http.server.BaseHTTPRequestHandler):
    body = "vllm:kv_cache_usage_perc 0.5\n"
    status = 200

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(self.status)
        self.end_headers()
        self.wfile.write(self.body.encode())

    def log_message(self, *args: object) -> None:
        pass


def _serve(body: str, status: int = 200) -> http.server.HTTPServer:
    handler = type("H", (_MetricsHandler,), {"body": body, "status": status})
    srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_discover_server_skips_non_engine_endpoints() -> None:
    other = _serve("process_cpu_seconds_total 1.0\n")
    engine = _serve("vllm:num_requests_running 1\n")
    try:
        base_other = f"http://127.0.0.1:{other.server_address[1]}"
        base_engine = f"http://127.0.0.1:{engine.server_address[1]}"
        assert discover_server([base_other, base_engine]) == base_engine
        assert discover_server([base_other]) is None
    finally:
        other.shutdown()
        engine.shutdown()


def test_errors_explain_the_likely_fix(capsys: pytest.CaptureFixture[str]) -> None:
    missing = _serve("not found", status=404)
    try:
        rc = main([f"http://127.0.0.1:{missing.server_address[1]}", "--once"])
        assert rc == 1
        assert "--enable-metrics" in capsys.readouterr().err
    finally:
        missing.shutdown()

    wrong = _serve("process_cpu_seconds_total 1.0\n")
    try:
        rc = main([f"http://127.0.0.1:{wrong.server_address[1]}", "--once"])
        assert rc == 1
        assert "right port" in capsys.readouterr().err
    finally:
        wrong.shutdown()

    srv = _serve("")
    port = srv.server_address[1]
    srv.shutdown()
    srv.server_close()
    rc = main([f"http://127.0.0.1:{port}", "--once"])
    assert rc == 1
    assert "connection refused" in capsys.readouterr().err.lower()


def test_positional_url_and_no_color_env(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    srv = _serve('vllm:kv_cache_usage_perc{engine="0"} 0.42\nvllm:num_requests_running{engine="0"} 3\n')
    monkeypatch.setenv("NO_COLOR", "1")
    try:
        rc = main([f"http://127.0.0.1:{srv.server_address[1]}", "--once"])
        out = capsys.readouterr().out
        assert rc == 0 and "42.0%" in out and "\033[" not in out
    finally:
        srv.shutdown()


def test_run_live_quits_on_q(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvscope import live

    keys = iter(["p", "?", "r", "q"])
    monkeypatch.setattr(live.KeyReader, "read", lambda self, timeout: next(keys))
    calls = {"tick": 0, "reset": 0}

    def tick() -> None:
        calls["tick"] += 1

    def reset() -> None:
        calls["reset"] += 1

    out = io.StringIO()
    monkeypatch.setattr(live.sys, "stdout", out)
    rc = live.run_live(tick, lambda w, footer: f"frame {w}\n{footer}\n", reset, interval=0.2)
    text = out.getvalue()
    assert rc == 0 and calls["tick"] >= 1 and calls["reset"] == 1
    assert text.startswith("\033[?1049h") and text.endswith("\033[?1049l")
    assert "PAUSED" in text


def test_prefix_xray_uses_server_tokenizer_with_chat_messages(capsys: pytest.CaptureFixture[str]) -> None:
    seen = []

    class Tok(http.server.BaseHTTPRequestHandler):
        def _send(self, obj: object) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(obj).encode())

        def do_GET(self) -> None:  # noqa: N802
            self._send({"data": [{"id": "qwen-test"}]})

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/detokenize":
                self._send({"prompt": "".join(chr(t) for t in body["tokens"])})
                return
            seen.append(body)
            text = json.dumps(body.get("messages") or body.get("prompt"))
            self._send({"tokens": [ord(c) for c in text], "count": len(text), "max_model_len": 4096})

        def log_message(self, *args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Tok)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        rc = main(
            [
                "prefix-xray",
                str(EXAMPLES_DIR / "prompt_a.json"),
                str(EXAMPLES_DIR / "prompt_b.json"),
                "--url",
                url,
                "--no-color",
                "--block-size",
                "8",
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0
        assert "exact, from server (qwen-test)" in out
        assert "blocks of 8 tokens" in out
        assert seen and all(b["model"] == "qwen-test" and "messages" in b for b in seen)
        assert "04:12:09Z" in out  # divergence window comes from the detokenized prompt
    finally:
        srv.shutdown()


def test_epoch_timestamp_present_on_one_side_is_timestamp_jitter() -> None:
    base = "You are a helpful assistant. " * 20
    rep = analyze_prompts([f"Current time: 1796627083.482. {base}", base])
    assert rep.culprit_category == "timestamp_jitter"
    rep2 = analyze_prompts([base + "ts=1796627083123 tail", base + "ts=1796627099456 tail"])
    assert rep2.culprit_category == "timestamp_jitter"


def test_a_mistyped_command_gets_a_suggestion_not_a_url_lookup(capsys):
    from kvscope.cli import _did_you_mean, main

    assert _did_you_mean("tuen") == "tune"
    assert _did_you_mean("hedroom") == "headroom"
    for target in ("gpu-box:8000", "http://x", "localhost", "10.0.0.2", "--once"):
        assert _did_you_mean(target) is None
    assert main(["exportr"]) == 2
    assert "kvscope exporter" in capsys.readouterr().err


def test_demo_calibrations_ship_and_predict(capsys):
    from kvscope.cli import _demo_calibrations, main

    files = _demo_calibrations()
    assert len(files) == 3 and all(Path(f).is_file() for f in files)
    assert main(["twin", "predict", "--demo", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["predictions"]
    assert rows and rows[0]["capacity"] > 0
    with pytest.raises(SystemExit):
        main(["twin", "predict"])
