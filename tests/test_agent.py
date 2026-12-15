import pytest
from fake_engine import FakeEngine, start_fake

from kvscope.agent import SessionSpec, SurgeReport, Window, format_surge, judge, run_surge_test


def _w(att, hit, p90=0.2, turns=50):
    return Window(0, 10, turns, 5.0, att, 0.1, p90, hit, 0.5, 0.0)


def _rep(before, after, timeline=()):
    r = SurgeReport("u", "m", {}, [{"session_rate": 1.0, "duration": 1}, {"session_rate": 3.0, "duration": 1}],
                    slo_ttft=1.0, slo_tpot=0.1)  # fmt: skip
    r.before, r.after, r.timeline = before, after, list(timeline)
    return r


def test_trapped_when_the_hit_rate_stays_down_at_the_same_load():
    r = _rep(_w(0.98, 0.9), _w(0.6, 0.3, p90=3.0))
    judge(r, surge_end=180)
    assert r.verdict == "trapped"
    assert any("prefix cache hit rate 90% before, 30% after" in x for x in r.reasons)
    assert "TRAPPED" in format_surge(r)


def test_recovered_reports_when():
    tl = [Window(t, t + 10, 30, 3, att, 0.1, 0.2, 0.9, 0.5, 0) for t, att in [(170, 0.5), (190, 0.6), (200, 0.95)]]
    r = _rep(_w(0.98, 0.9), _w(0.97, 0.88), tl)
    judge(r, surge_end=180)
    assert r.verdict == "recovered" and r.recovered_after == pytest.approx(20)


def test_inconclusive_when_already_failing_before_the_surge():
    r = _rep(_w(0.5, 0.9), _w(0.5, 0.9))
    judge(r, surge_end=180)
    assert r.verdict == "inconclusive" and "lower --session-rate" in r.reasons[0]


def test_sessions_reuse_their_prefix_on_a_server_with_a_prefix_cache():
    eng = FakeEngine(cap=64, step_s=0.002, kv_blocks=100000, prefill_s_per_token=1e-5)
    srv, url = start_fake(eng)
    try:
        spec = SessionSpec(system_len=200, turn_len=40, output_len=8, turns=4, think=0.05)
        rep = run_surge_test(url, spec, session_rate=4.0, surge=2.0, durations=(3.0, 1.5, 3.0), slo_ttft=1.0,
                             slo_tpot=0.1, window_s=1.0)  # fmt: skip
    finally:
        srv.shutdown()
    assert rep.before.turns > 5 and rep.surge.turns_per_s > rep.before.turns_per_s * 0.8
    assert rep.before.hit_rate > 0.5  # the shared system prompt and earlier turns hit
    assert rep.verdict in ("recovered", "inconclusive") and rep.timeline
    assert "surge-recovery test" in format_surge(rep)


def _snap(t, hit, kv, waiting):
    from kvscope.scraper import KVMetricsSnapshot

    return KVMetricsSnapshot(t, "vllm", kv, hit, 10, waiting, 0.0)


def test_live_detector_flags_a_trap_and_not_a_brief_dip():
    from kvscope.scraper import detect_trap

    healthy = [_snap(t, 0.9, 0.7, 0) for t in range(0, 60)]
    trapped = healthy + [_snap(t, 0.15, 0.97, 12) for t in range(60, 120)]
    hint = detect_trap(trapped[-1], trapped[:-1])
    assert hint and hint["level"] == "bad" and "fell from 90% to 15%" in hint["text"]
    dip = (
        healthy + [_snap(t, 0.15, 0.97, 12) for t in range(60, 70)] + [_snap(t, 0.9, 0.97, 12) for t in range(70, 100)]
    )
    assert detect_trap(dip[-1], dip[:-1]) is None  # recovered
    cold = healthy + [_snap(t, 0.15, 0.5, 0) for t in range(60, 120)]
    assert detect_trap(cold[-1], cold[:-1]) is None  # hit rate fell but the cache is not full: new traffic


def test_speculative_decoding_acceptance_and_its_warning():
    from kvscope.scraper import MetricsScraper

    def text(acc, draft, drafts, running):
        return (
            f"vllm:num_requests_running {running}\nvllm:num_requests_waiting 0\nvllm:kv_cache_usage_perc 0.5\n"
            f"vllm:spec_decode_num_accepted_tokens_total {acc}\nvllm:spec_decode_num_draft_tokens_total {draft}\n"
            f"vllm:spec_decode_num_drafts_total {drafts}\n"
        )

    s = MetricsScraper()
    s.parse_snapshot(text(0, 0, 0, 64), timestamp=0)
    snap = s.parse_snapshot(text(300, 1000, 250, 64), timestamp=1)
    assert snap.kv_tiers["spec_acceptance"] == pytest.approx(0.3)
    assert snap.kv_tiers["spec_tokens_per_step"] == pytest.approx(2.2)
    assert any("Speculative decoding accepts only 30%" in h["text"] for h in snap.hints)
    small = MetricsScraper()
    small.parse_snapshot(text(0, 0, 0, 4), timestamp=0)
    assert not any("Speculative" in h["text"] for h in small.parse_snapshot(text(300, 1000, 250, 4), 1).hints)


def test_exporter_serves_derived_metrics():
    import urllib.request

    from kvscope.exporter import Exporter, serve

    eng = FakeEngine(cap=4)
    srv, url = start_fake(eng)
    ex = Exporter(url, interval=0.05)
    out = serve(ex, "127.0.0.1", 0)
    try:
        import time

        time.sleep(0.3)
        body = urllib.request.urlopen(f"http://127.0.0.1:{out.server_address[1]}/metrics", timeout=5).read().decode()
    finally:
        ex.stop.set()
        out.shutdown()
        srv.shutdown()
    assert "kvscope_up 1" in body and "kvscope_trap 0" in body
    assert 'kvscope_status{status="IDLE"} 1' in body and "kvscope_kv_cache_usage" in body


def test_exporter_serves_the_live_page_and_its_state():
    import json
    import time
    import urllib.request

    from kvscope.exporter import Exporter, serve

    eng = FakeEngine(cap=4)
    srv, url = start_fake(eng)
    ex = Exporter(url, interval=0.05)
    out = serve(ex, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{out.server_address[1]}"
    try:
        time.sleep(0.3)
        page = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        state = json.loads(urllib.request.urlopen(base + "/api/state", timeout=5).read())
    finally:
        ex.stop.set()
        out.shutdown()
        srv.shutdown()
    assert "<title>kvscope live</title>" in page and "api/state" in page
    assert state["up"] is True and state["twin"] is False and state["headroom"] is None
    assert state["snapshot"]["status"] == "IDLE"
    assert len(state["history"]) >= 2 and "kv" in state["history"][-1]


def test_control_run_separates_a_trap_from_an_overload():
    from kvscope.agent import judge_with_control

    def rep(verdict):
        r = SurgeReport("u", "m", {}, [], 2.0, 0.1, verdict=verdict, reasons=["x", "y"])
        return r

    r = rep("trapped")
    judge_with_control(r, rep("recovered"))
    assert r.verdict == "trapped" and r.control is not None
    r = rep("trapped")
    judge_with_control(r, rep("trapped"))
    assert r.verdict == "overloaded" and "lower --session-rate" in r.reasons[-1]
    r = rep("recovered")
    judge_with_control(r, rep("inconclusive"))
    assert r.verdict == "inconclusive"
