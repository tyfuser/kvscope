"""Tests for kvscope tune: statistics, attribution rules, and an end-to-end run against a fake engine."""

from __future__ import annotations

import io
import json
import math
import random
import time
from contextlib import redirect_stderr, redirect_stdout

import pytest
from fake_engine import FakeEngine, start_fake

from kvscope.cli import main
from kvscope.tune import (
    ProbeLevel,
    RateLevel,
    RequestResult,
    SchedSummary,
    TuneConfig,
    TuneReport,
    Workload,
    analyze,
    batch_means_ci,
    bootstrap_ci,
    format_report,
    load_dataset,
    percentile,
    run_tune,
    t_quantile,
)

# ----------------------------------------------------------------------------- fake engine


@pytest.fixture
def fake_engine():
    engine = FakeEngine()
    srv, url = start_fake(engine)
    yield engine, url
    srv.shutdown()


# ----------------------------------------------------------------------------- statistics


def test_percentile_nearest_rank():
    vals = list(range(1, 101))
    assert percentile(vals, 0.5) == 50
    assert percentile(vals, 0.99) == 99
    assert percentile([], 0.9) == 0.0


def test_bootstrap_ci_brackets_mean_and_shrinks_with_n():
    small = [True] * 8 + [False] * 2
    big = small * 30
    lo_s, hi_s = bootstrap_ci(small)
    lo_b, hi_b = bootstrap_ci(big)
    assert lo_s <= 0.8 <= hi_s and lo_b <= 0.8 <= hi_b
    assert (hi_b - lo_b) < (hi_s - lo_s)


def test_tpot_excludes_first_token():
    r = RequestResult(ok=True, ttft=0.5, latency=1.5, output_tokens=11)
    assert r.tpot == pytest.approx(0.1)


def test_workload_lognormal_is_clipped_and_prompts_are_unique():
    w = Workload(400, 100, "lognormal", seed=1)
    rng = random.Random(0)
    samples = [w.sample(rng) for _ in range(300)]
    outs = [n for _, n in samples]
    assert min(outs) >= 25 and max(outs) <= 400
    assert len({p.split(" ", 4)[:4].__str__() for p, _ in samples}) == 300  # no shared prefix head


def test_load_dataset_formats(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(
        '{"prompt": "hello", "max_tokens": 7}\n'
        '{"conversations": [{"from": "human", "value": "q?"}, {"from": "gpt", "value": "' + "a" * 400 + '"}]}\n'
        "not json\n"
    )
    assert load_dataset(str(p), 64) == [("hello", 7), ("q?", 100)]


# ----------------------------------------------------------------------------- attribution


def _rate(rate, attain, sched, ttft_ok=1.0, tpot_ok=1.0, inflight=4.0):
    return RateLevel(
        rate=rate, duration_s=10, arrivals=100, completed=100, errors=0, dropped=0,
        attainment=attain, attainment_ci=(attain - 0.05, attain + 0.05), goodput=rate * attain,
        output_tok_per_s=rate * 100, ttft_p50=0.1, ttft_p90=0.2, ttft_p99=0.3, tpot_p50=0.02,
        tpot_p90=0.03, tpot_p99=0.04, e2e_p50=1, e2e_p99=2, ttft_ok=ttft_ok, tpot_ok=tpot_ok,
        client_inflight=inflight, sched=sched,
    )  # fmt: skip


def _report(sweep, engine="vllm", probe=()):
    r = TuneReport(target="x", model="m", engine=engine, server_version="", workload="w", config=TuneConfig())
    r.sweep = list(sweep)
    r.probe = list(probe)
    r.peak_req_per_s = 10.0
    analyze(r)
    return r


def test_attribution_kv_memory_from_preemptions():
    ok = SchedSummary(samples=10, mean_running=20, max_running=24, mean_kv=0.6, max_kv=0.7)
    bad = SchedSummary(samples=10, mean_running=30, max_running=32, mean_kv=0.97, max_kv=1.0, preemptions=12)
    r = _report([_rate(4, 0.98, ok), _rate(6, 0.6, bad, ttft_ok=0.6)])
    assert r.max_sustainable_rate == 4
    assert r.bottleneck == "kv_memory"
    assert any("--gpu-memory-utilization" in a for a in r.actions)


def test_attribution_kv_admission_without_preemption_sglang_flags():
    bad = SchedSummary(samples=10, mean_running=30, max_running=30, mean_waiting=8, max_waiting=12,
                       frac_waiting=0.9, mean_kv=0.92, max_kv=0.95)  # fmt: skip
    r = _report([_rate(2, 0.95, SchedSummary(samples=5)), _rate(3, 0.4, bad, ttft_ok=0.4)], engine="sglang")
    assert r.bottleneck == "kv_memory"
    assert any("--mem-fraction-static" in a for a in r.actions)


def test_attribution_batch_limit():
    bad = SchedSummary(samples=10, mean_running=64, max_running=64, mean_waiting=20, max_waiting=40,
                       frac_waiting=0.8, mean_kv=0.35, max_kv=0.4)  # fmt: skip
    r = _report([_rate(5, 0.95, SchedSummary(samples=5, max_running=50)), _rate(8, 0.3, bad, ttft_ok=0.3)])
    assert r.bottleneck == "batch_limit"
    assert any("--max-num-seqs above 64" in a for a in r.actions)


def test_attribution_decode_compute_when_only_tpot_fails():
    bad = SchedSummary(samples=10, mean_running=40, max_running=48, mean_kv=0.5, max_kv=0.6)
    r = _report([_rate(5, 0.95, SchedSummary(samples=5)), _rate(8, 0.5, bad, ttft_ok=0.99, tpot_ok=0.5)])
    assert r.bottleneck == "decode_compute"


def test_attribution_prefill_compute_when_ttft_fails_without_queue():
    bad = SchedSummary(samples=10, mean_running=10, max_running=12, mean_kv=0.3, max_kv=0.4)
    r = _report([_rate(1, 0.95, SchedSummary(samples=5)), _rate(2, 0.5, bad, ttft_ok=0.5)])
    assert r.bottleneck == "prefill_compute"
    assert any("--max-num-batched-tokens" in a for a in r.actions)


def test_all_rates_pass_means_not_reached_and_littles_law_check():
    s = SchedSummary(samples=10, mean_running=4, max_running=5)
    r = _report([_rate(1, 0.99, s, inflight=4.2), _rate(2, 0.97, s, inflight=4.0)])
    assert r.bottleneck == "none"
    assert r.max_sustainable_rate == 2
    assert any("consistent" in c for c in r.checks)


def test_growing_queue_is_not_sustainable_even_if_slo_met():
    ok = SchedSummary(samples=10, mean_running=8, max_running=8, mean_waiting=1, frac_waiting=0.3)
    growing = SchedSummary(samples=10, mean_running=8, max_running=8, mean_waiting=20, max_waiting=40,
                           frac_waiting=1.0, mean_kv=0.01, max_kv=0.02, queue_growth=35)  # fmt: skip
    unstable = _rate(9, 0.95, growing)
    unstable.stable, unstable.ttft_trend = False, 6.0
    r = _report([_rate(8, 0.99, ok), unstable])
    assert r.max_sustainable_rate == 8
    assert r.bottleneck == "batch_limit"
    assert any("not steady state" in f for f in r.findings)
    assert any("1.0%" in f for f in r.findings)  # small KV shown with a decimal
    assert "queue growing" in format_report(r, color=False)


def test_trend_is_growth_over_window():
    from kvscope.tune import _trend

    assert _trend([0, 1, 2, 3, 4], [0, 2, 4, 6, 8]) == pytest.approx(8)
    assert _trend([0, 1, 2, 3], [5, 5, 5, 5]) == 0


def test_littles_law_mismatch_is_flagged():
    s = SchedSummary(samples=10, mean_running=30, max_running=31)
    r = _report([_rate(1, 0.99, s, inflight=4.0)])
    assert any("MISMATCH" in c for c in r.checks)


def test_best_concurrency_from_probe():
    def p(c, rps, ttft):
        return ProbeLevel(concurrency=c, requests=10, errors=0, req_per_s=rps, output_tok_per_s=rps * 100,
                          ttft_p50=ttft, tpot_p50=0.02)  # fmt: skip

    r = _report([], probe=[p(1, 1, 0.1), p(2, 2, 0.2), p(4, 3.5, 0.5), p(8, 3.6, 3.0)])
    assert r.best_concurrency == 4


# ----------------------------------------------------------------------------- end to end


def _quick_cfg():
    return TuneConfig(
        slo_ttft=0.2, slo_tpot=0.05, duration=1.5, adaptive=False, warmup=0.3, max_concurrency=16, bisect_steps=1
    )


def test_run_tune_end_to_end_finds_batch_cap(fake_engine):
    engine, url = fake_engine
    report = run_tune(url, Workload(32, 8), _quick_cfg())
    assert report.engine == "vllm"
    assert report.server_version == "0.0-fake"
    # cap 4 x (8 tokens x 10ms) -> ~50 req/s peak; the probe must see the plateau
    assert 25 < report.peak_req_per_s < 70
    assert max(p.sched.max_running for p in report.probe) == engine.cap
    assert report.max_sustainable_rate is not None
    assert report.bottleneck == "batch_limit", report.findings
    assert any("--max-num-seqs" in a for a in report.actions)
    assert report.mean_prompt_tokens == 28 and report.mean_output_tokens == 8
    text = format_report(report, color=False)
    assert "measured by the server: 28 prompt / 8 output" in text  # 4 random numbers + 24 words
    assert "Goodput sweep" in text and "max sustainable" in text


def test_open_loop_latency_counts_queueing(fake_engine):
    """Overload must show up as TTFT growth (open loop), not be hidden by a slowed client."""
    _engine, url = fake_engine
    report = run_tune(url, Workload(32, 8), _quick_cfg(), rates=[10, 120])
    levels = sorted(report.sweep, key=lambda r: r.rate)
    low, high = levels[0], levels[-1]  # bisection may add a rate in between
    assert high.ttft_p90 > 5 * low.ttft_p90
    assert high.sched.frac_waiting > 0.2


def test_sweep_extends_until_a_rate_fails(fake_engine):
    """If every given rate passes, tune keeps raising the rate (x1.3) to find the limit."""
    _engine, url = fake_engine
    cfg = _quick_cfg()
    cfg.bisect_steps = 0
    report = run_tune(url, Workload(32, 8), cfg, rates=[20])
    rates = sorted(r.rate for r in report.sweep)
    assert rates[:2] == [20, 26]
    assert len(rates) <= 1 + cfg.max_extensions
    assert report.bottleneck != "none" or len(rates) == 1 + cfg.max_extensions


def test_requests_from_several_processes_measure_the_same_server(fake_engine):
    """client_procs > 1 sends from a process pool; nothing is lost and the verdicts match."""
    _engine, url = fake_engine
    one, many = _quick_cfg(), _quick_cfg()
    many.client_procs = 3
    a = run_tune(url, Workload(32, 8), one, rates=[10, 120])
    b = run_tune(url, Workload(32, 8), many, rates=[10, 120])
    la, lb = sorted(a.sweep, key=lambda r: r.rate), sorted(b.sweep, key=lambda r: r.rate)
    assert [r.rate for r in la] == [r.rate for r in lb]
    for x, y in zip(la, lb):
        assert y.completed > 0 and y.errors == 0
        assert y.completed == y.arrivals  # every request sent from the pool came back
        assert (x.attainment >= 0.9) == (y.attainment >= 0.9)
    assert lb[0].ttft_p90 < 0.2 and lb[-1].ttft_p90 > 5 * lb[0].ttft_p90  # queueing still timed from arrival
    assert b.mean_output_tokens == 8 and b.mean_prompt_tokens == 28


def test_ignore_eos_fallback(fake_engine):
    engine, url = fake_engine
    engine.reject_ignore_eos = True
    report = run_tune(url, Workload(32, 4), _quick_cfg(), rates=[5])
    assert report.sweep[0].completed > 0 and report.sweep[0].errors == 0


def test_cli_tune_json_and_out(fake_engine, tmp_path):
    _engine, url = fake_engine
    out = tmp_path / "r.json"
    buf, err = io.StringIO(), io.StringIO()
    with redirect_stdout(buf), redirect_stderr(err):
        code = main(["tune", url, "--rates", "5,20", "--duration", "1", "--warmup", "0.2",
                     "--input-len", "32", "--output-len", "4", "--json", "--out", str(out)])  # fmt: skip
    assert code == 0
    data = json.loads(buf.getvalue())
    assert data == json.loads(out.read_text())
    assert [lv["rate"] for lv in data["sweep"]][:2] == [5.0, 20.0]
    assert data["config"]["slo_ttft"] == 2.0
    assert "phase 2/2" in err.getvalue()


def test_cli_tune_unreachable():
    err = io.StringIO()
    with redirect_stderr(err):
        code = main(["tune", "http://127.0.0.1:9", "--rates", "1"])
    assert code == 1
    assert "could not list models" in err.getvalue()


def test_long_prompts_queueing_is_prefill_not_batch_cap():
    """E4 on A800: 6000-token prompts, 16 output tokens, running stuck at 4 of a 1024 cap."""
    bad = SchedSummary(samples=10, mean_running=3.6, max_running=4, mean_waiting=4, max_waiting=8,
                       frac_waiting=0.32, mean_kv=0.001, max_kv=0.002)  # fmt: skip
    r = TuneReport(target="x", model="m", engine="vllm", server_version="", workload="w", config=TuneConfig())
    r.sweep = [_rate(8, 0.98, SchedSummary(samples=5, max_running=4)), _rate(9.6, 0.87, bad, ttft_ok=0.87)]
    r.mean_prompt_tokens, r.mean_output_tokens = 6031, 16
    analyze(r)
    assert r.bottleneck == "prefill_compute"
    assert any("--max-num-batched-tokens" in a for a in r.actions)
    assert not any("--max-num-seqs" in a for a in r.actions)


def test_littles_law_small_absolute_gap_is_consistent():
    s = SchedSummary(samples=10, mean_running=1.0, max_running=2, mean_waiting=0.2)
    r = _report([_rate(8, 0.99, s, inflight=1.9)])
    assert any("consistent" in c for c in r.checks)


def test_fd_limit_is_raised():
    resource = pytest.importorskip("resource")
    from kvscope.tune import _raise_fd_limit

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
        _raise_fd_limit(4096)
        new_soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        assert new_soft == (4096 if hard == resource.RLIM_INFINITY else min(4096, hard))
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_pass_above_a_failure_does_not_count_as_capacity():
    """SGLang on A800: 68.75 req/s failed (45%) but 80.88 passed (98%). Capacity must be 56.62."""
    s = SchedSummary(samples=5, mean_running=50, max_running=80)
    sweep = [_rate(40.44, 1.0, s), _rate(56.62, 1.0, s), _rate(68.75, 0.45, s, ttft_ok=0.45),
             _rate(80.88, 0.98, s), _rate(83.91, 0.37, s, ttft_ok=0.37)]  # fmt: skip
    r = _report(sweep)
    assert r.max_sustainable_rate == 56.62
    assert any(c.startswith("Non-monotonic: 68.75 req/s failed but 80.88 passed") for c in r.checks)
    assert any("At 68.75 req/s" in f for f in r.findings)


# ----------------------------------------------------------------------------- adaptive windows


def test_batch_means_ci_widens_for_correlated_outcomes():
    # 40 requests, 10 per block. Independent misses vs. misses all in one block (one bad batch).
    times = [i * 0.1 for i in range(40)]
    spread = [i % 10 != 0 for i in range(40)]  # one miss per block
    clumped = [not (10 <= i < 14) for i in range(40)]  # four misses, all in block 1
    m1, lo1, hi1, k1 = batch_means_ci(times, spread, block=1.0)
    m2, lo2, hi2, k2 = batch_means_ci(times, clumped, block=1.0)
    assert k1 == k2 == 4 and m1 == m2 == 0.9
    assert hi1 - lo1 < 1e-9  # every block 90%: no between-block spread
    assert hi2 - lo2 > 0.3  # same mean, but the misses came together: much less certain
    assert batch_means_ci(times, [True] * 40, 1.0)[1:3] == (1.0, 1.0)
    assert batch_means_ci([0.0, 0.5], [True, False], 1.0) == (0.5, 0.0, 1.0, 1)  # one block: no interval
    assert batch_means_ci([], [], 1.0) == (0.0, 0.0, 0.0, 0)


def test_t_quantile_is_conservative_and_monotone():
    assert t_quantile(2) == 4.30 and t_quantile(12) == 2.23  # 12 rounds down to the 10 row
    assert t_quantile(100) == 1.96 and t_quantile(100, 0.99) == 2.576
    assert t_quantile(0) == math.inf
    vals = [t_quantile(k, 0.99) for k in range(1, 40)]
    assert vals == sorted(vals, reverse=True)


def _adaptive_cfg():
    return TuneConfig(
        slo_ttft=0.2,
        slo_tpot=0.05,
        warmup=0.3,
        min_duration=1.5,
        max_duration=8.0,
        max_concurrency=16,
        bisect_steps=0,
        confirm_requests=0,  # window-length logic on its own; the arrivals floor is tested below
    )


def test_adaptive_windows_stop_early_when_the_answer_is_clear(fake_engine):
    """Far below capacity passes and far above fails, each well before the max window."""
    _engine, url = fake_engine  # capacity ~50 req/s
    t0 = time.perf_counter()
    report = run_tune(url, Workload(32, 8), _adaptive_cfg(), rates=[10, 90])
    low, high = sorted(report.sweep, key=lambda r: r.rate)
    assert low.decided == "pass" and low.confirmation  # the reported rate was re-run with a long window
    assert 4.5 <= low.duration_s < 8.0, low.duration_s  # 3 x min_duration minimum
    assert high.decided == "fail" and high.duration_s < 6.0, (high.decided, high.duration_s)
    assert low.warmup_s >= 0.3
    assert report.max_sustainable_rate == 10
    assert time.perf_counter() - t0 < 45  # includes draining the overloaded rate
    text = format_report(report, color=False)
    assert "window" in text and "99% interval" in text and "long confirmation run" in text
    d = report.to_dict()["sweep"][0]
    assert d["decided"] == "pass" and "warmup_s" in d


def test_re_measuring_a_rate_never_resends_the_same_prompts(fake_engine):
    """A confirmation run repeats a rate; identical prompts would hit the prefix cache."""
    _engine, url = fake_engine
    from kvscope.tune import stream_completion

    seen = []

    def recording_send(base, model, prompt, max_tokens, **kw):
        seen.append(prompt)
        return stream_completion(base, model, prompt, max_tokens, **kw)

    report = run_tune(url, Workload(32, 8), _adaptive_cfg(), rates=[10], send=recording_send)
    assert any(lv.confirmation for lv in report.sweep)
    assert len(seen) == len(set(seen)), f"{len(seen) - len(set(seen))} prompts sent twice"


def test_cli_tune_defaults_to_adaptive():
    from kvscope import cli, tune

    seen = {}
    real = tune.run_tune

    def fake_run_tune(url, workload, config, **kw):
        seen["cfg"] = config
        raise SystemExit(0)

    tune.run_tune = fake_run_tune
    try:
        for argv, adaptive in ((["tune", "http://x"], True), (["tune", "http://x", "--duration", "20"], False)):
            with pytest.raises(SystemExit):
                cli.main(argv)
            assert seen["cfg"].adaptive is adaptive
    finally:
        tune.run_tune = real


def test_failed_confirmation_is_followed_by_long_window_bisection(fake_engine, monkeypatch):
    """A bistable server: short windows pass up to 6 req/s, long windows only up to 5.

    The grid passes 4 and 5.8 and fails 7; confirming 5.8 fails. Before the fix tune
    reported 4 (the next lower pass) with a 45% gap to the first failure. Now it bisects
    4-5.8 with long windows and lands within the bisection resolution of the real cliff.
    """
    _engine, url = fake_engine
    import kvscope.tune as tune_mod

    def fake_level(client, workload, rate, duration, warmup, slo_ttft, slo_tpot, timeline, seed=0, **kw):
        ad = kw.get("adaptive")
        long_run = ad is not None and ad.min_duration >= 4.0
        ok = rate <= (5.0 if long_run else 6.0)
        att = 0.97 if ok else 0.4
        lv = _rate(rate, att, SchedSummary(), ttft_ok=att, tpot_ok=att)
        lv.decided = "pass" if ok else "fail"
        return lv

    monkeypatch.setattr(tune_mod, "open_loop_level", fake_level)
    cfg = TuneConfig(slo_ttft=0.2, slo_tpot=0.05, warmup=0.3, min_duration=1.5, max_duration=8.0, bisect_steps=3)
    report = run_tune(url, Workload(32, 8), cfg, rates=[4.0, 5.8, 7.0])
    rates = [round(lv.rate, 3) for lv in report.sweep]
    assert 4.9 in rates  # the first long-window midpoint of 4-5.8
    assert 4.6 <= report.max_sustainable_rate <= 5.0, (report.max_sustainable_rate, rates)
    assert all(lv.confirmation for lv in report.sweep if 4.0 < lv.rate < 5.8)


def test_passing_confirmation_adds_no_extra_runs(fake_engine, monkeypatch):
    _engine, url = fake_engine
    import kvscope.tune as tune_mod

    calls = []

    def fake_level(client, workload, rate, duration, warmup, slo_ttft, slo_tpot, timeline, seed=0, **kw):
        calls.append(rate)
        ok = rate <= 5.0
        att = 0.97 if ok else 0.4
        lv = _rate(rate, att, SchedSummary(), ttft_ok=att, tpot_ok=att)
        lv.decided = "pass" if ok else "fail"
        return lv

    monkeypatch.setattr(tune_mod, "open_loop_level", fake_level)
    cfg = TuneConfig(slo_ttft=0.2, slo_tpot=0.05, warmup=0.3, min_duration=1.5, max_duration=8.0, bisect_steps=0)
    report = run_tune(url, Workload(32, 8), cfg, rates=[4.0, 5.0, 7.0])
    assert calls == [4.0, 5.0, 7.0, 5.0]  # the grid, then one confirmation of 5.0
    assert report.max_sustainable_rate == 5.0


def test_open_loop_level_ends_on_the_wall_clock_when_the_client_falls_behind():
    """A client that cannot issue arrivals on schedule must not stretch a level forever.

    Arrivals are in schedule time, so a main thread that issues them slower than the rate
    used to advance schedule time far slower than real time (seen with 2 API servers at
    ~150 req/s: one level ran for hours). The level is capped on the wall clock and says
    how many requests went out late.
    """
    from kvscope.tune import Adaptive, MetricsTimeline, open_loop_level

    class SlowWorkload(Workload):
        def sample(self, rng):
            time.sleep(0.05)  # the main thread manages ~20 arrivals/s
            return ("x", 8)

    flip = random.Random(0)

    def client(prompt, max_tokens, t0=None):  # ~90% meet the SLO: never decided early
        ok = flip.random() < 0.9
        return RequestResult(ok=True, ttft=0.01 if ok else 5.0, latency=0.02 if ok else 5.0, output_tokens=8)

    t = time.perf_counter()
    lv = open_loop_level(
        client,
        SlowWorkload(8, 8),
        400.0,
        3.0,
        0.0,
        0.5,
        0.05,
        MetricsTimeline(None),
        adaptive=Adaptive(min_duration=2.0, max_duration=3.0),
        target=0.9,
    )
    took = time.perf_counter() - t
    assert took < 25.0  # uncapped, 400 req/s x ~3 s at 20 arrivals/s is a minute or more
    assert lv.client_late > 0.5


def test_a_verdict_ends_the_level_even_when_the_client_is_behind_schedule():
    """Behind schedule, the end time used to be set to real time, ahead of every arrival,
    so a 'fail' verdict kept the level sending (one ran for over an hour)."""
    from kvscope.tune import Adaptive, MetricsTimeline, open_loop_level

    class SlowWorkload(Workload):
        def sample(self, rng):
            time.sleep(0.01)  # ~100 arrivals/s against a 200 req/s schedule
            return ("x", 8)

    def client(prompt, max_tokens, t0=None):
        return RequestResult(ok=True, ttft=0.6, latency=0.6, output_tokens=8)  # misses the TTFT SLO

    t = time.perf_counter()
    lv = open_loop_level(
        client,
        SlowWorkload(8, 8),
        200.0,
        30.0,
        0.0,
        0.5,
        0.05,
        MetricsTimeline(None),
        adaptive=Adaptive(min_duration=1.0, max_duration=30.0, min_block=0.3),
        target=0.9,
    )
    assert lv.decided == "fail"
    assert time.perf_counter() - t < 15.0


def test_bursty_arrivals_keep_the_rate_and_raise_the_cv():
    rng = random.Random(3)
    for cv in (1.0, 3.0):
        w = Workload(32, 8, burstiness=cv)
        gaps = [w.gap(rng, 10.0) for _ in range(40000)]
        mean = sum(gaps) / len(gaps)
        sd = math.sqrt(sum((g - mean) ** 2 for g in gaps) / len(gaps))
        assert mean == pytest.approx(0.1, rel=0.05)
        assert sd / mean == pytest.approx(cv, rel=0.08)
    assert "bursty arrivals (CV 3)" in Workload(32, 8, burstiness=3).describe()
    with pytest.raises(ValueError):
        Workload(32, 8, burstiness=0)


def test_trace_replay_formats_rate_scaling_and_shared_prefixes(tmp_path):
    import os
    import random

    from kvscope.tune import Workload, trace_prompt

    mc = tmp_path / "mooncake.jsonl"
    mc.write_text(
        "\n".join(
            json.dumps({"timestamp": 1000 * i, "input_length": 600, "output_length": 20, "hash_ids": [7, 100 + i]})
            for i in range(10)
        )
    )
    w = Workload(trace=str(mc))
    assert w.trace_rate == pytest.approx(1.0) and "prefix hashes" in w.describe()
    rng = random.Random(0)
    assert w.gap(rng, 4.0) == pytest.approx(0.25)  # 1 s apart in the trace, replayed at 4 req/s
    a, b = trace_prompt(w.trace[0], rng).split(), trace_prompt(w.trace[1], rng).split()
    assert len(a) == 600 and len(os.path.commonprefix([a, b])) == 512  # block 7 is shared, block 100+i is not
    prompt, n_out = w.sample(rng)
    assert n_out == 20 and len(prompt.split()) == 600

    bg = tmp_path / "burstgpt.csv"
    bg.write_text("Timestamp,Model,Request tokens,Response tokens\n0,m,100,0\n1,m,100,10\n3,m,200,30\n")
    w = Workload(trace=str(bg))
    assert len(w.trace) == 2 and w.output_len == 20  # the failed row (0 response tokens) is skipped


def test_power_sampler_window_mean():
    from kvscope.power import PowerSampler

    p = PowerSampler(read=lambda gpus: 300.0)
    p.samples = [(10.0, 200.0), (11.0, 300.0), (12.0, 400.0), (20.0, 900.0)]
    assert p.mean_watts(10.5, 12.5) == pytest.approx(350.0)
    assert p.mean_watts(13, 14) is None and p.available()


def test_confirmation_window_counts_arrivals_when_asked():
    from kvscope.tune import TuneConfig, confirm_window

    assert TuneConfig().confirm_requests == 150  # default since docs/validation/window (H1, H3 hold)
    cfg = TuneConfig(confirm_requests=0)
    assert confirm_window(2.0, 3.3, cfg) == 30.0  # three minimum windows
    assert confirm_window(2.0, 8.0, cfg) == 48.0  # six request lifetimes
    on = TuneConfig(confirm_requests=150)
    assert confirm_window(2.2, 3.3, on) == 150 / 2.2  # a KV-bound, low-rate server: about 68 s
    assert confirm_window(50.0, 0.5, on) == 30.0  # a fast server: unchanged
    assert confirm_window(1.0, 3.0, on) == 90.0  # never past max_duration


def test_server_requests_bypass_system_proxies(monkeypatch):
    """A proxy set on the laptop must not sit between kvscope and the server it measures."""
    import http.server
    import threading

    import pytest

    from kvscope import net

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"m"}]}')

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # nothing listens: a proxied request fails
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.delenv("KVSCOPE_USE_PROXY", raising=False)
    url = f"http://127.0.0.1:{srv.server_port}/v1/models"
    try:
        import urllib.request

        with pytest.raises(OSError):  # plain urllib goes to the dead proxy: the test is meaningful
            urllib.request.build_opener().open(url, timeout=5)  # a fresh opener reads the env now
        with net.urlopen(url, timeout=5) as r:
            assert b'"m"' in r.read()
    finally:
        srv.shutdown()


def test_connection_errors_carry_a_hint():
    import pytest

    from kvscope.tune import fetch_model

    with pytest.raises(ConnectionError, match="hint: nothing listens"):
        fetch_model("http://127.0.0.1:9")
