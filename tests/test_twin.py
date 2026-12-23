import dataclasses
import json

import pytest

import kvscope.twin as twin_mod
from kvscope.tune import Workload
from kvscope.twin import (
    ArrivalSample,
    Calibration,
    DecodePoint,
    EngineSpec,
    FrontendSample,
    MixedPoint,
    TwinModel,
    _fit_frontend,
    simulate,
)


def _cal(**over) -> Calibration:
    """A small synthetic calibration: 10 ms decode steps rising with batch, 20 us per
    prefill token, no front-end costs unless given."""
    cal = Calibration(target="http://x", model="m", engine="vllm", kv_tokens=1e6)
    cal.decode = [DecodePoint(b, 40.0, 128, 0.010 + 0.00002 * b, b) for b in (1, 2, 4, 8, 16, 32, 64)]
    cal.mixed = [
        MixedPoint(16, float(n), 0.0116 + 2e-5 * n, 0.0116, context=300.0) for n in (256, 1024, 2048, 4096, 8000)
    ]
    for k, v in over.items():
        setattr(cal, k, v)
    return cal


def test_frontend_fit_recovers_the_cost_of_each_kind_of_work():
    truth = {"req": 0.001, "prompt": 5e-6, "steps": 0.0015, "gen": 3e-5}
    work = [(256, 8000, 500, 512), (128, 130000, 300, 256), (64, 2000, 4000, 9000), (10, 300, 1200, 600)]
    work += [(300, 9000, 800, 700), (40, 50000, 2500, 3000)]
    samples = [
        FrontendSample(cpu=sum(truth[k] * v for k, v in zip(truth, w)), req=w[0], prompt=w[1], steps=w[2], gen=w[3])
        for w in work
    ]
    fit = _fit_frontend(samples)
    assert abs(fit["fe_req"] - 0.001) < 1e-6
    assert abs(fit["fe_gen"] - 3e-5) < 1e-8
    assert _fit_frontend(samples[:5]) == {}  # too few phases to fit four costs


def test_arrival_sample_is_recorded_but_not_charged():
    # 20 arrivals/s of 512-token prompts for 10 s, each costing its 10.24 ms prefill plus 3 ms.
    # The sample stays in the calibration, but the twin charges no stall beyond the prefill:
    # charging it made the twin under-predict short, high-rate workloads (docs/validation/confirm).
    base, arrivals, prefill = 0.0132, 200, 2e-5 * 512
    steps = (10.0 - arrivals * (prefill + 0.003)) / base
    a = ArrivalSample(32, 512.0, 0.0, arrivals, 10.0, steps, base)
    assert abs(a.cost - (prefill + 0.003)) < 1e-9
    assert TwinModel.fit(_cal(arrival=[a])).arrival_cost == 0.0


def test_decode_point_paced_by_the_api_server_is_left_out_of_the_gpu_table():
    fe = [
        FrontendSample(cpu=0.001 * r + 0.0015 * s + 1e-4 * g, req=r, prompt=r * 40, steps=s, gen=g)
        for r, s, g in [
            (16, 200, 2000),
            (64, 300, 9000),
            (128, 900, 30000),
            (32, 4000, 6000),
            (8, 700, 1000),
            (256, 500, 70000),
        ]
    ]
    cal = _cal(frontend=fe)
    cal.decode.append(DecodePoint(256, 40.0, 128, 0.040, 250))  # 1.5 ms + 100 us x 250 = 26.5 ms of API work
    m = TwinModel.fit(cal)
    assert max(b for b, _ in m.decode_table) == 64
    cal.frontend = []  # without API costs to explain it, the point stays
    assert TwinModel.fit(cal).decode_table[-1][0] == 250


def test_tokenizing_delays_the_first_token_but_does_not_stall_the_engine():
    m = TwinModel.fit(_cal())
    wl = Workload(512, 64, "fixed")
    fast = simulate(m, EngineSpec(256, 8192, None), wl, 5.0, 2.0, 0.1, 400, 0)
    slow_api = dataclasses.replace(m, fe_req=0.05)  # 50 ms of API work per request
    slow = simulate(slow_api, EngineSpec(256, 8192, None), wl, 5.0, 2.0, 0.1, 400, 0)
    assert slow.ttft_p50 > fast.ttft_p50 + 0.04
    assert abs(slow.tpot_p50 - fast.tpot_p50) < 0.1 * fast.tpot_p50
    assert slow.stable


def test_an_api_server_that_cannot_keep_up_makes_the_rate_unsustainable():
    m = dataclasses.replace(TwinModel.fit(_cal()), fe_req=0.05)  # at most 20 requests/s
    r = simulate(m, EngineSpec(256, 8192, None), Workload(64, 16, "fixed"), 25.0, 2.0, 0.1, 1500, 0)
    assert not r.stable or r.attainment < 0.5


def test_decode_tail_is_a_fit_not_the_last_two_points():
    from kvscope.twin import TwinModel

    # a straight line 2 ms + 0.02 ms/seq, with the last point 8% high (noise)
    table = [(16.0, 0.00232), (32.0, 0.00264), (64.0, 0.00328), (96.0, 0.00392), (128.0, 0.00456 * 1.08)]
    two = TwinModel(table, 0, 0, 0, 0, 1e9)
    fit = TwinModel(table, 0, 0, 0, 0, 1e9, decode_tail=(0.002, 2e-5))
    true400 = 0.002 + 2e-5 * 400
    assert abs(fit.decode(400) / true400 - 1) < 0.05
    assert two.decode(400) / true400 - 1 > 0.2  # the old rule: one noisy point, 20%+ off


def test_mixed_points_use_the_lowest_gap_per_length():
    """A delivery hiccup at a large background batch must not enter the prefill table."""
    cal = _cal()
    cal.mixed += [MixedPoint(64, 1024.0, 0.0116 + 0.2, 0.0116, context=300.0)]  # +200 ms artifact
    m = TwinModel.fit(cal)
    y = dict((round(n, -2), v) for n, v in m.prefill_table)[1000.0]
    assert y < 0.03, y


def test_cli_twin_predict_compares_configs(tmp_path, capsys):
    import json

    from kvscope.cli import main

    f = tmp_path / "cal.json"
    f.write_text(json.dumps(_cal().to_dict()))
    rc = main(["twin", "predict", str(f), str(f), "--input-len", "256", "--output-len", "32",
               "--max-num-seqs", "4,64", "--json"])  # fmt: skip
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)["predictions"]
    assert [r["max_num_seqs"] for r in rows] == [4, 64]
    assert rows[1]["capacity"] > rows[0]["capacity"] > 0  # a batch cap of 4 serves less
    assert rows[0]["low"] <= rows[0]["capacity"] <= rows[0]["high"]
    assert main(["twin", "predict", str(tmp_path / "missing.json")]) == 2


def test_warns_when_the_operating_point_nears_the_cpu_paced_batch():
    from kvscope.twin import cpu_regime_warning

    m = dataclasses.replace(TwinModel.fit(_cal()), cpu_paced_batch=64)
    wl, spec = Workload(256, 256, "fixed"), EngineSpec(1024, 8192, None)
    assert cpu_regime_warning(m, spec, wl, 1.0, 2.0, 0.1) == ""  # a few requests running
    assert "CPU pace" in cpu_regime_warning(m, spec, wl, 60.0, 2.0, 0.1)  # ~250 running
    assert cpu_regime_warning(dataclasses.replace(m, cpu_paced_batch=0), spec, wl, 60.0, 2.0, 0.1) == ""


def test_cpu_work_per_sequence_bounds_the_step_instead_of_adding_to_it():
    m = TwinModel.fit(_cal())
    wl, spec = Workload(512, 256, "fixed"), EngineSpec(1024, 8192, None)
    base = simulate(m, spec, wl, 8.0, 2.0, 0.1, 600, 0)
    tiny = simulate(dataclasses.replace(m, cpu_step_per_seq=1e-6), spec, wl, 8.0, 2.0, 0.1, 600, 0)
    assert abs(tiny.steps_per_s - base.steps_per_s) < 0.02 * base.steps_per_s  # below the GPU time: no effect
    big = simulate(dataclasses.replace(m, cpu_step_per_seq=1e-3), spec, wl, 8.0, 2.0, 0.1, 600, 0)
    assert big.steps_per_s < 0.8 * base.steps_per_s  # above it: the CPU sets the pace


def test_bursts_cost_capacity_at_the_same_mean_rate():
    m = TwinModel.fit(_cal())
    spec = EngineSpec(64, 8192, None)
    smooth = simulate(m, spec, Workload(256, 32), 40.0, 0.3, 0.05, 3000, 0)
    bursty = simulate(m, spec, Workload(256, 32, burstiness=3.0), 40.0, 0.3, 0.05, 3000, 0)
    assert bursty.ttft_p90 > smooth.ttft_p90


def test_trace_replay_uses_the_traces_gaps_and_lengths(tmp_path, capsys):
    import json

    from kvscope.cli import main
    from kvscope.twin import predict_capacity

    def trace(name, times, n_in):
        f = tmp_path / name
        f.write_text("\n".join(json.dumps({"timestamp": int(1000 * t), "input_length": n, "output_length": 32})
                               for t, n in zip(times, n_in)))  # fmt: skip
        return Workload(trace=str(f)), f

    m, spec = TwinModel.fit(_cal()), EngineSpec(64, 8192, None)
    even, _ = trace("even.jsonl", [i * 0.1 for i in range(400)], [256] * 400)
    bursts, _ = trace("bursts.jsonl", [(i // 100) * 10.0 for i in range(400)], [256] * 400)  # 100 at once
    longer, f = trace("long.jsonl", [i * 0.1 for i in range(400)], [2048] * 400)
    cap = {k: predict_capacity(m, spec, w, 0.3, 0.05, seeds=(0,), n_requests=800)
           for k, w in (("even", even), ("bursts", bursts), ("long", longer))}  # fmt: skip
    assert cap["bursts"] < 0.8 * cap["even"]  # same mean rate, burstier arrivals
    assert cap["long"] < 0.8 * cap["even"]  # the trace's own prompt lengths are used
    assert simulate(m, spec, even, 5.0, 0.3, 0.05, 300, 0).ttft_p90 > 0

    c = tmp_path / "cal.json"
    c.write_text(json.dumps(_cal().to_dict()))
    assert main(["twin", "predict", str(c), "--trace", str(f), "--json", "--experimental"]) == 0
    assert "trace long.jsonl" in json.loads(capsys.readouterr().out)["workload"]
    assert main(["twin", "predict", str(c), "--trace", str(tmp_path / "nope.jsonl"), "--experimental"]) == 2


def test_report_page_and_plan(tmp_path, capsys):
    import json

    from kvscope.cli import main
    from kvscope.report import build_report, render_html

    m = TwinModel.fit(_cal())
    data = build_report([m], "m", EngineSpec(64, 8192, None), Workload(256, 32), 0.5, 0.05)
    cap = data["capacity"]["median"]
    assert cap > 0 and data["bottleneck"] in (
        "kv_memory",
        "batch_limit",
        "throughput",
        "decode_compute",
        "prefill_compute",
        "unknown",
    )
    assert (
        len(data["heatmap"]) == 24
        and data["best_config"]["capacity"] >= max(h["capacity"] for h in data["heatmap"]) * 0.995
    )
    assert [b["cv"] for b in data["burstiness"]] == [1.0, 1.5, 2.0, 3.0]
    assert any("KV cache x2" in k["label"] for k in data["knobs"])
    page = render_html(data)
    assert page.startswith("<!DOCTYPE html>") and "</html>" in page
    assert json.loads(page.split("id='kvscope-data'>")[1].split("</script>")[0].replace("<\\/", "</")) == json.loads(
        json.dumps(data)
    )
    f = tmp_path / "cal.json"
    f.write_text(json.dumps(_cal().to_dict()))
    rc = main(["twin", "plan", str(f), "--input-len", "256", "--output-len", "32", "--slo-ttft", "0.5",
               "--slo-tpot", "0.05", "--max-num-seqs", "64", "--peak-rate", str(round(cap * 2.5, 2)),
               "--gpu-hour-cost", "2", "--json"])  # fmt: skip
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["replicas"] == 3  # 2.5x one replica's capacity, 10% headroom
    assert plan["cost_per_million_output_tokens"] > 0


def test_context_cost_by_batch_when_calibrated_at_a_large_batch(monkeypatch):
    monkeypatch.setattr(twin_mod, "CTX_DETAIL", True)  # off by default since engconfirm5

    # per context token: 1e-7 s at batch 8 and 32, 0.6e-7 at batch 128
    def pt(b, c):
        ctx = 2056 + 128 - (40 + 64)
        return DecodePoint(b, 2056.0, 256, 0.010 + 0.00002 * b + c * b * ctx, b)

    two = TwinModel.fit(_cal(context=[pt(8, 1e-7), pt(32, 1e-7)]))
    assert two.ctx_cost_table == [] and two.ctx_cost_at(128) == two.ctx_cost
    three = TwinModel.fit(_cal(context=[pt(8, 1e-7), pt(32, 1e-7), pt(128, 0.6e-7)]))
    assert [b for b, _ in three.ctx_cost_table] == [8.0, 32.0, 128.0]
    assert three.ctx_cost_at(128) == pytest.approx(0.6e-7, rel=0.02)
    assert three.ctx_cost_at(16) == pytest.approx(1e-7, rel=0.02)
    monkeypatch.setattr(twin_mod, "CTX_DETAIL", False)
    assert TwinModel.fit(_cal(context=[pt(8, 1e-7), pt(32, 1e-7), pt(128, 0.6e-7)])).ctx_cost_table == []
    assert 0.6e-7 < three.ctx_cost_at(64) < 1e-7
    assert three.ctx_cost_at(512) == three.ctx_cost_at(128)


def test_online_correction_recovers_a_slower_server():
    from kvscope.headroom import CapacityModel, LiveWorkload
    from kvscope.twin import predict_capacity

    m, spec = TwinModel.fit(_cal()), EngineSpec(64, 8192, None)
    slow = dataclasses.replace(m, decode_scale=1.25)  # the live server: 25% slower decode than calibrated
    wl = Workload(512, 128, "fixed")
    live = simulate(slow, spec, wl, 20.0, 1.0, 0.05, 1500, 3)

    def window():
        return LiveWorkload(60, 20.0, 400, 512, 128, 0.0, 0.0, 1.0, None, None, live.ttft_mean, live.tpot_mean)

    plain = CapacityModel([m], spec, 1.0, 0.05)
    online = CapacityModel([m], spec, 1.0, 0.05, online=True)
    for _ in range(3):
        h = online.assess(window())
    assert 1.15 < online.decode_corr < 1.35 and h.decode_correction == online.decode_corr
    assert any("slower" in n for n in h.notes)
    truth = predict_capacity(slow, spec, wl, 1.0, 0.05, seeds=(0, 1))
    assert abs(h.capacity / truth - 1) < abs(plain.assess(window()).capacity / truth - 1)
    assert plain.assess(window()).decode_correction is None


def test_shared_prefix_is_cached_and_memory_is_conserved():
    import kvscope.twin as T

    m, spec = TwinModel.fit(_cal()), EngineSpec(256, 4096, 60000)  # tight KV: evictions and preemptions
    plain = Workload(2048, 64, "fixed")
    shared = Workload(2048, 64, "fixed", prefix_len=1536, prefix_groups=4)
    unique = Workload(2048, 64, "fixed", prefix_len=1536, prefix_groups=100000)  # never hits
    a = simulate(m, spec, plain, 6.0, 2.0, 0.1, 800, 1)
    b = simulate(m, spec, shared, 6.0, 2.0, 0.1, 800, 1)
    c = simulate(m, spec, unique, 6.0, 2.0, 0.1, 800, 1)
    assert b.ttft_p50 < 0.6 * a.ttft_p50  # three quarters of each prompt skips prefill
    assert abs(c.ttft_p50 / a.ttft_p50 - 1) < 0.25
    off = simulate(m, dataclasses.replace(spec, prefix_caching=False), shared, 6.0, 2.0, 0.1, 800, 1)
    assert abs(off.ttft_p50 / a.ttft_p50 - 1) < 0.25

    # every block comes back: wrap release() and check the pool at the end of a run
    seen = []
    orig = T._Req.__init__

    def spy(self, *a, **k):
        orig(self, *a, **k)
        seen.append(self)

    T._Req.__init__ = spy
    try:
        r = simulate(m, spec, Workload(2048, 512, "fixed", prefix_len=1536, prefix_groups=4), 40.0, 2.0, 0.1, 600, 2)
    finally:
        T._Req.__init__ = orig
    assert r.preemptions > 0 or not r.stable
    assert all(q.blocks == 0 and q.shared == 0 and not q.refs for q in seen if q.end >= 0)


def test_load_side_prompts_share_their_prefix():
    import random as _r

    w = Workload(512, 32, "fixed", prefix_len=200, prefix_groups=2)
    rng = _r.Random(3)
    ps = [w.sample(rng)[0] for _ in range(20)]
    heads = {p.split(" ")[0] for p in ps}
    assert heads <= {"p0", "p1"} and len(heads) == 2
    same = [p for p in ps if p.startswith("p0 ")]
    pre = " ".join(same[0].split(" ")[:199])
    assert all(p.startswith(pre) for p in same)
    assert len({p for p in same}) == len(same)  # their own text differs
    assert "shared 200-token prefix, 2 of them" in w.describe()


def test_every_command_predicts_with_the_validated_settings():
    """predict, plan, report and advise must give the same number for the same inputs."""
    import inspect

    from kvscope.report import PREDICT_KW
    from kvscope.twin import predict_capacity

    defaults = {k: v.default for k, v in inspect.signature(predict_capacity).parameters.items()}
    for k, v in PREDICT_KW.items():
        assert defaults[k] == v, k


def test_calibration_load_says_what_went_wrong(tmp_path):
    import json

    import pytest

    from kvscope.twin import Calibration

    with pytest.raises(ValueError, match="no such file.*twin calibrate"):
        Calibration.load(str(tmp_path / "missing.json"))
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    with pytest.raises(ValueError, match="not JSON"):
        Calibration.load(str(bad))
    rep = tmp_path / "tune.json"
    rep.write_text(json.dumps({"max_sustainable_rate": 3.0}))
    with pytest.raises(ValueError, match="a `kvscope tune` report"):
        Calibration.load(str(rep))


def test_predict_names_the_limit(capsys):
    from kvscope.cli import main

    assert main(["twin", "predict", "--demo", "--input-len", "512", "--output-len", "64"]) == 0
    out = capsys.readouterr().out
    assert "limited by:" in out and "next:" in out


def test_calibrate_waits_for_an_idle_server_and_refuses_a_busy_one(monkeypatch):
    import pytest

    from kvscope import twin

    monkeypatch.setattr(twin.time, "sleep", lambda s: None)
    seq = iter([3, 2, 0])
    monkeypatch.setattr(twin, "_running_now", lambda base: next(seq))
    twin.wait_idle("http://x", wait=60)  # drains: returns
    monkeypatch.setattr(twin, "_running_now", lambda base: 5)
    with pytest.raises(twin.ServerBusy, match="5 request"):
        twin.wait_idle("http://x", wait=0.0)
    monkeypatch.setattr(twin, "_running_now", lambda base: None)  # no gauge: taken as idle
    twin.wait_idle("http://x", wait=0.0)


def test_experimental_features_need_the_flag(capsys):
    from kvscope.cli import main

    assert main(["twin", "advise", "--demo"]) == 2
    assert "experimental" in capsys.readouterr().err
    assert main(["agent", "http://x"]) == 2
    assert main(["twin", "predict", "--demo", "--gpu", "H100"]) == 2
    assert "calibrate on that GPU" in capsys.readouterr().err
    assert main(["profile", "--trace", "nope.json"]) == 1  # --trace is fine outside the twin


def test_mixed_steps_at_a_large_batch_cost_what_was_timed():
    # Engine-timed injections beside 16, 128 and 256 decoding streams: vLLM's prefill time is
    # the mixed step plus the decode step in flight. Beyond the parts the twin adds, 128 costs
    # 6 ms more than 16 and 256 costs 22 ms more.
    from kvscope.twin import _fit_mix_table

    base = TwinModel.fit(_cal())

    def point(b, extra):
        dec = base.decode(b) + base.ctx_cost * b * 1000.0
        pre = base.prefill(1024.0, 1, 0.0, 1024.0**2 / 2) + base.ctx_mixed * b * 1000.0
        return MixedPoint(b, 1024.0, 0.0, 0.0, context=1000.0, bg_prompt=1024, engine=dec + (dec + pre) + 0.002 + extra)

    pts = [point(16, 0.0), point(128, 0.006), point(256, 0.022)]
    table = _fit_mix_table(base, pts)
    assert [b for b, _ in table] == [16.0, 128.0, 256.0]
    assert [round(y, 4) for _, y in table] == [0.0, 0.006, 0.022]  # the 2 ms offset is absorbed
    m = TwinModel.fit(_cal(mixed=_cal().mixed + pts))
    assert m.mix_table == []  # not fitted by default: it lost the engconfirm pre-registration
    assert m.ctx_mixed == base.ctx_mixed and m.prefill_table == base.prefill_table  # engine points are ignored
    m.mix_table = table
    assert m.mix_extra(8) == 0.0 and abs(m.mix_extra(192) - 0.014) < 1e-6
    assert abs(m.mix_extra(512) - 0.054) < 1e-6  # the last slope beyond the table
    wl, spec = Workload(1024, 256), EngineSpec(512, 8192, None)
    assert (
        simulate(m, spec, wl, 12.0, 5.0, 0.2, 800, 0).tpot_p50
        > simulate(base, spec, wl, 12.0, 5.0, 0.2, 800, 0).tpot_p50
    )


def test_limits_left_at_zero_are_the_calibrated_servers():
    from kvscope.twin import resolve_spec

    m = TwinModel.fit(_cal(batch_cap=256, max_batched_tokens=2048))
    assert (m.batch_cap, m.max_batched_tokens) == (256, 2048)
    r = resolve_spec(EngineSpec(), m)
    assert (r.max_num_seqs, r.max_batched_tokens) == (256, 2048)
    assert resolve_spec(EngineSpec(64, 0), m).max_num_seqs == 64  # what the user passed wins
    old = TwinModel.fit(_cal())  # calibrated before the limits were recorded: vLLM's large-GPU defaults
    r = resolve_spec(EngineSpec(), old)
    assert (r.max_num_seqs, r.max_batched_tokens) == (1024, 8192)
    cal = Calibration.from_dict(json.loads(json.dumps(_cal(batch_cap=256, max_batched_tokens=2048).to_dict())))
    assert (cal.batch_cap, cal.max_batched_tokens) == (256, 2048)


def test_mixed_step_rate_samples_give_a_per_context_cost_that_grows_with_batch():
    # Busy-engine samples (calibration step 6): batch B decodes, 64-token prompts arrive about
    # twice per step. A mixed step costs its parts, a 1 ms constant, and coef(B) per token of
    # decode context. The fit takes the constant from the smallest batch and must recover
    # coef; the twin must then charge it. A sample with many prompts per step is left out.
    import math

    from kvscope.twin import _fit_mix_rate

    base = TwinModel.fit(_cal())
    coef = {32: 0.0, 128: 4e-9, 256: 2e-8, 512: 5e-8}

    def sample(b, c, r_in):
        ctx = b * 573.0
        pure = base.decode(b) + base.ctx_cost * ctx
        s = pure
        for _ in range(200):  # the mean step is a fixed point: its share of mixed steps depends on it
            r = r_in + b / 1000.0 / s
            f = 1.0 - math.exp(-r * s)
            k = r * s / f
            tok = 64.0 * r_in * s / f
            pre = base.prefill(tok, max(1, round(k)), 0.0, tok * tok / (2 * k)) + base.ctx_mixed * ctx
            s = pure + f * (pre + 0.001 + c * ctx)
        return ArrivalSample(b, 64.0, 573.0, int(r_in * 8.0), 8.0, 8.0 / s, pure)

    samples = [sample(b, c, 1.5 / (2.0 * base.decode(b))) for b, c in coef.items()]
    table = _fit_mix_rate(base, samples)
    assert [b for b, _ in table] == [32.0, 128.0, 256.0, 512.0]
    for (b, got), want in zip(table, coef.values()):
        assert abs(got - want) < 2e-10, (b, got, want)
    m = TwinModel.fit(_cal(arrival=samples))
    assert m.mix_ctx_table == table and m.mix_table == []
    assert TwinModel.fit(_cal(arrival=samples[:1])).mix_ctx_table == []  # one sample: older calibrations
    flooded = samples[:3] + [sample(512, 5e-8, 400.0)]  # ~10 prompts per step: mostly prefill
    assert [b for b, _ in _fit_mix_rate(base, flooded)] == [32.0, 128.0, 256.0]


def test_context_in_the_decode_table_is_not_charged_twice():
    from kvscope.twin import TwinModel

    table = [(1.0, 0.010), (64.0, 0.012), (128.0, 0.020)]
    m = TwinModel(table, 1e-7, 0, 0, 0, 1e9, ctx_ref=[(1.0, 100.0), (128.0, 200.0)])
    # a batch at exactly the table's own context costs nothing beyond decode(b)
    assert abs(m.ctx_term(128, 128 * 200.0)) < 1e-12
    # context beyond it is charged per token; shorter context gives a little back
    assert abs(m.ctx_term(128, 128 * 300.0) - 128 * 100 * 1e-7) < 1e-12
    assert m.ctx_term(128, 128 * 150.0) < 0
    # without a reference (older fits), all of it is charged, as before
    old = TwinModel(table, 1e-7, 0, 0, 0, 1e9)
    assert abs(old.ctx_term(128, 128 * 200.0) - 128 * 200 * 1e-7) < 1e-12


def test_mix_seq_slope_from_batch_16_and_64_mixed_steps():
    from kvscope.twin import MixedPoint, _fit_mix_seq

    pts = [
        MixedPoint(16, 264, 0.050, 0.018), MixedPoint(64, 264, 0.075, 0.0215),
        MixedPoint(16, 1032, 0.159, 0.0187), MixedPoint(64, 1032, 0.190, 0.0223),
        MixedPoint(16, 8008, 1.383, 0.0185), MixedPoint(64, 8008, 1.454, 0.0231),  # longer than a chunk: unused
    ]  # fmt: skip
    t = _fit_mix_seq(pts)
    assert [n for n, _ in t] == [260.0, 1030.0]
    assert 0.4e-3 < t[0][1] < 0.5e-3
    # a batch-64 gap many times the batch-16 one is API delivery, not engine time (0.5B)
    small = [MixedPoint(16, 290, 0.0058, 0.003), MixedPoint(64, 290, 0.170, 0.004),
             MixedPoint(16, 2080, 0.0143, 0.003), MixedPoint(64, 2080, 0.299, 0.004)]  # fmt: skip
    assert _fit_mix_seq(small) == []
