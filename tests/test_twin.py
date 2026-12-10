import dataclasses
import math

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


def test_arrival_cost_is_what_a_busy_engine_loses_beyond_the_measured_prefill():
    # 20 arrivals/s of 512-token prompts for 10 s; each costs the 10.24 ms prefill the
    # mixed steps show plus 3 ms the in-step timing cannot see.
    base, arrivals, prefill = 0.0132, 200, 2e-5 * 512
    steps = (10.0 - arrivals * (prefill + 0.003)) / base
    a = ArrivalSample(32, 512.0, 0.0, arrivals, 10.0, steps, base)
    assert abs(a.cost - (prefill + 0.003)) < 1e-9
    m = TwinModel.fit(_cal(arrival=[a]))
    # it is charged once per step, and Poisson arrivals sometimes share one
    x = arrivals / steps
    share = (1 - math.exp(-x)) / x
    assert abs(m.arrival_cost - 0.003 / share) < 1e-6
    assert TwinModel.fit(_cal()).arrival_cost == 0.0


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


def test_more_api_servers_lift_a_front_end_limit_but_not_an_engine_limit():
    m = dataclasses.replace(TwinModel.fit(_cal()), fe_req=0.04)  # one API process takes ~25 requests/s
    wl = Workload(64, 16, "fixed")
    one = simulate(m, EngineSpec(256, 8192, None), wl, 35.0, 2.0, 0.1, 1500, 0)
    two = simulate(m, EngineSpec(256, 8192, None, api_servers=2), wl, 35.0, 2.0, 0.1, 1500, 0)
    assert not one.stable or one.attainment < 0.5
    assert two.stable and two.attainment > 0.9
    same = TwinModel.fit(_cal())  # no front-end cost: the count changes nothing
    a = simulate(same, EngineSpec(256, 8192, None), wl, 20.0, 2.0, 0.1, 800, 0)
    b = simulate(same, EngineSpec(256, 8192, None, api_servers=4), wl, 20.0, 2.0, 0.1, 800, 0)
    assert a.steps_per_s == b.steps_per_s


def test_cli_twin_predict_takes_api_server_counts(tmp_path, capsys):
    import json as _json

    from kvscope.cli import main

    p = tmp_path / "cal.json"
    p.write_text(_json.dumps(_cal().to_dict()))
    assert main(["twin", "predict", str(p), "--api-server-count", "1,2", "--json"]) == 0
    rows = _json.loads(capsys.readouterr().out)["predictions"]
    assert [r["api_server_count"] for r in rows] == [1, 2]
    assert main(["twin", "predict", str(p), "--api-server-count", "0"]) == 2
