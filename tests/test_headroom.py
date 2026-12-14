import math
import random

import pytest

from kvscope.headroom import (
    Sample,
    arrival_burstiness,
    assess,
    bucket_cv,
    format_headroom,
    fraction_below,
    infer_workload,
    read_sample,
)
from kvscope.scraper import parse_prometheus_series

LE_T = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, math.inf]
LE_N = [100, 200, 500, 1000, 2000, 5000, math.inf]


def _text(n, ttft_counts, in_counts, out_sum, in_sum, running, waiting, succ):
    def hist(name, les, counts):
        out, c = [], 0
        for le, k in zip(les, counts):
            c += k
            out.append(f'{name}_bucket{{engine="0",le="{"+Inf" if math.isinf(le) else le}"}} {c}')
        return out

    lines = hist("vllm:time_to_first_token_seconds", LE_T, ttft_counts)
    lines += hist("vllm:request_prompt_tokens", LE_N, in_counts)
    lines += [
        f"vllm:request_prompt_tokens_sum {in_sum}",
        f"vllm:request_prompt_tokens_count {n}",
        f"vllm:request_generation_tokens_sum {out_sum}",
        f"vllm:request_generation_tokens_count {n}",
        f"vllm:request_success_total {succ}",
        f"vllm:num_requests_running {running}",
        f"vllm:num_requests_waiting {waiting}",
    ]
    return "\n".join(lines)


def test_fraction_below_interpolates_inside_a_bucket():
    b = [(0.1, 50.0), (0.5, 90.0), (math.inf, 100.0)]
    assert fraction_below(b, 0.1) == pytest.approx(0.5)
    assert fraction_below(b, 0.3) == pytest.approx(0.7)
    assert fraction_below(b, 5.0) == pytest.approx(0.9)
    assert fraction_below([], 1.0) is None


def test_infer_workload_from_two_scrapes():
    a = read_sample(parse_prometheus_series(_text(0, [0] * 7, [0] * 7, 0, 0, 3, 0, 0)), 0.0)
    b = read_sample(
        parse_prometheus_series(_text(100, [0, 40, 40, 10, 5, 5, 0], [0, 0, 0, 100, 0, 0, 0], 25600, 80000, 5, 1, 100)),
        20.0,
    )
    w = infer_workload([a, b], slo_ttft=0.25, slo_tpot=0.05)
    assert w.rate == pytest.approx((5 + 1 - 3 + 100) / 20)
    assert w.input_len == 800 and w.output_len == 256 and w.completed == 100
    assert w.ttft_ok == pytest.approx(0.8)
    assert w.tpot_ok is None and w.input_cv == pytest.approx(0.0625, abs=0.01)
    assert w.dist == "fixed"


@pytest.mark.parametrize("cv", [1.0, 3.0])
def test_burstiness_from_arrival_counts(cv):
    rng = random.Random(1)
    k = 1 / cv**2
    t, arrivals = 0.0, []
    while t < 600:
        t += rng.gammavariate(k, 1 / (k * 5.0))
        arrivals.append(t)
    samples, done = [], 0
    for s in range(0, 601, 5):  # nothing finishes: in_system counts every arrival
        samples.append(Sample(float(s), {}, {"vllm:request_success_total": done}, sum(x <= s for x in arrivals)))
    b = arrival_burstiness(samples)
    assert b == pytest.approx(cv, rel=0.35)


def test_assess_verdicts_and_text():
    from kvscope.headroom import LiveWorkload

    w = LiveWorkload(60, 4.0, 240, 1000, 200, 0.6, 0.6, 1.2, 0.97, 0.99)
    h = assess(w, 8.0, (7.0, 9.0), 1.0, 0.05)
    assert h.verdict == "ok" and h.headroom == pytest.approx(0.5)
    assert "2.0x today's traffic" in format_headroom(h)
    assert assess(w, 4.5, (4.0, 5.0), 1.0, 0.05).verdict == "tight"
    assert assess(w, 3.0, None, 1.0, 0.05).verdict == "over"
    w.ttft_ok = 0.7
    assert "only 70%" in format_headroom(assess(w, 8.0, None, 1.0, 0.05))
    assert bucket_cv([(100.0, 10.0), (math.inf, 10.0)], 50.0) == pytest.approx(0.0)


def test_exporter_renders_headroom_gauges():
    from kvscope.exporter import render
    from kvscope.headroom import LiveWorkload

    w = LiveWorkload(60, 4.0, 240, 1000, 200, 0.6, 0.6, 1.2, 0.97, 0.99)
    body = render(None, True)
    assert "kvscope_headroom" not in body
    h = assess(w, 8.0, (7.0, 9.0), 1.0, 0.05)
    from kvscope.exporter import Exporter

    ex = Exporter("http://127.0.0.1:1")
    ex.snap, ex.up, ex.headroom = None, True, h
    body = ex.text()
    assert "kvscope_up 1" in body and "kvscope_headroom 0.5" in body and "kvscope_live_arrival_cv 1.2" in body
    assert "kvscope_capacity_low_req_per_s 7" in body


def test_capacity_model_caches_by_rounded_workload():
    from test_twin import _cal

    from kvscope.headroom import CapacityModel, LiveWorkload
    from kvscope.twin import EngineSpec, TwinModel

    cm = CapacityModel([TwinModel.fit(_cal())], EngineSpec(), 2.0, 0.1)
    w = LiveWorkload(60, 1.0, 60, 512, 128, 0.1, 0.1, 1.0, 1.0, 1.0)
    c1 = cm(w)
    w.input_len = 514
    assert cm(w) == c1 and len(cm._cache) == 1 and c1 > 0
    assert cm.assess(w).verdict in ("ok", "tight", "over")


def test_fitted_shape_inside_a_coarse_bucket():
    # 1000 requests with TPOT around 28 ms (lognormal, sigma 0.1), vLLM's buckets 25 / 50 / 75 ms
    rng = random.Random(3)
    xs = [rng.lognormvariate(math.log(0.028), 0.1) for _ in range(1000)]
    les = [0.01, 0.025, 0.05, 0.075, math.inf]
    b = [(le, float(sum(x <= le for x in xs))) for le in les]
    truth = sum(x <= 0.04 for x in xs) / 1000
    linear = fraction_below(b, 0.04)
    fitted = fraction_below(b, 0.04, mean=sum(xs) / len(xs))
    assert abs(fitted - truth) < 0.03 and abs(linear - truth) > 0.2
