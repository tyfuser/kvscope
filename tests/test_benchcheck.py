import json
import random

import pytest
from test_twin import _cal

from kvscope.benchcheck import check_runs, format_checks, load_bench, measured_stats
from kvscope.twin import EngineSpec, TwinModel


def _bench(path, rate, n=300, ttft=0.1, tpot=0.02, seed=0, fail_every=0, detailed=True):
    """A file shaped like `vllm bench serve --save-result --save-detailed` output (vLLM 0.32)."""
    rng = random.Random(seed)
    t, starts = 100.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        starts.append(t)
    d = {"model_id": "m", "request_rate": rate, "burstiness": 1.0, "max_concurrency": None, "completed": n,
         "duration": starts[-1] - starts[0], "p99_ttft_ms": ttft * 1000}  # fmt: skip
    if detailed:
        d.update(input_lens=[256] * n, output_lens=[32] * n, start_times=starts,
                 ttfts=[ttft * (1 + (i % 10) / 10) for i in range(n)], itls=[[tpot] * 31 for _ in range(n)],
                 errors=["boom" if fail_every and i % fail_every == 0 else "" for i in range(n)])  # fmt: skip
    path.write_text(json.dumps(d))
    return str(path)


def test_load_and_measure_a_bench_run(tmp_path):
    run = load_bench(_bench(tmp_path / "a.json", 5.0, ttft=0.1, fail_every=10))
    assert run.rate == 5.0 and len(run.rows) == 300 and run.rows[0].t == 0.0 and run.rows[0].n_in == 256
    m = measured_stats(run, slo_ttft=0.151, slo_tpot=0.05)
    # ttft 0.10-0.19: 0.10-0.15 meet the SLO (6 of 10); every 10th request failed (all with ttft 0.10)
    assert m["attainment"] == pytest.approx(0.5) and m["failed"] == 30
    assert m["tpot_p90"] == pytest.approx(0.02)
    with pytest.raises(ValueError, match="save-detailed"):
        load_bench(_bench(tmp_path / "b.json", 5.0, detailed=False))


def test_check_runs_brackets_capacity_and_compares_the_twin(tmp_path):
    m, spec = TwinModel.fit(_cal()), EngineSpec(64, 8192, None)
    runs = [load_bench(_bench(tmp_path / f"r{r}.json", r, ttft=t)) for r, t in ((5.0, 0.05), (10.0, 0.05), (20.0, 5.0))]
    checks, bracket, caps = check_runs([m], spec, runs, 0.3, 0.05, seeds=(0,))
    assert [c.rate for c in checks] == [5.0, 10.0, 20.0] and bracket == (10.0, 20.0)
    assert checks[0].twin["attainment"] > 0.9 and checks[0].agree  # a light load passes in both
    assert caps and caps[0] > 10.0  # the synthetic server sustains far more than this "measured" one
    assert checks[2].agree is False  # the twin passes 20 req/s, the made-up measurement does not
    text = format_checks(checks, bracket, caps, 0.3, 0.05)
    assert "measured capacity: between 10.00 and 20.00" in text and "pass/fail agreement: 2 of 3" in text


def test_cli_twin_check(tmp_path, capsys):
    from kvscope.cli import main

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(_cal().to_dict()))
    f = _bench(tmp_path / "r.json", 5.0)
    assert main(["twin", "check", str(cal), f, "--slo-ttft", "0.3", "--slo-tpot", "0.05", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["runs"][0]["measured"]["attainment"] == 1.0 and out["runs"][0]["agree"] is True
    assert main(["twin", "check", str(cal), _bench(tmp_path / "x.json", 5.0, detailed=False)]) == 2
