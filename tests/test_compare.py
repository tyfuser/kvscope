import json

from kvscope.cli import main
from kvscope.compare import REGRESSION_EXIT, compare


def _rep(rate, workload="512 in / 128 out tokens (fixed)", tpot=0.1, peak=None):
    return {
        "model": "m",
        "workload": workload,
        "config": {"slo_ttft": 2.0, "slo_tpot": tpot, "attainment_target": 0.9, "seed": 1},
        "max_sustainable_rate": rate,
        "peak_req_per_s": peak or rate * 1.2,
        "sweep": [{"rate": rate, "goodput": rate * 0.95}],
        "bottleneck": "decode_compute",
    }


def test_regression_beyond_tolerance_fails():
    assert compare(_rep(10.0), _rep(9.5)).regressed is False
    c = compare(_rep(10.0), _rep(8.0))
    assert c.comparable and c.regressed and round(c.change, 3) == -0.2
    assert compare(_rep(10.0), _rep(8.0), tolerance=0.25).regressed is False


def test_different_tests_are_not_compared():
    c = compare(_rep(10.0), _rep(10.0, tpot=0.05))
    assert not c.comparable and "slo_tpot" in c.mismatches[0]
    assert not compare(_rep(10.0), _rep(10.0, workload="other")).comparable


def test_compare_cli_exit_codes(tmp_path, capsys):
    a, b, c = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    a.write_text(json.dumps(_rep(10.0)))
    b.write_text(json.dumps(_rep(7.0)))
    c.write_text(json.dumps(_rep(10.0, tpot=0.05)))
    assert main(["compare", str(a), str(a)]) == 0
    assert main(["compare", str(a), str(b)]) == REGRESSION_EXIT
    assert "REGRESSION: capacity fell -30.0%" in capsys.readouterr().out
    assert main(["compare", str(a), str(c)]) == 2
    (tmp_path / "x.json").write_text("{}")
    assert main(["compare", str(a), str(tmp_path / "x.json")]) == 2
