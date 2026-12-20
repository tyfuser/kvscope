import json
import math

import pytest

from kvscope.cli import main
from kvscope.validation import (
    BUILTIN,
    ValidationPoint,
    correction,
    interval,
    save,
    truth_from_reports,
)


def _pt(pred, meas, key="a"):
    return ValidationPoint(key, "t", "m", "s", pred, meas)


def test_conformal_interval_uses_the_kth_smallest_error():
    # 9 points with |log error| 0.01..0.09; 80% -> k = ceil(10 * 0.8) = 8 -> 0.08
    pts = [_pt(1.0, math.exp(0.01 * i), str(i)) for i in range(1, 10)]
    lo, hi = interval(10.0, pts, 0.8)
    assert hi == pytest.approx(10.0 * math.exp(0.08)) and lo == pytest.approx(10.0 * math.exp(-0.08))
    assert interval(10.0, pts[:3], 0.8) is None  # too few points for 80%


def test_builtin_interval_covers_its_own_points_leave_one_out():
    hits = 0
    for i, p in enumerate(BUILTIN):
        iv = interval(p.predicted, BUILTIN[:i] + BUILTIN[i + 1 :])
        hits += iv[0] <= p.measured <= iv[1]
    assert hits / len(BUILTIN) >= 0.8


def test_correction_needs_five_points_and_is_the_median_bias():
    assert correction([_pt(10, 12)] * 4) == 1.0
    assert correction([_pt(10, 12)] * 3 + [_pt(10, 11)] * 2) == pytest.approx(1.2)


def test_truth_is_the_mean_midpoint_over_seeds(tmp_path):
    def rep(cap, fail):
        return {"max_sustainable_rate": cap, "config": {"attainment_target": 0.9},
                "sweep": [{"rate": cap, "attainment": 0.95}, {"rate": fail, "attainment": 0.5}]}  # fmt: skip

    a, b = tmp_path / "A_s1.json", tmp_path / "A_s2.json"
    a.write_text(json.dumps(rep(10.0, 11.0)))
    b.write_text(json.dumps(rep(12.0, 13.0)))
    assert truth_from_reports([str(a), str(b)]) == pytest.approx(11.5)


def test_validate_plan_score_and_feedback(tmp_path, capsys):
    from test_twin import _cal

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(_cal().to_dict()))
    sc = tmp_path / "s.jsonl"
    sc.write_text(
        '{"key": "A", "input_len": 256, "output_len": 32}\n{"key": "B", "input_len": 512, "output_len": 32}\n'
    )
    plan = tmp_path / "plan.json"
    assert main(["validate", "plan", str(cal), "--scenarios", str(sc), "--out", str(plan)]) == 0
    p = json.loads(plan.read_text())
    pred_a = p["scenarios"][0]["predicted"]
    assert pred_a > 0 and p["predictions_sha256"]

    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "A_s1.json").write_text(json.dumps({"max_sustainable_rate": pred_a * 1.1, "sweep": []}))
    checks = tmp_path / "checks.json"
    capsys.readouterr()
    assert main(["validate", "score", str(plan), str(runs), "--out", str(checks)]) == 0
    out = capsys.readouterr().out
    assert "-9.1%" in out and "(not run)" in out and "1 measured" in out
    assert json.loads(checks.read_text())["points"][0]["key"] == "A"

    p["scenarios"][0]["predicted"] = pred_a * 2  # edited after the fact
    plan.write_text(json.dumps(p))
    assert main(["validate", "score", str(plan), str(runs)]) == 2

    # Five checks that all under-predict by 20% correct the twin's next prediction.
    save([_pt(10, 12, str(i)) for i in range(5)], str(tmp_path / "mine.json"))
    capsys.readouterr()
    args = ["twin", "predict", str(cal), "--input-len", "256", "--output-len", "32", "--json"]
    plain = json.loads((main(args), capsys.readouterr().out)[1])["predictions"][0]
    fixed = json.loads((main(args + ["--validation", str(tmp_path / "mine.json")]), capsys.readouterr().out)[1])
    assert fixed["correction"] == pytest.approx(1.2)
    assert fixed["predictions"][0]["capacity"] == pytest.approx(plain["capacity"] * 1.2)


def test_soft_scenarios_are_measured_more_times(tmp_path, monkeypatch, capsys):
    # A scenario the plan marks soft (attainment falls slowly past capacity, so one run is
    # noisy) gets seeds added after the last given, up to --soft-runs; the others do not.
    from test_twin import _cal

    import kvscope.tune as T
    from kvscope.twin import SOFT_SENSITIVITY, soft_capacity_note

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(_cal().to_dict()))
    sc = tmp_path / "s.jsonl"
    sc.write_text(
        '{"key": "A", "input_len": 256, "output_len": 32}\n{"key": "B", "input_len": 512, "output_len": 32}\n'
    )
    plan = tmp_path / "plan.json"
    assert main(["validate", "plan", str(cal), "--scenarios", str(sc), "--out", str(plan)]) == 0
    p = json.loads(plan.read_text())
    for s in p["scenarios"]:
        assert s["sensitivity"] > 0 and s["soft"] == (s["sensitivity"] >= SOFT_SENSITIVITY)
    p["scenarios"][0]["soft"], p["scenarios"][1]["soft"] = True, False
    plan.write_text(json.dumps(p))

    class Rep:
        max_sustainable_rate = 1.0

        def to_dict(self):
            return {"max_sustainable_rate": 1.0, "sweep": []}

    monkeypatch.setattr(T, "run_tune", lambda url, w, cfg, progress=None: Rep())
    runs = tmp_path / "runs"
    assert main(["validate", "run", str(plan), "http://localhost:1", "--out-dir", str(runs), "--seeds", "1"]) == 0
    assert sorted(f.name for f in runs.iterdir()) == ["A_s1.json", "A_s2.json", "A_s3.json", "A_s4.json", "B_s1.json"]
    capsys.readouterr()
    assert main(["validate", "score", str(plan), str(runs)]) == 0
    assert "(soft, 4 runs)" in capsys.readouterr().out

    assert soft_capacity_note(SOFT_SENSITIVITY * 0.9) == ""
    assert "noisy" in soft_capacity_note(SOFT_SENSITIVITY)
