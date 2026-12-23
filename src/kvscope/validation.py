"""How far to trust a twin prediction, from predictions checked against measurements.

Each ValidationPoint is a prediction committed before the server was measured, and the
measured truth (mean over seeds of the midpoint of [last passing rate, first failing rate]).
From a set of them:

- `interval(pred)` is a split-conformal interval: with n points, the k-th smallest absolute
  log error, k = ceil((n + 1) * coverage), scales the prediction up and down. If a new
  scenario is like the validated ones (exchangeable), it falls inside with probability at
  least `coverage`. Built-in points are Qwen2.5 and Llama-3-8B on A800 and RTX 5090
  with vLLM 0.32; elsewhere, run `kvscope validate` and pass its file, so the points are your own.
- `correction(points)` is the median log error: the twin's systematic bias on a server. It
  is applied only to a user's own points (at least MIN_FOR_CORRECTION of them), so the twin
  corrects itself from what `kvscope validate` measured there.
"""

from __future__ import annotations

import glob
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

MIN_FOR_CORRECTION = 5


@dataclass(frozen=True)
class ValidationPoint:
    key: str
    source: str  # which pre-registered set
    model: str
    scenario: str
    predicted: float
    measured: float

    @property
    def log_error(self) -> float:
        """log(measured / predicted): positive when the twin under-predicted."""
        return math.log(self.measured / self.predicted)


def _p(key, src, model, sc, pred, meas) -> ValidationPoint:
    return ValidationPoint(key, src, model, sc, pred, meas)


H4, BU, KN = "holdout-4 (2026-12-11)", "burst-prereg CV 1 (2026-12-14)", "knobs-prereg (2026-12-14)"
CF = "arrival-cost confirmation (2026-12-15)"
RM = "Vidur rematch (2026-12-15)"
CX = "calibrate fix H3b (2026-12-15)"
TP = "TP=2 own calibrations (2026-12-15)"
PX = "prefix caching (2026-12-15)"
G5 = "RTX 5090 (2026-12-16)"
# Every check of the twin as it now is, predicted before measuring: the confirmation of the
# last model change (no arrival cost), and the earlier 7B checks, whose calibrations fitted
# an arrival cost of about 0, so that change leaves their predictions as they were; and the
# Vidur rematch, whose calibrations predate the per-batch context cost and so are scored as is;
# then the calibrate fix, TP=2 calibrated directly and prefix caching. In a time-ordered
# backtest (docs/validation/intervals) the 80% interval covered 75% of later rounds' points.
BUILTIN: Tuple[ValidationPoint, ...] = (
    _p("BK", H4, "7B", "512/512 lognormal", 8.29, 8.16),
    _p("BL", H4, "7B", "1024/128, 4096-token budget", 7.36, 7.81),
    _p("U1", BU, "7B", "1024/256 lognormal", 7.22, 7.10),
    _p("U2", BU, "7B", "512/512 lognormal", 8.29, 7.83),
    _p("K1", KN, "7B", "1024/256 lognormal, batch cap 256", 7.61, 6.89),
    _p("K2", KN, "7B", "512/256 lognormal", 12.35, 12.34),
    _p("K3", KN, "7B", "1024/256 lognormal, TPOT 60 ms", 8.29, 7.38),
    _p("K4", KN, "7B", "1024/256 lognormal, 4096-token budget", 7.22, 6.83),
    _p("C1", CF, "Llama-3-8B", "256/128 lognormal, TTFT 0.5 s", 18.94, 20.36),
    _p("C2", CF, "Llama-3-8B", "128/512 lognormal", 8.95, 10.59),
    _p("C3", CF, "Llama-3-8B", "512/256 lognormal, burst CV 1.5", 8.24, 8.78),
    _p("C4", CF, "Llama-3-8B", "1024/128", 5.89, 6.22),
    _p("C5", CF, "0.5B", "256/128 lognormal, TPOT 15 ms", 132.47, 139.02),
    _p("C6", CF, "0.5B", "128/512 lognormal", 46.44, 49.14),
    _p("C7", CF, "0.5B", "512/64, TTFT 0.3 s", 156.82, 153.75),
    _p("C8", CF, "0.5B", "1024/256 lognormal", 46.44, 51.10),
    _p("R1", RM, "Llama-3-8B", "512/1024 lognormal, TTFT 1 s, TPOT 40 ms", 2.88, 3.46),
    _p("R2", RM, "Llama-3-8B", "2048/128, TTFT 2 s, TPOT 50 ms", 3.84, 4.49),
    _p("R3", RM, "Llama-3-8B", "1024/512 lognormal, burst CV 2, TTFT 1.5 s, TPOT 50 ms", 3.23, 4.31),
    _p("R4", RM, "Llama-3-8B", "384/192 lognormal, TTFT 0.5 s, TPOT 25 ms", 10.45, 10.27),
    _p("R5", RM, "Llama-3-8B", "6144/256, TTFT 4 s, TPOT 60 ms", 1.08, 1.26),
    _p("R6", RM, "Llama-3-8B", "256/768 lognormal, TTFT 1 s, TPOT 35 ms", 4.74, 5.25),
    _p("R7", RM, "Llama-3-8B", "1536/384 lognormal, TTFT 2 s, TPOT 45 ms", 3.47, 3.46),
    _p("R8", RM, "Llama-3-8B", "768/96, TTFT 0.4 s, TPOT 30 ms", 8.58, 8.63),
    _p("V1", CX, "Llama-3-8B", "Vidur scenario V1, recalibrated", 5.78, 5.22),
    _p("V2", CX, "Llama-3-8B", "Vidur scenario V2, recalibrated", 11.49, 11.54),
    _p("V3", CX, "Llama-3-8B", "Vidur scenario V3, recalibrated", 3.18, 3.13),
    _p("V4", CX, "Llama-3-8B", "Vidur scenario V4, recalibrated", 7.90, 7.89),
    _p("V5", CX, "Llama-3-8B", "Vidur scenario V5, recalibrated", 1.75, 2.00),
    _p("V6", CX, "Llama-3-8B", "Vidur scenario V6, recalibrated", 4.97, 4.94),
    _p("V7", CX, "Llama-3-8B", "Vidur scenario V7, recalibrated", 4.18, 4.32),
    _p("V8", CX, "Llama-3-8B", "Vidur scenario V8, recalibrated", 7.11, 6.83),
    _p("T2", TP, "Llama-3-8B TP2", "rematch R2 at TP=2", 7.71, 8.33),
    _p("T4", TP, "Llama-3-8B TP2", "rematch R4 at TP=2", 23.20, 23.96),
    _p("T6", TP, "Llama-3-8B TP2", "rematch R6 at TP=2", 10.06, 9.85),
    _p("T8", TP, "Llama-3-8B TP2", "rematch R8 at TP=2", 17.97, 19.07),
    _p("P1", PX, "Llama-3-8B", "2048/128, 1536-token prefix x 4", 8.91, 10.42),
    _p("P2", PX, "Llama-3-8B", "1024/256 lognormal, 512-token prefix x 1", 7.56, 7.50),
    _p("P3", PX, "Llama-3-8B", "4096/256, 3072-token prefix x 16", 3.27, 4.18),
    _p("P4", PX, "Llama-3-8B", "768/96, 256-token prefix x 64", 11.42, 12.09),
    _p("L3R1", G5, "Llama-3-8B", "RTX 5090, rematch R1", 3.00, 3.12),
    _p("L3R2", G5, "Llama-3-8B", "RTX 5090, rematch R2", 3.68, 3.73),
    _p("L3R3", G5, "Llama-3-8B", "RTX 5090, rematch R3", 3.78, 4.82),
    _p("L3R4", G5, "Llama-3-8B", "RTX 5090, rematch R4", 12.62, 11.61),
    _p("L3R5", G5, "Llama-3-8B", "RTX 5090, rematch R5", 1.03, 1.13),
    _p("L3R6", G5, "Llama-3-8B", "RTX 5090, rematch R6", 5.79, 6.23),
    _p("L3R7", G5, "Llama-3-8B", "RTX 5090, rematch R7", 3.60, 3.35),
    _p("L3R8", G5, "Llama-3-8B", "RTX 5090, rematch R8", 8.91, 8.53),
    _p("Q7R2", G5, "Qwen2.5-7B", "RTX 5090, rematch R2", 4.59, 4.10),
    _p("Q7R4", G5, "Qwen2.5-7B", "RTX 5090, rematch R4", 16.03, 13.71),
    _p("Q7R6", G5, "Qwen2.5-7B", "RTX 5090, rematch R6", 8.55, 8.09),
    _p("Q7R8", G5, "Qwen2.5-7B", "RTX 5090, rematch R8", 10.64, 10.09),
    _p("Q15R1", G5, "Qwen2.5-1.5B", "RTX 5090, rematch R1", 13.81, 13.43),
    _p("Q15R3", G5, "Qwen2.5-1.5B", "RTX 5090, rematch R3", 18.60, 17.32),
    _p("Q15R5", G5, "Qwen2.5-1.5B", "RTX 5090, rematch R5", 5.80, 5.35),
    _p("Q15R7", G5, "Qwen2.5-1.5B", "RTX 5090, rematch R7", 16.85, 14.66),
)


def interval(
    pred: float, points: Sequence[ValidationPoint] = BUILTIN, coverage: float = 0.8
) -> Optional[Tuple[float, float]]:
    """(low, high) around `pred`, or None if there are too few points for this coverage."""
    n = len(points)
    k = math.ceil((n + 1) * coverage)
    if pred <= 0 or k > n:
        return None
    q = sorted(abs(p.log_error) for p in points)[k - 1]
    return pred * math.exp(-q), pred * math.exp(q)


def correction(points: Sequence[ValidationPoint]) -> float:
    """Factor to multiply predictions by (1.0 when there are too few points to tell)."""
    if len(points) < MIN_FOR_CORRECTION:
        return 1.0
    return math.exp(statistics.median(p.log_error for p in points))


def summary(points: Sequence[ValidationPoint]) -> dict:
    errs = [p.predicted / p.measured - 1 for p in points]
    return {
        "n": len(points),
        "mean_abs_error": statistics.mean(abs(e) for e in errs) if errs else None,
        "within_15pct": sum(abs(e) <= 0.15 for e in errs),
        "bias": correction(points) if len(points) >= MIN_FOR_CORRECTION else None,
    }


def save(points: Sequence[ValidationPoint], path: str) -> None:
    Path(path).write_text(json.dumps({"points": [asdict(p) for p in points]}, indent=2) + "\n", encoding="utf-8")


def load(path: str) -> List[ValidationPoint]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return [ValidationPoint(**p) for p in d["points"]]


def truth_from_reports(paths: Sequence[str]) -> Optional[float]:
    """Measured capacity: mean over `tune --out` reports (one per seed) of the midpoint of
    [max sustainable rate, the lowest higher rate that failed]."""
    runs = []
    for f in paths:
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        cap = r.get("max_sustainable_rate") or 0.0
        target = (r.get("config") or {}).get("attainment_target", 0.9)
        fails = [lv["rate"] for lv in r.get("sweep", []) if lv["rate"] > cap and lv["attainment"] < target]
        runs.append((cap + min(fails)) / 2 if fails else cap)
    return statistics.mean(runs) if runs else None


def truth_in_dir(directory: str, key: str) -> Optional[float]:
    return truth_from_reports(sorted(glob.glob(str(Path(directory) / f"{key}_s*.json"))))


# ----------------------------------------------------------------------------- kvscope validate

PLAN_VERSION = 1


def _digest(obj: object) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_scenarios(path: str) -> List[dict]:
    """JSON list or JSON lines of {key, input_len, output_len, [dist, slo_ttft, slo_tpot,
    burstiness, target]}. Keys must be unique and safe as file names."""
    text = Path(path).read_text(encoding="utf-8").strip()
    rows = json.loads(text) if text.startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    keys = set()
    for r in rows:
        k = str(r.get("key", ""))
        if not k or not all(c.isalnum() or c in "-_" for c in k) or k in keys:
            raise ValueError(f"scenario key {k!r} is empty, repeated, or not [A-Za-z0-9_-]")
        keys.add(k)
        r.setdefault("dist", "fixed")
        r.setdefault("slo_ttft", 2.0)
        r.setdefault("slo_tpot", 0.1)
        r.setdefault("burstiness", 1.0)
        r.setdefault("target", 0.9)
        int(r["input_len"]), int(r["output_len"])  # noqa: B018 (validate)
    return rows


def make_plan(
    models, spec, scenarios: Sequence[dict], cal_files: Sequence[str], model_name: str = "", progress=None
) -> dict:
    """Predict every scenario now; the plan is meant to be committed or shared before `run`."""
    import time

    from kvscope import __version__
    from kvscope.tune import Workload
    from kvscope.twin import SOFT_SENSITIVITY, capacity_sensitivity, predict_capacities, resolve_spec

    say = progress or (lambda _m: None)
    rspec = resolve_spec(spec, models[0])
    out = []
    for sc in scenarios:
        w = Workload(
            sc["input_len"],
            sc["output_len"],
            sc["dist"],
            burstiness=sc["burstiness"],
            prefix_len=sc.get("prefix_len", 0),
            prefix_groups=sc.get("prefix_groups", 1),
        )
        caps = predict_capacities(
            models, spec, w, sc["slo_ttft"], sc["slo_tpot"], target=sc["target"],
            seeds=(0, 1), n_requests=1500, token_offset=31,
        )  # fmt: skip
        pred = statistics.median(caps)
        iv = interval(pred)
        # how noisy a measurement of it will be: `run` measures soft ones more times
        sens = capacity_sensitivity(models[len(models) // 2], spec, w, pred, sc["slo_ttft"], sc["slo_tpot"])
        out.append({**sc, "workload": w.describe(), "predicted": pred, "interval_80": list(iv) if iv else None,
                    "sensitivity": round(sens, 4), "soft": sens >= SOFT_SENSITIVITY})  # fmt: skip
        say(
            f"  {sc['key']}: {pred:.2f} req/s"
            + (f" (soft: 0.05 of attainment = {sens:.0%} of the rate)" if sens >= SOFT_SENSITIVITY else "")
        )
    plan = {
        "kind": "kvscope-validation-plan",
        "version": PLAN_VERSION,
        "kvscope_version": __version__,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "calibrations": [{"file": Path(f).name, "sha256": _digest(json.loads(Path(f).read_text()))} for f in cal_files],
        "spec": {"max_num_seqs": rspec.max_num_seqs, "max_num_batched_tokens": rspec.max_batched_tokens},
        "model": model_name,
        "scenarios": out,
    }
    plan["predictions_sha256"] = _digest([(s["key"], round(s["predicted"], 4)) for s in out])
    return plan


def check_plan(plan: dict) -> None:
    if plan.get("kind") != "kvscope-validation-plan":
        raise ValueError("not a `kvscope validate plan` file")
    if _digest([(s["key"], round(s["predicted"], 4)) for s in plan["scenarios"]]) != plan["predictions_sha256"]:
        raise ValueError("the plan's predictions were edited after it was made (checksum mismatch)")


def score_plan(plan: dict, directory: str, model: str = "") -> Tuple[List[ValidationPoint], List[dict]]:
    """Points for the scenarios measured in `directory`, and a row per scenario for the scorecard."""
    check_plan(plan)
    points, rows = [], []
    src = f"validate plan {plan['created']}"
    for sc in plan["scenarios"]:
        truth = truth_in_dir(directory, sc["key"])
        iv = sc.get("interval_80")
        runs = len(glob.glob(str(Path(directory) / f"{sc['key']}_s*.json")))
        row = {"key": sc["key"], "workload": sc["workload"], "predicted": sc["predicted"], "measured": truth,
               "soft": bool(sc.get("soft")), "runs": runs}  # fmt: skip
        if truth:
            row["error"] = sc["predicted"] / truth - 1
            row["inside_80"] = bool(iv and iv[0] <= truth <= iv[1])
            points.append(ValidationPoint(sc["key"], src, model or plan.get("model", ""), sc["workload"],
                                          sc["predicted"], truth))  # fmt: skip
        rows.append(row)
    return points, rows


def format_scorecard(rows: Sequence[dict], points: Sequence[ValidationPoint]) -> str:
    lines = [f"  {'key':10s} {'predicted':>10s} {'measured':>10s} {'error':>8s}  80%  workload"]
    for r in rows:
        if r["measured"] is None:
            lines.append(f"  {r['key']:10s} {r['predicted']:10.2f} {'(not run)':>10s}")
            continue
        inside = "yes" if r["inside_80"] else "NO "
        soft = f"  (soft, {r.get('runs', 1)} runs)" if r.get("soft") else ""
        lines.append(
            f"  {r['key']:10s} {r['predicted']:10.2f} {r['measured']:10.2f} {r['error']:+8.1%}  {inside}  {r['workload']}{soft}"
        )
    s = summary(points)
    if points:
        inside = sum(1 for r in rows if r.get("inside_80"))
        lines.append(
            f"{s['n']} measured: mean absolute error {s['mean_abs_error']:.1%}, {s['within_15pct']}/{s['n']} within 15%, "
            f"{inside}/{s['n']} inside the 80% interval"
        )
        if any(r.get("soft") for r in rows):
            lines.append(
                "soft: attainment falls slowly past capacity there, so one run is noisy; the measured value is the mean of the runs"
            )
        if s["bias"] is not None:
            lines.append(f"the twin's median bias here: x{s['bias']:.3f} (applied with --validation)")
    return "\n".join(lines) + "\n"
