"""Score the twin (or a variant of it) on every measured scenario at once: a gate for twin changes.

    TWIN_DATA=/path/to/twdata python docs/validation/twin_bench.py [--variant NAME] [--sets h2,h3,h4,llama]

Sets:
- h2, h3, h4: the Qwen2.5 holdouts (0.5B / 1.5B / 7B on an A800), truth from `h{n}_KEYn.json`
  in TWIN_DATA, calibrations `v2cal{1,2,3}_{05b,15b,7b}.json` there too. The twin was
  developed while h2 and h3 were scored, so they are training-ish; h4 was held out.
- llama: Llama-3-8B, the Vidur comparison (docs/validation/vidur), never used for development.

A variant must be judged on all sets: one that helps one set and hurts another is overfitting.
Prediction is the median over three calibrations, seeds (0, 1), 1500 requests, as in the holdouts.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from kvscope.tune import Workload  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel, predict_many  # noqa: E402


def _refit_arrival(m: TwinModel, cal: Calibration) -> TwinModel:
    extra = []
    for a in cal.arrival:
        if a.steps <= 0 or a.arrivals <= 0:
            continue
        x = a.arrivals / a.steps
        gpu = m.prefill(a.prompt_tokens, 1, 0.0, a.prompt_tokens**2 / 2) + m.ctx_mixed * a.batch * a.context
        extra.append((a.cost - gpu) / ((1 - math.exp(-x)) / x))
    return dataclasses.replace(m, arrival_cost=max(0.0, statistics.median(extra)) if extra else 0.0)


VARIANTS = {
    "base": lambda m, cal: m,
    # no extra decode-attention cost in mixed steps; arrival cost refitted to absorb what it held
    "no_ctx_mixed": lambda m, cal: _refit_arrival(dataclasses.replace(m, ctx_mixed=0.0), cal),
    "half_ctx_mixed": lambda m, cal: _refit_arrival(dataclasses.replace(m, ctx_mixed=m.ctx_mixed / 2), cal),
    # no per-arrival cost beyond the measured prefill step
    "no_arrival": lambda m, cal: dataclasses.replace(m, arrival_cost=0.0),
    "no_ctx_table": lambda m, cal: dataclasses.replace(m, ctx_cost_table=[]),
    "half_arrival": lambda m, cal: dataclasses.replace(m, arrival_cost=m.arrival_cost / 2),
    # Llama-3-8B only: context cost per batch from the profiled slopes (docs/validation/profile,
    # section 2): the calibrated value at batch 32, x 71.0 / 105.5 at batch 128.
    "ctx_profiled": lambda m, cal: (
        dataclasses.replace(m, ctx_cost_table=[(32.0, m.ctx_cost), (128.0, m.ctx_cost * 71.0 / 105.5)])
        if "llama" in cal.model.lower() and not m.ctx_cost_table else m
    ),
}


def _scenarios(script: str):
    text = (HERE / script).read_text()
    block = re.search(r"^S = \[.*?^\]", text, re.S | re.M).group(0)
    return eval(block[4:], {"None": None})  # noqa: S307 (our own file)


def _truth(files):
    vals = []
    for f in files:
        d = json.load(open(f))
        cap = d["max_sustainable_rate"] or 0
        fails = [lv["rate"] for lv in d["sweep"] if lv["rate"] > cap and lv["attainment"] < 0.9]
        vals.append((cap + min(fails)) / 2 if fails else cap)
    return statistics.mean(vals) if vals else None


def load_sets(data: str, names):
    out = []  # (set, key, cal_group, spec, workload, ttft, tpot, truth)
    for n in ("h2", "h3", "h4"):
        if n not in names:
            continue
        for key, _name, cal, i, o, dist, ttft, tpot, seqs, mbt, kv in _scenarios(f"evalhold{n[1]}.py"):
            t = _truth(sorted(glob.glob(f"{data}/{n}_{key}[0-9].json")))
            if t:
                out.append((n, key, cal, EngineSpec(seqs, mbt, kv), Workload(i, o, dist), ttft, tpot, t))
    if "llama" in names:
        plan = json.load(open(HERE / "vidur" / "plan.json"))
        for sc in plan["scenarios"]:
            t = _truth(sorted(glob.glob(str(HERE / "vidur" / "runs" / f"{sc['key']}_s*.json"))))
            if t:
                wl = Workload(sc["input_len"], sc["output_len"], sc["dist"], burstiness=sc.get("burstiness", 1.0))
                out.append(("llama", sc["key"], "l3", EngineSpec(), wl, sc["slo_ttft"], sc["slo_tpot"], t))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base", choices=sorted(VARIANTS))
    ap.add_argument("--sets", default="h2,h3,h4,llama")
    ap.add_argument("--json", help="Write per-scenario results here.")
    ap.add_argument("--cals", help="Directory of other calibrations of the same servers (default: TWIN_DATA's).")
    ap.add_argument("--from", dest="src", choices=["05b", "15b", "7b", "l3", "nearest"],
                    help="Predict every set from this model's calibrations, carried over by kvscope.transfer "
                    "(nearest = the closest other model by weight size). Leave-one-model-out.")  # fmt: skip
    a = ap.parse_args()
    data = os.environ.get("TWIN_DATA", "")
    cal_dir = a.cals or data  # calibrations: v2cal{1,2,3}_{7b,05b,15b}.json, l3cal{1,2,3}.json
    cal_files = {k: sorted(glob.glob(f"{cal_dir}/v2cal[0-9]_{k}.json")) for k in ("7b", "05b", "15b")}
    cal_files["l3"] = sorted(glob.glob(f"{a.cals}/l3cal[0-9].json" if a.cals else str(HERE / "vidur" / "l3cal[0-9].json")))
    models = {}
    for k, fs in cal_files.items():
        cals = [Calibration.from_dict(json.load(open(f))) for f in fs]
        models[k] = [VARIANTS[a.variant](TwinModel.fit(c), c) for c in cals]
    if a.src:
        from kvscope.transfer import ModelShape, transfer

        shapes = {k: ModelShape.from_config(str(HERE / "transfer" / "configs" / f"{k}.json")) for k in models}
        native = dict(models)
        for k in models:
            src = a.src
            if src == "nearest":
                src = min((g for g in native if g != k), key=lambda g: abs(shapes[g].params - shapes[k].params))
            if src == k:
                continue
            models[k] = [transfer(m, shapes[src], shapes[k]) for m in native[src]]
            print(f"  {k}: from {src}")
    rows = load_sets(data, set(a.sets.split(",")))
    jobs = [(m, sp, wl, t, p, {"seeds": (0, 1), "n_requests": 1500, "token_offset": 31})
            for (_s, _k, cg, sp, wl, t, p, _tr) in rows for m in models[cg]]  # fmt: skip
    res = predict_many(jobs)
    out, i = [], 0
    for s, k, cg, _sp, _wl, _t, _p, tr in rows:
        n = len(models[cg])
        pred = statistics.median(res[i : i + n])
        i += n
        out.append({"set": s, "key": k, "pred": round(pred, 3), "truth": round(tr, 3), "err": round(pred / tr - 1, 4)})
    by = {}
    for r in out:
        by.setdefault(r["set"], []).append(abs(r["err"]))
    print(f"variant {a.variant}")
    for s, es in by.items():
        print(f"  {s:6s} n={len(es):2d}  MAE {100 * statistics.mean(es):5.1f}%  max {100 * max(es):4.0f}%  "
              f"within 15%: {sum(e <= 0.15 for e in es)}/{len(es)}")  # fmt: skip
    allv = [abs(r["err"]) for r in out]
    print(f"  all    n={len(allv):2d}  MAE {100 * statistics.mean(allv):5.1f}%")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
