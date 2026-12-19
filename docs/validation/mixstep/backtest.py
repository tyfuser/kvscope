"""Backtest, not a validation: predictions from the new calibrations (with calibration step 6's
mixed-step measurement) against every truth measured on the new GPUs in engconfirm and
engconfirm2, with the per-context mixed-step cost ("new") and without it ("without", the
current default). Writes backtest.json. Usage: python backtest.py [tag ...]"""

import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
V = H.parent
sys.path.insert(0, str(V.parents[1] / "src"))
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios, truth_from_reports  # noqa: E402

ROUNDS, MODELS = ("engconfirm", "engconfirm2"), ("l3", "q7", "q15")


def one(job):
    tag, mod, rnd = job
    files = sorted(str(f) for f in (H / tag / "cal").glob(f"{mod}cal[123].json"))
    if not files:
        return job, []
    new = [TwinModel.fit(Calibration.load(f)) for f in files]
    without = [dataclasses.replace(m, mix_ctx_table=[]) for m in new]
    scen = read_scenarios(str(V / rnd / f"scenarios_{mod}.jsonl"))
    pn = make_plan(new, EngineSpec(), scen, files, mod, None)["scenarios"]
    pw = {s["key"]: s["predicted"] for s in make_plan(without, EngineSpec(), scen, files, mod, None)["scenarios"]}
    rows = []
    for s in pn:
        f = V / rnd / tag.rstrip("bc") / "runs" / mod / f"{s['key']}_s1.json"
        if not f.exists():
            continue
        t = truth_from_reports([str(f)])
        lo, hi = s["interval_80"]
        rows.append({"round": rnd, "model": mod, "key": s["key"], "truth": t, "new": s["predicted"],
                     "without": pw[s["key"]], "inside": bool(lo <= t <= hi)})  # fmt: skip
    return job, rows


if __name__ == "__main__":
    tags = sys.argv[1:] or ["pro5000", "5880"]
    out = {}
    with ProcessPoolExecutor(6) as ex:
        for (tag, _m, _r), rows in ex.map(one, [(t, m, r) for t in tags for m in MODELS for r in ROUNDS]):
            out.setdefault(tag, []).extend(rows)
    summary = {}
    for tag, rows in out.items():
        if not rows:
            continue
        sm = {"n": len(rows), "inside_new": sum(r["inside"] for r in rows)}
        for k in ("new", "without"):
            e = [r[k] / r["truth"] - 1 for r in rows]
            sm[f"mae_{k}"] = 100 * sum(map(abs, e)) / len(e)
            sm[f"bias_{k}"] = 100 * sum(e) / len(e)
            for m in MODELS:
                em = [r[k] / r["truth"] - 1 for r in rows if r["model"] == m]
                if em:
                    sm[f"{m}_{k}"] = 100 * sum(map(abs, em)) / len(em)
        summary[tag] = sm
        print(tag, {k: round(v, 1) if isinstance(v, float) else v for k, v in sm.items()})
    (H / "backtest.json").write_text(json.dumps({"summary": summary, "rows": out}, indent=1) + "\n")
