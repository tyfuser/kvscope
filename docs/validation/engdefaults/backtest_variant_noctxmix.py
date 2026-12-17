"""Backtest, not a validation: predict the 16 gpus2 scenarios on each target from calibrations
made with the new code (engine-timed mixed steps, decode to the batch cap, the server's own
limits) and score them against the truths already measured. Run from the repository root.
Needs engdefaults/<tag>/cal/{l3,q7,q15}cal{1,2,3}.json."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H = Path("docs/validation/engdefaults").resolve()
V = H.parent
sys.path.insert(0, str(V.parents[1] / "src"))
from kvscope.twin import Calibration, EngineSpec, TwinModel, _fit_mix_table  # noqa: E402
from kvscope.validation import make_plan, read_scenarios, truth_from_reports  # noqa: E402

TAGS = ("l3", "q7", "q15")


def one(job):
    t, m = job
    files = [str(H / t / "cal" / f"{m}cal{k}.json") for k in (1, 2, 3)]
    files = [f for f in files if Path(f).exists()]  # partial runs while calibrations finish
    if not files:
        return job, None, None
    models = [TwinModel.fit(Calibration.load(f)) for f in files]
    for mm in models:
        mm.ctx_mixed = 0.0
        mm.mix_table = _fit_mix_table(mm, Calibration.load(files[models.index(mm)]).mixed)
    plan = make_plan(models, EngineSpec(), read_scenarios(str(V / "gpus2" / f"scenarios_{m}.jsonl")), files, m, None)
    info = [
        (mm.batch_cap, mm.max_batched_tokens, [(int(b), round(y * 1e3, 1)) for b, y in mm.mix_table]) for mm in models
    ]
    return job, plan, info


if __name__ == "__main__":
    tags = sys.argv[1:] or ["pro5000", "5880"]
    jobs = [(t, m) for t in tags for m in TAGS]
    out = {}
    with ProcessPoolExecutor(6) as ex:
        for (t, m), plan, info in ex.map(one, jobs):
            if plan is None:
                continue
            print(t, m, "limits/mix:", info, flush=True)
            (lambda *_: None)(json.dumps(plan, indent=1) + "\n")
            for s in plan["scenarios"]:
                truth = truth_from_reports([str(V / "gpus2" / t / "runs" / m / f"{s['key']}_s1.json")])
                old = json.load(open(V / "gpus2" / t / f"plan_own_{m}.json"))
                po = {x["key"]: x["predicted"] for x in old["scenarios"]}[s["key"]]
                lo, hi = s["interval_80"]
                out.setdefault(t, {})[f"{m} {s['key']}"] = {
                    "truth": truth,
                    "new": s["predicted"],
                    "old": po,
                    "inside": lo <= truth <= hi,
                }
    (H / "backtest_noctxmix.json").write_text(json.dumps(out, indent=1) + "\n")
    for t, d in out.items():
        for k in ("old", "new"):
            e = {key: v[k] / v["truth"] - 1 for key, v in d.items()}
            pm = {
                m: sum(abs(x) for kk, x in e.items() if kk.startswith(m + " "))
                / sum(1 for kk in e if kk.startswith(m + " "))
                for m in TAGS
                if any(kk.startswith(m + " ") for kk in e)
            }
            v = list(e.values())
            ins = sum(x["inside"] for x in d.values()) if k == "new" else "-"
            print(
                f"{t:8s} {k}: MAE {sum(map(abs, v)) / len(v) * 100:5.1f}  bias {sum(v) / len(v) * 100:+5.1f}  inside {ins}  "
                + " ".join(f"{m} {x * 100:.1f}" for m, x in pm.items())
            )
        print(
            "  "
            + " ".join(
                f"{key}:{v['old'] / v['truth'] - 1:+.0%}->{v['new'] / v['truth'] - 1:+.0%}" for key, v in d.items()
            )
        )
