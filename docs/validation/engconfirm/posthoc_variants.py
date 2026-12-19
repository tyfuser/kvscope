"""Post-hoc, after the truths: which part of the fix helps or hurts on the fresh scenarios.
Each variant is plan B (before the fix) plus some of the three changes. Not a validation.
Usage: python posthoc_variants.py [tag ...]"""

import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parents[2] / "src"))
from kvscope.twin import Calibration, EngineSpec, TwinModel, _fit_mix_table  # noqa: E402
from kvscope.validation import make_plan, read_scenarios, truth_from_reports  # noqa: E402

MODELS = ("l3", "q7", "q15")


def variant(cal, mixed, decode, limits):
    return dataclasses.replace(
        cal,
        decode=cal.decode if decode else [p for p in cal.decode if p.batch <= 256],
        mixed=cal.mixed if mixed else [m for m in cal.mixed if not m.engine],
        batch_cap=cal.batch_cap if limits else 0,
        max_batched_tokens=cal.max_batched_tokens if limits else 0,
    )


VARIANTS = {  # (engine-timed mixed, decode to cap, server limits)
    "A": (1, 1, 1),
    "B": (0, 0, 0),
    "A-mix": (0, 1, 1),
    "B+limits": (0, 0, 1),
    "B+decode": (0, 1, 0),
    "B+mix": (1, 0, 0),
}


def one(job):
    tag, m, v = job
    files = [H / tag / "cal" / f"{m}cal{k}.json" for k in (1, 2, 3)]
    models = []
    for f in files:
        cal = variant(Calibration.load(str(f)), *VARIANTS[v])
        mm = TwinModel.fit(cal)
        mm.mix_table = _fit_mix_table(mm, cal.mixed)  # the default fit no longer does (engconfirm)
        models.append(mm)
    plan = make_plan(models, EngineSpec(), read_scenarios(str(H / f"scenarios_{m}.jsonl")), [], m, None)
    errs = []
    for s in plan["scenarios"]:
        f = H / tag / "runs" / m / f"{s['key']}_s1.json"
        if f.exists():
            errs.append(s["predicted"] / truth_from_reports([str(f)]) - 1)
    return job, errs


if __name__ == "__main__":
    tags = sys.argv[1:] or ["pro5000", "5880"]
    jobs = [(t, m, v) for t in tags for m in MODELS for v in VARIANTS]
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for (t, m, v), errs in ex.map(one, jobs):
            res.setdefault(t, {}).setdefault(v, {})[m] = errs
    out = {}
    for t, d in res.items():
        print("==", t)
        for v, pm in d.items():
            allv = [e for es in pm.values() for e in es]
            row = {"mae": 100 * sum(map(abs, allv)) / len(allv), "bias": 100 * sum(allv) / len(allv), "n": len(allv)}
            row |= {m: 100 * sum(map(abs, es)) / len(es) for m, es in pm.items() if es}
            out.setdefault(t, {})[v] = row
            print(
                f"  {v:9s} " + "  ".join(f"{k} {x:.1f}" if isinstance(x, float) else f"{k} {x}" for k, x in row.items())
            )
    (H / "posthoc_variants.json").write_text(json.dumps(out, indent=1) + "\n")
