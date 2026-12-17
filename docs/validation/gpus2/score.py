"""Score stage 1 (transfer methods) and stage 2 (own calibrations) against the measured truths.
Run from this directory. Writes score.json."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from kvscope.validation import truth_from_reports  # noqa: E402

H = Path(__file__).resolve().parent
TAGS = ("l3", "q7", "q15")
out = {}


def truths(t):
    # kvscope's truth (as `validate score`): midpoint of the highest rate that passed and the
    # lowest higher rate that failed
    return {
        (m, f.name.split("_")[0]): truth_from_reports([str(f)])
        for m in TAGS
        for f in sorted((H / t / "runs" / m).glob("*_s1.json"))
    }


def score(preds, tr, ivals=None):
    errs = {key: preds[key] / v - 1 for key, v in tr.items()}
    e = list(errs.values())
    r = {
        "mae": sum(map(abs, e)) / len(e),
        "bias": sum(e) / len(e),
        "n": len(e),
        "per_model": {
            m: sum(abs(x) for (mm, _), x in errs.items() if mm == m) / sum(1 for mm, _ in errs if mm == m) for m in TAGS
        },
        "errors": {f"{m} {k}": round(x, 4) for (m, k), x in errs.items()},
    }
    if ivals:
        r["inside"] = sum(ivals[key][0] <= v <= ivals[key][1] for key, v in tr.items())
    return r


def plan(p):
    sc = json.load(open(p))["scenarios"]
    return {s["key"]: s["predicted"] for s in sc}, {s["key"]: s["interval_80"] for s in sc}


for t in ("pro5000", "5880"):
    tr = truths(t)
    out[t] = {"truth": {f"{m} {k}": v for (m, k), v in tr.items()}}
    pr, iv = {}, {}
    for m in TAGS:
        p, i = plan(H / t / f"plan_own_{m}.json")
        pr.update({(m, k): v for k, v in p.items()})
        iv.update({(m, k): v for k, v in i.items()})
    out[t]["own"] = score(pr, tr, iv)
    for src in ("5090", "a800"):
        for meth in ("m0", "m1", "m2"):
            pr = {}
            for m in TAGS:
                name = f"plan_{m}_{src}_{meth}" + ("" if meth == "m0" else f"_{t}") + ".json"
                p, _ = plan(H / "plans" / name)
                pr.update({(m, k): v for k, v in p.items()})
            out[t][f"{src}_{meth}"] = score(pr, tr)

(H / "score.json").write_text(json.dumps(out, indent=1) + "\n")
for t, d in out.items():
    o = d["own"]
    print(
        t,
        "own",
        f"MAE {o['mae'] * 100:.1f} bias {o['bias'] * 100:+.1f} inside {o['inside']}/16",
        " ".join(f"{m} {v * 100:.1f}" for m, v in o["per_model"].items()),
    )
    for k in ("5090_m0", "5090_m1", "5090_m2", "a800_m0", "a800_m1", "a800_m2"):
        s = d[k]
        print(
            f"  {k} MAE {s['mae'] * 100:.1f} bias {s['bias'] * 100:+.1f}",
            " ".join(f"{m} {v * 100:.1f}" for m, v in s["per_model"].items()),
        )
