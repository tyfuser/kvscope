"""Score the engconfirm3 pre-registration: plan A (the twin with the mixed-step cost) and plan B (without it)
against the truths measured after both plans were written. Usage: python score.py [tag ...]"""

import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parents[2] / "src"))
from kvscope.validation import truth_from_reports  # noqa: E402

MODELS = ("l3", "q7", "q15")


def score(tag):
    rows = []
    for m in MODELS:
        pa = json.load(open(H / tag / f"plan_A_{m}.json"))
        pb = {s["key"]: s for s in json.load(open(H / tag / f"plan_B_{m}.json"))["scenarios"]}
        for s in pa["scenarios"]:
            f = H / tag / "runs" / m / f"{s['key']}_s1.json"
            if not f.exists():
                continue
            t = truth_from_reports([str(f)])
            rep = H / tag / "runs" / f"{m}_rep" / f"{s['key']}_s1.json"
            if rep.exists():  # pre-registered repeat of a >25% miss: the mean of the two
                tr = truth_from_reports([str(rep)])
                t = (t + tr) / 2 if tr > 0 else t
            lo, hi = s["interval_80"]
            rows.append(
                dict(
                    model=m,
                    key=s["key"],
                    truth=t,
                    A=s["predicted"],
                    B=pb[s["key"]]["predicted"],
                    inside=bool(lo <= t <= hi),
                    lo=lo,
                    hi=hi,
                )
            )
    for r in rows:
        r["eA"] = r["A"] / r["truth"] - 1
        r["eB"] = r["B"] / r["truth"] - 1
    mae = lambda rs, k: 100 * sum(abs(r[k]) for r in rs) / len(rs)  # noqa: E731
    res = {
        "n": len(rows),
        "maeA": mae(rows, "eA"),
        "maeB": mae(rows, "eB"),
        "biasA": 100 * sum(r["eA"] for r in rows) / len(rows),
        "inside": sum(r["inside"] for r in rows),
        "per_model": {
            m: {"A": mae(rs, "eA"), "B": mae(rs, "eB")} for m in MODELS if (rs := [r for r in rows if r["model"] == m])
        },
    }
    res["A1"] = res["maeA"] <= 10
    res["A2"] = res["inside"] >= 12
    res["A3"] = all(v["A"] <= 15 for v in res["per_model"].values())
    q = res["per_model"].get("q15", {})
    res["H1"] = bool(q) and q["A"] < q["B"]  # Qwen2.5-1.5B: A better than B
    res["H2"] = res["maeA"] <= res["maeB"] + 1.0  # overall: A at most 1 point above B
    return rows, res


if __name__ == "__main__":
    out = {}
    for tag in sys.argv[1:] or ["pro5000", "5880"]:
        if not (H / tag).exists():
            continue
        rows, res = score(tag)
        out[tag] = {"rows": rows, "summary": res}
        print(f"== {tag}")
        for r in rows:
            print(
                f"  {r['model']:>3} {r['key']}  truth {r['truth']:6.2f}  A {r['A']:6.2f} ({100 * r['eA']:+5.1f}%)"
                f"  B {r['B']:6.2f} ({100 * r['eB']:+5.1f}%)  in80 {'Y' if r['inside'] else 'n'}"
            )
        print(
            "  "
            + json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in res.items() if k != "per_model"})
        )
        print("  per model:", {m: {k: round(x, 1) for k, x in v.items()} for m, v in res["per_model"].items()})
    (H / "score.json").write_text(json.dumps(out, indent=1) + "\n")
