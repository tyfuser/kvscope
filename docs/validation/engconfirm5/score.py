"""Score the engconfirm5 pre-registration: plan A (the twin with the mixed-step per-sequence cost,
KVSCOPE_MIX_SEQ=1) and plan B (the default twin, without it) against the truths measured after
both plans were written. Noise runs are reported, not used in any truth. Usage: python score.py [tag ...]"""

import glob
import json
import statistics
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parents[2] / "src"))
from kvscope.validation import truth_from_reports  # noqa: E402

MODELS = ("l3", "q7", "q15")
WIDE = 0.17  # the interval proposed from all earlier points (../intervals), reported, not a criterion


def mae(rs, k):
    return 100 * sum(abs(r[k]) for r in rs) / len(rs) if rs else float("nan")


def score(tag):
    rows = []
    for m in MODELS:
        pa = json.load(open(H / tag / f"plan_A_{m}.json"))
        pb = {s["key"]: s for s in json.load(open(H / tag / f"plan_B_{m}.json"))["scenarios"]}
        pc_f = H / tag / f"plan_C_{m}.json"  # amendment: the simplified twin
        pc = {s["key"]: s for s in json.load(open(pc_f))["scenarios"]} if pc_f.exists() else {}
        for s in pa["scenarios"]:
            files = sorted(glob.glob(str(H / tag / "runs" / m / f"{s['key']}_s[0-9]*.json")))
            files = [f for f in files if "invalid" not in f]
            if not files:
                continue
            singles = [truth_from_reports([f]) for f in files]
            t = statistics.mean(singles)  # soft scenarios: the mean of their 4 runs
            rep = H / tag / "runs" / f"{m}_rep" / f"{s['key']}_s1.json"
            if rep.exists():  # pre-registered repeat of a >25% miss: the mean of the two
                tr = truth_from_reports([str(rep)])
                t = (t + tr) / 2 if tr > 0 else t
            lo, hi = s["interval_80"]
            a = s["predicted"]
            rows.append(dict(model=m, key=s["key"], truth=t, singles=singles, soft=bool(s.get("soft")),
                             sens=s.get("sensitivity"), A=a, B=pb[s["key"]]["predicted"],
                             C=pc[s["key"]]["predicted"] if s["key"] in pc else None,
                             inside=bool(lo <= t <= hi),
                             inside_wide=bool(a / (1 + WIDE) <= t <= a * (1 + WIDE))))  # fmt: skip
    for r in rows:
        r["eA"] = r["A"] / r["truth"] - 1
        r["eB"] = r["B"] / r["truth"] - 1
        r["eC"] = r["C"] / r["truth"] - 1 if r["C"] else None
        r["eA_s1"] = r["A"] / r["singles"][0] - 1
    res = {
        "n": len(rows),
        "maeA": mae(rows, "eA"),
        "maeB": mae(rows, "eB"),
        "maeC": mae(rows, "eC") if all(r["eC"] is not None for r in rows) else None,
        "biasA": 100 * sum(r["eA"] for r in rows) / len(rows),
        "inside": sum(r["inside"] for r in rows),
        "inside_wide": sum(r["inside_wide"] for r in rows),
        "per_model": {
            m: {"A": mae(rs, "eA"), "B": mae(rs, "eB")} for m in MODELS if (rs := [r for r in rows if r["model"] == m])
        },
    }
    soft = [r for r in rows if r["soft"]]
    res["soft"] = {
        "n": len(soft),
        "maeA_soft": mae(soft, "eA"),
        "maeA_soft_first_run_only": mae(soft, "eA_s1"),
        "maeA_rest": mae([r for r in rows if not r["soft"]], "eA"),
        "spread": [round((max(r["singles"]) - min(r["singles"])) / r["truth"], 3) for r in soft],
    }
    res["A1"] = res["maeA"] <= 10
    res["A2"] = res["inside"] >= 12
    res["A3"] = all(v["A"] <= 15 for v in res["per_model"].values())
    res["H2"] = res["maeA"] <= res["maeB"] + 1.0  # A at most 1 point above B on this GPU
    res["S2"] = res["maeC"] is not None and res["maeC"] <= res["maeB"] + 1.0  # simplified: at most 1 point worse
    for e in ("eB",):  # the same bars for plan B, the twin that stays default if A loses
        res["B_A1"] = mae(rows, e) <= 10
        res["B_A2"] = sum(abs(r[e]) <= 0.143 for r in rows) >= 12
        res["B_A3"] = all(v["B"] <= 15 for v in res["per_model"].values())
    # noise runs: the extra truths of four steep scenarios, each against its main truth
    noise = {}
    for r in rows:
        extra = [
            truth_from_reports([f])
            for f in sorted(glob.glob(str(H / tag / "runs" / "noise" / r["model"] / "r*" / f"{r['key']}_s1.json")))
        ]
        extra = [x for x in extra if x > 0]
        if extra:
            allr = r["singles"] + extra
            noise[f"{r['model']} {r['key']}"] = {"runs": [round(x, 3) for x in allr],
                                                 "spread": round((max(allr) - min(allr)) / statistics.mean(allr), 3),
                                                 "sd_pct": round(100 * statistics.pstdev(allr) / statistics.mean(allr), 1),
                                                 "eA_mean_all": round(100 * (r["A"] / statistics.mean(allr) - 1), 1)}  # fmt: skip
    res["noise"] = noise
    return rows, res


if __name__ == "__main__":
    out, pooled = {}, []
    for tag in sys.argv[1:] or ["pro5000", "5880"]:
        if not (H / tag).exists():
            continue
        rows, res = score(tag)
        pooled += rows
        out[tag] = {"rows": rows, "summary": res}
        print(f"== {tag}")
        for r in rows:
            sing = " runs " + "/".join(f"{x:.2f}" for x in r["singles"]) if len(r["singles"]) > 1 else ""
            print(
                f"  {r['model']:>3} {r['key']}  truth {r['truth']:6.2f}  A {r['A']:6.2f} ({100 * r['eA']:+5.1f}%)"
                f"  B {r['B']:6.2f} ({100 * r['eB']:+5.1f}%)"
                + (f"  C {r['C']:6.2f} ({100 * r['eC']:+5.1f}%)" if r["C"] else "")
                + f"  in80 {'Y' if r['inside'] else 'n'}"
                f"{'  soft' if r['soft'] else ''}{sing}"
            )
        flat = {
            k: (round(v, 1) if isinstance(v, float) else v) for k, v in res.items() if k not in ("per_model", "soft")
        }
        print("  " + json.dumps(flat))
        print("  per model:", {m: {k: round(x, 1) for k, x in v.items()} for m, v in res["per_model"].items()})
        print("  soft:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in res["soft"].items()})
        print("  noise:", json.dumps(res["noise"]))
    if pooled:
        h1 = {"n": len(pooled), "maeA": mae(pooled, "eA"), "maeB": mae(pooled, "eB")}
        h1["H1"] = h1["maeA"] < h1["maeB"]  # all truths, both GPUs pooled: A better than B
        out["H1"] = h1
        print(
            "== H1 (all truths, both GPUs):", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in h1.items()}
        )
        h2 = [out[t]["summary"]["H2"] for t in out if t != "H1"]
        out["adopt"] = bool(h1["H1"] and len(h2) == 2 and all(h2))
        print("== adopt KVSCOPE_MIX_SEQ as default (H1 and H2 on both GPUs):", out["adopt"])
        if all(r["eC"] is not None for r in pooled):
            s1 = {"maeC": mae(pooled, "eC"), "maeB": h1["maeB"]}
            s1["S1"] = s1["maeC"] <= s1["maeB"] + 0.5  # pooled: the simplified twin at most 0.5 points worse
            s2 = [out[t]["summary"]["S2"] for t in out if t not in ("H1", "adopt")]
            out["S1"] = s1
            out["simplify"] = bool(s1["S1"] and len(s2) == 2 and all(s2))
            print(
                "== simplified twin (plan C):",
                {k: (round(v, 1) if isinstance(v, float) else v) for k, v in s1.items()},
                "adopt simplification (S1 and S2 on both GPUs):",
                out["simplify"],
            )
    (H / "score.json").write_text(json.dumps(out, indent=1, default=lambda x: None) + "\n")
