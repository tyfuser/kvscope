"""Score the ab / tune --baseline check (README). Usage: python3 score.py [DIR]  (default: here)"""

import itertools
import json
import sys
from pathlib import Path

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def load(key):
    f = D / f"{key}.json"
    return json.loads(f.read_text()) if f.exists() else None


def rates(side):
    return [float(r.get("max_sustainable_rate") or 0) for r in side["reports"]]


res, default_groups = {}, []
for key in ("AA1", "AA2", "AA3", "AA4", "BIG1", "BIG2", "SMALL1", "SMALL2"):
    r = load(key)
    if not r:
        continue
    a, b = rates(r["a"]), rates(r["b"])
    res[key] = {"verdict": r["verdict"], "change": r["change"], "threshold": r["threshold"], "a": a, "b": b}
    default_groups.append(a + b if key.startswith("AA") else a)
    print(f"{key:7s} {r['verdict']:14s} change {100 * (r['change'] or 0):+6.1f}%  threshold {100 * r['threshold']:4.1f}%"
          f"  A {a}  B {b}")  # fmt: skip

aa = [v for k, v in res.items() if k.startswith("AA")]
big = [v for k, v in res.items() if k.startswith("BIG")]
pairs = [(x, y) for g in default_groups for x, y in itertools.combinations(g, 2) if x > 0 and y > 0]
trips = sum(min(x, y) / max(x, y) < 0.9 for x, y in pairs)
out = {
    "C1_false_calls": sum(v["verdict"] != "no_difference" for v in aa),
    "C1": len(aa) == 4 and sum(v["verdict"] != "no_difference" for v in aa) <= 1,
    "C2": len(big) == 2 and all(v["verdict"] == "a_better" for v in big),
    "C3_pairs": len(pairs),
    "C3_trips": trips,
    "C3": bool(pairs) and trips <= 0.1 * len(pairs),
    "small_verdicts": [v["verdict"] for k, v in res.items() if k.startswith("SMALL")],
    "measured_change_big": [round(100 * v["change"], 1) for v in big],
    "measured_change_small": [round(100 * v["change"], 1) for k, v in res.items() if k.startswith("SMALL")],
}
print(json.dumps(out, indent=1))
(D / "score.json").write_text(json.dumps({"runs": res, "summary": out}, indent=1) + "\n")
