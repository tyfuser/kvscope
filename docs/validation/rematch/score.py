"""Score the rematch as pre-registered in README.md: kvscope 0.7.0 vs Vidur on R1-R8."""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from kvscope.validation import truth_in_dir  # noqa: E402

pred = json.loads((HERE / "predictions.json").read_text())
plan = json.loads((HERE / "plan.json").read_text())
ivs = {s["key"]: s["interval_80"] for s in plan["scenarios"]}
keys = sorted(pred["kvscope"])
rows, err = [], {"kvscope": [], "vidur": []}
closer = {"kvscope": 0, "vidur": 0, "tie": 0}
covered = 0
for k in keys:
    t = truth_in_dir(str(HERE / "runs"), k)
    if t is None:
        print(f"{k}: no measurement yet")
        continue
    e = {s: pred[s][k] / t - 1 for s in ("kvscope", "vidur")}
    for s in e:
        err[s].append(abs(e[s]))
    a, b = abs(e["kvscope"]), abs(e["vidur"])
    closer["tie" if abs(a - b) < 1e-9 else ("kvscope" if a < b else "vidur")] += 1
    lo, hi = ivs[k]
    inside = lo <= t <= hi
    covered += inside
    rows.append((k, t, pred["kvscope"][k], e["kvscope"], f"[{lo:.2f}-{hi:.2f}]{' ✓' if inside else ''}",
                 pred["vidur"][k], e["vidur"]))  # fmt: skip
print("| key | measured | kvscope | err | 80% interval | Vidur | err |\n|---|---|---|---|---|---|---|")
for k, t, p, ep, iv, v, ev in rows:
    print(f"| {k} | {t:.2f} | {p:.2f} | {ep:+.1%} | {iv} | {v:.2f} | {ev:+.1%} |")
n = len(rows)
for s in ("kvscope", "vidur"):
    if n:
        print(f"{s}: MAE {statistics.mean(err[s]):.1%}, within 15% {sum(x <= 0.15 for x in err[s])}/{n}")
print(f"closer: {closer}; kvscope intervals cover {covered}/{n}")
