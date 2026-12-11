"""Score the --api-server-count validation against its pre-registered bars.

Predictions are the values committed in api-servers-prereg.md (evalapi.py reproduces them).
Truth: api_<key><count>_<seed>.json from `kvscope tune` in $TWIN_DATA (default: this folder).
"""
import glob, json, os, statistics

D = os.environ.get("TWIN_DATA", os.path.dirname(os.path.abspath(__file__))) + "/"
P = {"PA": (133.72, 153.72, 153.72), "PB": (122.32, 122.32, 122.32), "PC": (59.83, 59.68, 59.68),
     "PD": (78.03, 83.66, 83.66), "PE": (130.32, 132.87, 132.87), "PF": (25.02, 25.02, 25.02)}


def runs(key, n):
    out = []
    for f in sorted(glob.glob(D + f"api_{key}{n}_[0-9].json")):
        d = json.load(open(f))
        assert max(l.get("client_late", 0) for l in d["sweep"]) <= 0.01, f + ": client fell behind"
        cap = d["max_sustainable_rate"] or 0
        fails = [l["rate"] for l in d["sweep"] if l["rate"] > cap and l["attainment"] < 0.9]
        out.append((cap + min(fails)) / 2 if fails else cap)
    return out


errs, T = [], {}
for k, ps in P.items():
    row = []
    for n, p in zip((1, 2, 4), ps):
        r = runs(k, n)
        T[k, n] = t = statistics.mean(r)
        errs.append(p / t - 1)
        row.append(f"x{n} pred {p:6.2f} truth {t:6.2f} {100 * (p / t - 1):+.0f}%")
    print(k, " | ".join(row))
a = [abs(e) for e in errs]
ok1 = statistics.mean(a) <= 0.10 and sum(x <= 0.15 for x in a) >= 15
print(f"bar 1: mean |err| {100 * statistics.mean(a):.1f}%, {sum(x <= 0.15 for x in a)}/18 within 15% -> {'pass' if ok1 else 'FAIL'}")
miss = [k for k, ps in P.items() if (T[k, 2] / T[k, 1] - 1 >= 0.10) != (ps[1] / ps[0] - 1 >= 0.10)]
print(f"bar 2: 1->2 gain >= 10% iff predicted -> {'pass' if not miss else 'FAIL (' + ', '.join(miss) + ')'}")
