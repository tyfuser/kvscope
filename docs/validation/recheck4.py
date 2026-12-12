"""Holdout-4 0.5B truth: the original runs (single-process client, h4_B*) against reruns
with `tune --client-procs 8` (h4_RB*). Usage: python recheck4.py <data dir>."""
import glob, json, statistics, sys
D = sys.argv[1] + "/"
PRED = {"BM": 41.12, "BN": 20.04, "BO": 82.17, "BP": 4.41}

def mids(pat):
    out, late = [], 0.0
    for f in sorted(glob.glob(D + pat)):
        d = json.load(open(f)); cap = d["max_sustainable_rate"] or 0
        fails = [l["rate"] for l in d["sweep"] if l["rate"] > cap and l["attainment"] < 0.9]
        out.append((cap + min(fails)) / 2 if fails else cap)
        late = max([late] + [l.get("client_late", 0) for l in d["sweep"]])
    return out, late

for k, p in PRED.items():
    old, _ = mids(f"h4_{k}[0-9].json"); new, late = mids(f"h4_R{k}[0-9].json")
    to, tn = statistics.mean(old), statistics.mean(new)
    print(f"{k} pred {p:6.2f} | old {to:6.2f} {[round(x,1) for x in old]} err {100*(p/to-1):+.0f}% | "
          f"new {tn:6.2f} {[round(x,1) for x in new]} err {100*(p/tn-1):+.0f}% | truth shift {100*(tn/to-1):+.1f}% | max client_late {late:.3f}")
