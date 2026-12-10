"""--api-server-count validation: predict capacity at 1, 2 and 4 front-end processes from 3
calibrations taken with one (median, range); truth from api_<key><count>_<seed>.json."""
import json, sys, glob, statistics, os
sys.path.insert(0, "/private/tmp/claude-501/s/313213571830/scratchpad/kvtop/src")
from kvscope.twin import Calibration, TwinModel, EngineSpec, predict_capacity
from kvscope.tune import Workload
D = os.environ.get("TWIN_DATA", os.path.dirname(os.path.abspath(__file__))) + "/"
S = [  # key, name, cal, in, out, dist, ttft, tpot
 ("PA", "0.5B 128/128", "05b", 128, 128, "fixed", 0.5, 0.015),
 ("PB", "0.5B 512/128", "05b", 512, 128, "fixed", 2.0, 0.1),
 ("PC", "0.5B 768/192 lognormal", "05b", 768, 192, "lognormal", 1.0, 0.025),
 ("PD", "0.5B 64/256", "05b", 64, 256, "fixed", 0.5, 0.02),
 ("PE", "1.5B 128/128", "15b", 128, 128, "fixed", 0.5, 0.02),
 ("PF", "7B 256/128", "7b", 256, 128, "fixed", 0.5, 0.03),
]
COUNTS = (1, 2, 4)
def truth(key, n):
    runs = []
    for f in sorted(glob.glob(D + f"api_{key}{n}_[0-9].json")):
        d = json.load(open(f)); cap = d["max_sustainable_rate"] or 0
        fails = [l["rate"] for l in d["sweep"] if l["rate"] > cap and l["attainment"] < 0.9]
        runs.append((cap + min(fails)) / 2 if fails else cap)
    return statistics.mean(runs) if runs else None
only = sys.argv[1:]
models = {k: [TwinModel.fit(Calibration.from_dict(json.load(open(f)))) for f in sorted(glob.glob(D + f"v2cal[0-9]_{k}.json"))]
          for k in ("7b", "05b", "15b")}
for key, name, cal, i, o, dist, ttft, tpot in S:
    if only and key not in only:
        continue
    row = []
    for n in COUNTS:
        preds = sorted(predict_capacity(m, EngineSpec(1024, 8192, None, api_servers=n), Workload(i, o, dist), ttft, tpot,
                                        seeds=(0, 1), n_requests=1500, token_offset=31) for m in models[cal])
        p = statistics.median(preds); t = truth(key, n)
        row.append(f"x{n}: pred {p:7.2f} [{preds[0]:.2f}-{preds[-1]:.2f}]" + (f" truth {t:7.2f} err {100*(p/t-1):+4.0f}%" if t else ""))
    print(f"{key} {name:24s} " + " | ".join(row), flush=True)
