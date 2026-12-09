"""Held-out validation: predict K-T from each of 3 calibrations; truth from ho_*.json (3 seeds)."""
import json, sys, glob, statistics, os
sys.path.insert(0, "/private/tmp/claude-501/s/313213571830/scratchpad/kvtop/src")
from kvscope.twin import Calibration, TwinModel, EngineSpec, predict_capacity
from kvscope.tune import Workload
D = os.path.dirname(os.path.abspath(__file__)) + "/"
S = [  # key, name, cal, in, out, dist, ttft, tpot, seqs, mbt, kv_tokens
 ("K", "7B 2048/512",        "7b", 2048, 512, "lognormal", 2.0, 0.05, 1024, 8192, None),
 ("L", "7B 256/1024 decode", "7b", 256, 1024, "fixed", 1.0, 0.03, 1024, 8192, None),
 ("M", "7B seqs64 mbt4096",  "7b", 1024, 256, "lognormal", 1.0, 0.04, 64, 4096, None),
 ("N", "7B KV 16k 512/512",  "7b", 512, 512, "lognormal", 1.0, 0.05, 1024, 8192, 16384),
 ("O", "0.5B 2048/256",      "05b", 2048, 256, "lognormal", 1.0, 0.02, 1024, 8192, None),
 ("P", "0.5B seqs64 TPOT10", "05b", 512, 128, "fixed", 2.0, 0.01, 64, 8192, None),
 ("Q", "0.5B 128/64 tiny",   "05b", 128, 64, "fixed", 0.5, 0.05, 1024, 8192, None),
 ("R", "1.5B 1024/256",      "15b", 1024, 256, "lognormal", 1.0, 0.04, 1024, 8192, None),
 ("S", "1.5B 3000/100 mbt2k", "15b", 3000, 100, "lognormal", 1.5, 0.05, 1024, 2048, None),
 ("T", "1.5B seqs128 512/512", "15b", 512, 512, "fixed", 1.0, 0.02, 128, 8192, None),
]
def truth(key):
    runs = []
    for f in sorted(glob.glob(D + f"ho_{key}[0-9].json")):
        d = json.load(open(f)); cap = d["max_sustainable_rate"] or 0
        fails = [l["rate"] for l in d["sweep"] if l["rate"] > cap and l["attainment"] < 0.9]
        runs.append((cap, min(fails) if fails else None))
    return runs
only = sys.argv[1:]
models = {}
for k in ("7b", "05b", "15b"):
    models[k] = [TwinModel.fit(Calibration.from_dict(json.load(open(f)))) for f in sorted(glob.glob(D + f"rcal[0-9]_{k}.json"))]
errs, rows = [], []
for key, name, cal, i, o, dist, ttft, tpot, seqs, mbt, kv in S:
    if (only and key not in only) or not models[cal]:
        continue
    preds = [predict_capacity(m, EngineSpec(seqs, mbt, kv), Workload(i, o, dist), ttft, tpot,
                              seeds=(0, 1), n_requests=1500, token_offset=31) for m in models[cal]]
    p = statistics.mean(preds); ps = " ".join(f"{x:.2f}" for x in preds)
    runs = truth(key)
    if not runs:
        print(f"{key} {name:21s} pred {p:7.2f} [{ps}]  (no truth yet)", flush=True); continue
    meas = statistics.mean(r[0] for r in runs); rs = " ".join(f"{r[0]:.2f}" for r in runs)
    lo = min(r[0] for r in runs); hi = min((r[1] for r in runs if r[1]), default=None)
    err = p / meas - 1; inside = lo <= p <= (hi or 1e9)
    spread = (max(preds) - min(preds)) / p
    errs.append((abs(err), inside))
    print(f"{key} {name:21s} pred {p:7.2f} [{ps}] spread {100*spread:3.0f}%  meas {meas:7.2f} [{rs}] fail {hi}  err {100*err:+4.0f}% {'IN' if inside else ''}", flush=True)
if errs:
    ok = sum(1 for e, ins in errs if e <= 0.15 or ins)
    print(f"mean |err| {100*statistics.mean(e for e,_ in errs):.0f}%  max {100*max(e for e,_ in errs):.0f}%  within15%-or-IN {ok}/{len(errs)}")
