"""Third held-out validation: predict BA-BJ from 3 calibrations (median, range); truth from h2_*.json."""
import json, sys, glob, statistics, os
sys.path.insert(0, "/private/tmp/claude-501/s/313213571830/scratchpad/kvtop/src")
from kvscope.twin import Calibration, TwinModel, EngineSpec, predict_capacity
from kvscope.tune import Workload
D = os.environ.get("TWIN_DATA", os.path.dirname(os.path.abspath(__file__))) + "/"
S = [  # key, name, cal, in, out, dist, ttft, tpot, seqs, mbt, kv_tokens
 ("BA", "7B 256/512", "7b", 256, 512, "fixed", 1.0, 0.04, 1024, 8192, None),
 ("BB", "7B seqs64 2048/128", "7b", 2048, 128, "lognormal", 2.0, 0.05, 64, 8192, None),
 ("BC", "0.5B 256/256", "05b", 256, 256, "fixed", 0.5, 0.02, 1024, 8192, None),
 ("BD", "0.5B 512/512", "05b", 512, 512, "lognormal", 1.0, 0.03, 1024, 8192, None),
 ("BE", "0.5B 2048/256", "05b", 2048, 256, "lognormal", 1.5, 0.03, 1024, 8192, None),
 ("BF", "0.5B seqs256 128/128", "05b", 128, 128, "fixed", 0.5, 0.015, 256, 8192, None),
 ("BG", "1.5B 512/128", "15b", 512, 128, "fixed", 1.0, 0.03, 1024, 8192, None),
 ("BH", "1.5B 1024/256", "15b", 1024, 256, "lognormal", 1.0, 0.025, 1024, 8192, None),
 ("BI", "1.5B seqs512 256/1024", "15b", 256, 1024, "lognormal", 2.0, 0.03, 512, 8192, None),
 ("BJ", "1.5B 4096/256 mbt4096", "15b", 4096, 256, "fixed", 2.0, 0.05, 1024, 4096, None),
]
def truth(key):
    runs = []
    for f in sorted(glob.glob(D + f"h3_{key}[0-9].json")):
        d = json.load(open(f)); cap = d["max_sustainable_rate"] or 0
        fails = [l["rate"] for l in d["sweep"] if l["rate"] > cap and l["attainment"] < 0.9]
        runs.append((cap, min(fails) if fails else None))
    return runs
only = sys.argv[1:]
models = {k: [TwinModel.fit(Calibration.from_dict(json.load(open(f)))) for f in sorted(glob.glob(D + f"v2cal[0-9]_{k}.json"))]
          for k in ("7b", "05b", "15b")}
errs = []
for key, name, cal, i, o, dist, ttft, tpot, seqs, mbt, kv in S:
    if only and key not in only:
        continue
    preds = sorted(predict_capacity(m, EngineSpec(seqs, mbt, kv), Workload(i, o, dist), ttft, tpot,
                                    seeds=(0, 1), n_requests=1500, token_offset=31) for m in models[cal])
    p = statistics.median(preds)
    head = f"{key:2s} {name:22s} pred {p:7.2f} [{preds[0]:.2f}-{preds[-1]:.2f}]"
    runs = truth(key)
    if not runs:
        print(head + "  (no truth yet)", flush=True); continue
    mid = statistics.mean((a + b) / 2 if b else a for a, b in runs)
    rep = statistics.mean(a for a, _ in runs)
    e = p / mid - 1; errs.append(abs(e))
    iv = " ".join(f"[{a:.2f},{b:.2f}]" if b else f"[{a:.2f},-]" for a, b in runs)
    print(head + f"  truth {mid:7.2f} {iv}  err {100*e:+4.0f}%  (vs reported {rep:.2f}: {100*(p/rep-1):+4.0f}%)", flush=True)
if errs:
    print(f"mean |err| {100*statistics.mean(errs):.0f}%  max {100*max(errs):.0f}%  within 15%: {sum(e <= 0.15 for e in errs)}/{len(errs)}")
