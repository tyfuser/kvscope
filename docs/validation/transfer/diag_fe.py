import dataclasses, glob, json, re, statistics, sys, os
sys.path.insert(0, "src"); sys.path.insert(0, "docs/validation")
import twin_bench as tb
from kvscope.twin import Calibration, TwinModel, predict_many
from kvscope.transfer import ModelShape, transfer
data = os.environ["TWIN_DATA"]
cals = {k: [TwinModel.fit(Calibration.from_dict(json.load(open(f)))) for f in sorted(glob.glob(f"{data}/v2cal[0-9]_{k}.json"))] for k in ("7b","05b","15b")}
sh = {k: ModelShape.from_config(f"docs/validation/transfer/configs/{k}.json") for k in ("7b","05b","15b")}
rows = [r for r in tb.load_sets(data, {"h2","h3","h4"}) if r[2] in ("05b","15b")]
FE = ("fe_req","fe_tok","fe_step","fe_gen","frontend","frontend_per_token","cpu_step_per_seq","cpu_paced_batch","arrival_cost")
for src, mode in (("7b","source"),("7b","target-fe"),("7b","target-cpu"),("05b","source"),("05b","target-fe")):
    ms = {}
    for k in ("05b","15b"):
        if k == src: ms[k] = cals[k]; continue
        out = []
        for m, tgt in zip(cals[src], cals[k]):
            t = transfer(m, sh[src], sh[k])
            if mode == "target-fe": t = dataclasses.replace(t, **{f: getattr(tgt, f) for f in FE})
            if mode == "target-cpu": t = dataclasses.replace(t, **{f: getattr(tgt, f) for f in ("cpu_step_per_seq","cpu_paced_batch")})
            out.append(t)
        ms[k] = out
    jobs = [(m, sp, wl, a, b, {"seeds": (0,1), "n_requests": 1500, "token_offset": 31}) for (_s,_k,cg,sp,wl,a,b,_t) in rows for m in ms[cg]]
    res = predict_many(jobs); i = 0; by = {}
    for (_s,_k,cg,_sp,_wl,_a,_b,tr) in rows:
        p = statistics.median(res[i:i+3]); i += 3; by.setdefault(cg, []).append(p/tr-1)
    print(src, mode.ljust(10), "  ".join(f"{k}: MAE {100*statistics.mean(map(abs,v)):4.1f}% bias {100*statistics.mean(v):+5.1f}%" for k,v in sorted(by.items())), flush=True)
