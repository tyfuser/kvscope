"""Score the predictions of README.md. Usage: python3 score.py  (reads pro5000/ and 5880/)"""

import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
rows = lambda f: [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []  # noqa: E731
out = {}
for gpu in ("pro5000", "5880"):
    d, o = H / gpu, {}
    m = json.loads((d / "micro.json").read_text())
    q = next(r for r in m if (r["shape"], r["batch"], r["q_len"]) == ("q15", 512, 62))
    eq = next(r for r in m if r["shape"] == "2kv_2q")
    o["M1_extra_ms"] = round(q["tax_ms_all_layers"], 1)
    o["M2_ratio_equal_heads"] = round(eq["mixed"] / eq["split"], 2)
    o["M3_removed"] = {r["shape"]: round(r["removed"], 3) for r in m if r["batch"] == 512 and r["q_len"] == 62 and r["shape"] in ("q15", "q7", "l3")}  # fmt: skip
    o["mixed_over_split"] = {f"{r['shape']} b{r['batch']}": round(r["mixed"] / r["split"], 1) for r in m if r["q_len"] == 62}  # fmt: skip
    step, rate = {}, {}
    for arm in ("stock", "split", "flashinfer"):
        for r in rows(d / f"serve_{arm}.jsonl") + rows(d / f"serve2_{arm}.jsonl"):
            if r["kind"] == "step":
                step.setdefault((arm, r["batch"]), {})[r["inj_rate"]] = r["step_ms"]
            else:
                rate[f"{r['rate']:g}/s {arm}"] = {k: r[k] and round(r[k], 1) for k in ("tpot_p50_ms", "running", "tok_s", "step_ms")}  # fmt: skip
    extra = {}
    for (arm, b), s in step.items():
        if len(s) == 2:
            pure, mean = s[0.0], s[100.0]
            extra[f"{arm} b{b}"] = {"pure": round(pure, 1), "mean": round(mean, 1),
                                    "extra_per_mixed": round((mean - pure) / (1 - math.exp(-0.1 * mean)), 1)}  # fmt: skip
    o["steps"], o["rates"] = extra, rate
    for arm in ("split", "flashinfer"):
        if f"{arm} b512" in extra:
            o[f"removed_serving_{arm}"] = round(1 - extra[f"{arm} b512"]["extra_per_mixed"] / extra["stock b512"]["extra_per_mixed"], 2)  # fmt: skip
    for ctx in (16, 512):
        c = [r for r in json.loads((d / "crossover.json").read_text()) if r["ctx"] == ctx]
        for k in ("one_call_ms", "split_ms"):
            over = [r["decode_share"] for r in c if r[k] > r["pure_decode_ms"]]
            o[f"ctx{ctx} {k}"] = {"shares_over_pure_decode": over, "worst": round(max(r[k] / r["pure_decode_ms"] for r in c), 2)}  # fmt: skip
    out[gpu] = o
(H / "score.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
