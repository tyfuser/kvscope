"""Score README.md's predictions. Usage: python3 score.py"""

import json
from pathlib import Path

H, out = Path(__file__).resolve().parent, {}
tot = lambda w: w["in_tok_s"] + w["out_tok_s"]  # noqa: E731
mean = lambda x: sum(x) / len(x)  # noqa: E731
for gpu in ("pro5000", "5880"):
    for m in ("l3", "q7"):
        f = H / gpu / f"{m}.jsonl"
        rows = {r["tag"]: r["windows"] for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
        if len(rows) < 8:
            print(gpu, m, "incomplete", sorted(rows))
            continue
        t = {k: mean([tot(w) for w in v]) for k, v in rows.items()}
        o = {"tok_s": {k: round(v) for k, v in t.items()}}
        o["windows_tok_s"] = {k: [round(tot(w)) for w in v] for k, v in rows.items()}
        o["tpot_ms"] = {k: round(mean([w["tpot_ms"] for w in v]), 1) for k, v in rows.items()}
        o["ttft_s"] = {k: round(mean([w["ttft_s"] for w in v]), 1) for k, v in rows.items()}
        o["preempt"] = sum(w["preempt"] for v in rows.values() for w in v)
        o["eb_mixed_steps"] = sum(w["step_kinds"]["mixed"] for k, v in rows.items() if k[:2] == "eb" for w in v)
        eb = max((k for k in t if k.endswith("_split") and k[:2] == "eb"), key=t.get)
        o["best_eb"] = eb
        for k in ("stock", "split"):
            mb = [t[f"mb_{k}1"], t[f"mb_{k}2"]]
            o[f"mb_{k}_repeat_gap_pct"] = round(100 * abs(mb[0] - mb[1]) / mean(mb), 1)
            o[f"edge_{k}_pct"] = round(100 * (t[eb] / mean(mb) - 1), 1)
        o["R4_gap_pct"] = round(100 * abs(t["eb25_stock"] / t["eb25_split"] - 1), 1)
        out[f"{gpu} {m}"] = o
s = {}
if len(out) == 4:
    es, ef = ({k: o[f"edge_{x}_pct"] for k, o in out.items()} for x in ("stock", "split"))
    s = {"R1": all(es[f"{g} l3"] >= 10 for g in ("pro5000", "5880")),
         "R2": all(ef[k] <= es[k] / 3 for k in es if es[k] >= 10), "R3": all(v <= 3 for v in ef.values()),
         "R4": all(o["R4_gap_pct"] <= 3 for o in out.values()),
         "drop": all(ef[f"{g} l3"] >= 10 for g in ("pro5000", "5880"))}  # fmt: skip
(H / "score.json").write_text(json.dumps({"cells": out, "summary": s}, indent=1) + "\n")
print(json.dumps({"cells": out, "summary": s}, indent=1))
