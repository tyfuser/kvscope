"""Analysis of the drift study, as pre-registered in README.md. Expects drift/<round>/g<gpu>/."""
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from kvscope.tune import Workload  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel, predict_many  # noqa: E402
from kvscope.validation import truth_in_dir  # noqa: E402

RM = HERE.parent / "rematch"
scs = [json.loads(line) for line in open(RM / "scenarios.jsonl")]
truth = {s["key"]: truth_in_dir(str(RM / "runs"), s["key"]) for s in scs}
sessions = sorted(p for p in (HERE / "data").glob("*/g*") if len(list(p.glob("l3cal*.json"))) == 3)
cache = HERE / "session_predictions.json"
done = json.loads(cache.read_text()) if cache.exists() else {}
todo = [p for p in sessions if f"{p.parent.name}/{p.name}" not in done]
if todo:
    jobs, idx = [], []
    for p in todo:
        for k in (1, 2, 3):
            m = TwinModel.fit(Calibration.from_dict(json.load(open(p / f"l3cal{k}.json"))))
            for s in scs:
                w = Workload(s["input_len"], s["output_len"], s["dist"], burstiness=s.get("burstiness", 1.0))
                jobs.append((m, EngineSpec(), w, s["slo_ttft"], s["slo_tpot"],
                             {"seeds": (0, 1), "n_requests": 1500, "token_offset": 31}))  # fmt: skip
                idx.append((f"{p.parent.name}/{p.name}", k, s["key"]))
    for (sid, k, key), v in zip(idx, predict_many(jobs)):
        done.setdefault(sid, {}).setdefault(key, {})[str(k)] = v
    cache.write_text(json.dumps(done, indent=1) + "\n")

rows = []
for p in sessions:
    sid = f"{p.parent.name}/{p.name}"
    pr = done[sid]
    med = {key: st.median(pr[key].values()) for key in truth}
    b = st.mean(math.log(med[key] / truth[key]) for key in truth)
    within = st.mean(st.pstdev([math.log(v) for v in pr[key].values()]) for key in truth)
    anc = truth_in_dir(str(p / "runs"), "R8")
    a = math.log(anc / truth["R8"]) if anc else None
    rows.append({"session": sid, "round": p.parent.name, "bias": b, "within_sd": within, "r8": anc, "anchor": a,
                 "pred": med})  # fmt: skip
print("| session | bias b_s | within-session SD | R8 measured | anchor a_s |\n|---|---|---|---|---|")
for r in rows:
    an = f"{r['r8']:.2f} | {r['anchor']:+.3f}" if r["anchor"] is not None else "— | —"
    print(f"| {r['session']} | {r['bias']:+.3f} | {r['within_sd']:.3f} | {an} |")
bs = [r["bias"] for r in rows]
if len(bs) > 1:
    rounds = sorted({r["round"] for r in rows})
    rm = {x: st.mean(r["bias"] for r in rows if r["round"] == x) for x in rounds}
    gpu_sd = st.mean(st.stdev([r["bias"] for r in rows if r["round"] == x]) for x in rounds
                     if sum(r["round"] == x for r in rows) > 1)  # fmt: skip
    print(f"\nsessions {len(bs)}; mean bias {st.mean(bs):+.3f}; SD of b_s {st.stdev(bs):.3f} (H1: >= 0.03)")
    print(f"between GPUs within a round SD {gpu_sd:.3f}; round means {', '.join(f'{x} {v:+.3f}' for x, v in rm.items())}")
    print(f"within-session (cal-to-cal) SD, mean {st.mean(r['within_sd'] for r in rows):.3f}")
    pairs = [(r["bias"], r["anchor"]) for r in rows if r["anchor"] is not None]
    if len(pairs) > 2:
        x, y = zip(*pairs)
        print(f"corr(b_s, a_s) = {st.correlation(x, y):.2f} over {len(pairs)} sessions (H2: > 0.5); "
              f"SD of a_s {st.stdev(y):.3f}")  # fmt: skip
    print(f"00:03 session b = -0.103 lies at rank {sum(b < -0.103 for b in bs)}/{len(bs)} from the bottom")
(HERE / "sessions.json").write_text(json.dumps(rows, indent=1) + "\n")
