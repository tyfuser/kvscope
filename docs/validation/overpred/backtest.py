"""Backtest, not a validation: every measured scenario whose calibrations are in the repo,
re-predicted from those same calibrations by the twin with the mixed-step per-sequence cost
("ref", TwinModel.mix_seq_table) and without it ("old", the twin of engconfirm4's plan A).
Writes backtest.json. Usage: python3 backtest.py"""

import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
V = H.parent
sys.path.insert(0, str(V.parents[1] / "src"))
import kvscope.twin as tw  # noqa: E402
from kvscope.tune import Workload  # noqa: E402
from kvscope.validation import truth_in_dir  # noqa: E402

# (plan, runs directory) for every round predicted from calibrations kept in the repo
PLANS = [
    *[(f"{r}/{b}/plan_A_{m}.json" if r in ("engconfirm3", "engconfirm4") else f"{r}/{b}/plan_{m}.json", f"{r}/{b}/runs/{m}")
      for r in ("engconfirm", "engconfirm2", "engconfirm3", "engconfirm4") for b in ("pro5000", "5880") for m in ("l3", "q7", "q15")],
    *[(f"gpus2/{b}/plan_own_{m}.json", f"gpus2/{b}/runs/{m}") for b in ("pro5000", "5880") for m in ("l3", "q7", "q15")],
    *[(f"rtx5090/plan_{m}.json", f"rtx5090/runs/{m}") for m in ("l3", "q7", "q15")],
    ("confirm/plan_l3.json", "confirm/runs"), ("confirm/plan_05b.json", "confirm/runs"),
    ("rematch/plan.json", "rematch/runs"), ("vidur/plan.json", "vidur/runs"),
    ("prefix/plan.json", "prefix/runs"),
    ("genconfig/plan_a.json", "genconfig/runs_a"), ("genconfig/plan_b.json", "genconfig/runs_b"),
]  # fmt: skip


def cal_files(plan_path: Path, plan: dict):
    out = []
    for c in plan["calibrations"]:
        for d in (plan_path.parent, plan_path.parent / "cal"):
            if (d / c["file"]).exists():
                out.append(str(d / c["file"]))
                break
        else:
            return []
    return out


def one(job):
    plan_rel, runs_rel, variant = job
    tw.MIX_SEQ = variant == "ref"  # off by default; set per job
    p = V / plan_rel
    if not p.exists():
        return job, None
    plan = json.loads(p.read_text())
    files = cal_files(p, plan)
    if not files:
        return job, None
    models = [tw.TwinModel.fit(tw.Calibration.load(f)) for f in files]
    sp = plan.get("spec") or {}
    spec = tw.EngineSpec(sp.get("max_num_seqs", 0), sp.get("max_num_batched_tokens", 0))
    rows = []
    for sc in plan["scenarios"]:
        truth = truth_in_dir(str(V / runs_rel), sc["key"])
        if not truth:
            continue
        w = Workload(sc["input_len"], sc["output_len"], sc.get("dist", "fixed"), burstiness=sc.get("burstiness", 1.0),
                     prefix_len=sc.get("prefix_len", 0), prefix_groups=sc.get("prefix_groups", 1))  # fmt: skip
        caps = tw.predict_capacities(models, spec, w, sc["slo_ttft"], sc["slo_tpot"], target=sc.get("target", 0.9),
                                     seeds=(0, 1), n_requests=1500, token_offset=31)  # fmt: skip
        rows.append({"plan": plan_rel, "key": sc["key"], "truth": truth, "pred": statistics.median(caps),
                     "plan_pred": sc["predicted"]})  # fmt: skip
    return job, rows


def mae(e):
    return 100 * sum(map(abs, e)) / len(e) if e else float("nan")


if __name__ == "__main__":
    jobs = [(p, r, v) for p, r in PLANS for v in ("old", "ref")]
    res = {}
    with ProcessPoolExecutor(4) as ex:
        for (p, _r, v), rows in ex.map(one, jobs):
            if rows:
                res.setdefault(p, {})[v] = rows
    out, allold, allref = {}, [], []
    print(f"{'plan':34s} {'n':>3s} {'old':>6s} {'ref':>6s} {'bias old':>9s} {'bias ref':>9s}  (old vs recorded plan)")
    for p, d in res.items():
        if "old" not in d or "ref" not in d:
            continue
        eo = [x["pred"] / x["truth"] - 1 for x in d["old"]]
        er = [x["pred"] / x["truth"] - 1 for x in d["ref"]]
        drift = max(abs(x["pred"] / x["plan_pred"] - 1) for x in d["old"])
        allold += eo
        allref += er
        out[p] = {"n": len(eo), "mae_old": mae(eo), "mae_ref": mae(er), "bias_old": 100 * statistics.mean(eo),
                  "bias_ref": 100 * statistics.mean(er), "rows_old": d["old"], "rows_ref": d["ref"]}  # fmt: skip
        print(f"{p:34s} {len(eo):3d} {mae(eo):6.1f} {mae(er):6.1f} {100 * statistics.mean(eo):+9.1f} "
              f"{100 * statistics.mean(er):+9.1f}  max |old/plan-1| {drift:.1%}")  # fmt: skip
    print(f"ALL {len(allold)}: old {mae(allold):.1f}% (bias {100 * statistics.mean(allold):+.1f}), "
          f"ref {mae(allref):.1f}% (bias {100 * statistics.mean(allref):+.1f})")  # fmt: skip
    (H / "backtest.json").write_text(json.dumps(out, indent=1) + "\n")
