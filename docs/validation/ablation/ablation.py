"""Ablation and baselines, a backtest (not a validation): every measured scenario whose
calibrations are in the repo, re-predicted from those same calibrations.

Ablations: the default twin with one part removed after fitting (or, for ctx_ref, fitted
without it); everything else unchanged.
Baselines: the same calibrated costs, no simulator:
  throughput  1 / (prefill(input) + output x step(B) / B), at the largest batch B whose decode
              step meets the TPOT SLO and whose KV fits: the back-of-envelope capacity
  decode_only B / (output x step(B)): the same, ignoring prefill
Writes ablation.json. Usage: python3 ablation.py [--jobs N]"""

import dataclasses
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
V = H.parent
sys.path.insert(0, str(V.parents[1] / "src"))
sys.path.insert(0, str(V / "overpred"))
from backtest import PLANS, cal_files  # noqa: E402

import kvscope.twin as tw  # noqa: E402
from kvscope.tune import Workload  # noqa: E402
from kvscope.validation import truth_in_dir  # noqa: E402

TWIN_VARIANTS = {
    "full": {},
    "no_ctx_ref": {"refit_ctx_ref": False},  # decode context charged twice (before 2026-12-20)
    "no_ctx_table": {"ctx_cost_table": []},  # one context cost for every batch
    "no_mixed": {"ctx_mixed": 0.0, "mix_ctx_table": [], "mix_table": []},  # mixed step = decode + prefill
    "no_prefill_table": {"prefill_table": []},  # prefill linear in tokens
    "no_frontend": {"frontend": 0.0, "frontend_per_token": 0.0, "fe_req": 0.0, "fe_tok": 0.0, "fe_step": 0.0,
                    "fe_gen": 0.0, "cpu_step_per_seq": 0.0},  # no API-server / CPU time  # fmt: skip
}
# Simplified twins: several weak parts removed together (simplify.txt)
FE0 = {"frontend": 0.0, "frontend_per_token": 0.0, "fe_req": 0.0, "fe_tok": 0.0, "fe_step": 0.0, "fe_gen": 0.0,
       "cpu_step_per_seq": 0.0}  # fmt: skip
TWIN_VARIANTS.update({
    "simple_ctx": {"ctx_cost_table": [], "refit_ctx_ref": False},
    "simple_ctx_fe": {"ctx_cost_table": [], "refit_ctx_ref": False, **FE0},
    "simple_all": {"ctx_cost_table": [], "refit_ctx_ref": False, "prefill_table": [], **FE0},
})  # fmt: skip
BASELINES = ("throughput", "decode_only")


def fit(files, refit_ctx_ref=True):
    tw.CTX_REF = refit_ctx_ref
    tw.MIX_SEQ = False
    return [tw.TwinModel.fit(tw.Calibration.load(f)) for f in files]


def baseline(m, spec, sc, kind):
    spec = tw.resolve_spec(spec, m)
    n_in, n_out = sc["input_len"], sc["output_len"]
    best = 0.0
    cap = int(min(spec.max_num_seqs or 1024, 1024))
    for b in range(1, cap + 1):
        if b * (n_in + n_out) > m.kv_tokens:
            break
        step = m.decode(b) + m.ctx_term(b, b * (n_in + n_out / 2))
        if step > sc["slo_tpot"]:
            break
        pre = 0.0 if kind == "decode_only" else m.prefill(n_in, 1, 0.0, n_in * n_in / 2)
        best = max(best, 1.0 / (pre + n_out * step / b))
    return best


def one(job):
    plan_rel, runs_rel, variant = job
    p = V / plan_rel
    if not p.exists():
        return job, None
    plan = json.loads(p.read_text())
    files = cal_files(p, plan)
    if not files:
        return job, None
    mods = dict(TWIN_VARIANTS.get(variant, {}))
    models = fit(files, mods.pop("refit_ctx_ref", True))
    models = [dataclasses.replace(m, **mods) if mods else m for m in models]
    sp = plan.get("spec") or {}
    spec = tw.EngineSpec(sp.get("max_num_seqs", 0), sp.get("max_num_batched_tokens", 0))
    rows = []
    for sc in plan["scenarios"]:
        truth = truth_in_dir(str(V / runs_rel), sc["key"])
        if not truth:
            continue
        if variant in BASELINES:
            pred = statistics.median(baseline(m, spec, sc, variant) for m in models)
        else:
            w = Workload(sc["input_len"], sc["output_len"], sc.get("dist", "fixed"),
                         burstiness=sc.get("burstiness", 1.0), prefix_len=sc.get("prefix_len", 0),
                         prefix_groups=sc.get("prefix_groups", 1))  # fmt: skip
            caps = tw.predict_capacities(models, spec, w, sc["slo_ttft"], sc["slo_tpot"], target=sc.get("target", 0.9),
                                         seeds=(0, 1), n_requests=1500, token_offset=31)  # fmt: skip
            pred = statistics.median(caps)
        rows.append({"plan": plan_rel, "key": sc["key"], "truth": truth, "pred": pred})
    return job, rows


def mae(e):
    return 100 * sum(map(abs, e)) / len(e) if e else float("nan")


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
    variants = list(TWIN_VARIANTS) + list(BASELINES)
    if "--variants" in sys.argv:
        variants = sys.argv[sys.argv.index("--variants") + 1].split(",")
    jobs = [(p, r, v) for p, r in PLANS for v in variants]
    res = {}
    with ProcessPoolExecutor(n) as ex:
        for (p, _r, v), rows in ex.map(one, jobs):
            if rows:
                res.setdefault(v, {})[p] = rows
    out = {}
    print(f"{'variant':18s} {'n':>4s} {'MAE':>6s} {'median':>7s} {'bias':>7s} {'<=15%':>6s}")
    for v in variants:
        e = [x["pred"] / x["truth"] - 1 for rows in res.get(v, {}).values() for x in rows]
        if not e:
            continue
        out[v] = {"n": len(e), "mae": mae(e), "median": 100 * statistics.median(map(abs, e)),
                  "bias": 100 * statistics.mean(e), "within15": sum(abs(x) <= 0.15 for x in e), "rows": res[v]}  # fmt: skip
        print(f"{v:18s} {len(e):4d} {mae(e):6.1f} {out[v]['median']:7.1f} {out[v]['bias']:+7.1f} {out[v]['within15']:6d}")
    name = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "ablation.json"
    (H / name).write_text(json.dumps(out, indent=1) + "\n")
