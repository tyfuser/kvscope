"""Post-hoc, not a validation: re-predict finished rounds with the engine limits vLLM 0.32
actually picks (max_num_seqs 256, max_num_batched_tokens 2048 on GPUs under 70 GiB), from the
same calibrations, and score against the truths already measured. Run from the repository root."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

V = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V.parents[1] / "src"))
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios, truth_from_reports  # noqa: E402

TAGS = ("l3", "q7", "q15")
# round -> (cal dir, scenario dir, truth path pattern)
ROUNDS = {
    "rtx5090": (V / "rtx5090/cal", V / "rtx5090", V / "rtx5090/runs/{m}/{k}_s1.json"),
    "5880": (V / "gpus2/5880/cal", V / "gpus2", V / "gpus2/5880/runs/{m}/{k}_s1.json"),
    "pro5000": (V / "gpus2/pro5000/cal", V / "gpus2", V / "gpus2/pro5000/runs/{m}/{k}_s1.json"),
}
SPECS = {"1024/8192": (1024, 8192), "256/2048": (256, 2048), "256/8192": (256, 8192), "1024/2048": (1024, 2048)}


def one(job):
    rnd, m, sname = job
    cal, sc, _ = ROUNDS[rnd]
    files = [str(cal / f"{m}cal{k}.json") for k in (1, 2, 3)]
    models = [TwinModel.fit(Calibration.load(f)) for f in files]
    plan = make_plan(
        models, EngineSpec(*SPECS[sname]), read_scenarios(str(sc / f"scenarios_{m}.jsonl")), files, m, None
    )
    return job, {s["key"]: s["predicted"] for s in plan["scenarios"]}


if __name__ == "__main__":
    jobs = [(r, m, s) for r in ROUNDS for m in TAGS for s in SPECS]
    out = {}
    with ProcessPoolExecutor(8) as ex:
        for (r, m, s), pred in ex.map(one, jobs):
            for k, p in pred.items():
                truth = truth_from_reports([str(ROUNDS[r][2]).format(m=m, k=k)])
                out.setdefault(r, {}).setdefault(s, {})[f"{m} {k}"] = [round(p, 3), truth]
    (Path(__file__).parent / "posthoc.json").write_text(json.dumps(out, indent=1) + "\n")
    for r, d in out.items():
        for s, pts in d.items():
            e = [p / t - 1 for p, t in pts.values()]
            pm = {
                m: sum(abs(p / t - 1) for k, (p, t) in pts.items() if k.startswith(m + " "))
                / sum(1 for k in pts if k.startswith(m + " "))
                for m in TAGS
            }
            print(
                f"{r:8s} {s:10s} MAE {sum(map(abs, e)) / len(e) * 100:5.1f}  bias {sum(e) / len(e) * 100:+5.1f}  "
                + " ".join(f"{m} {v * 100:.1f}" for m, v in pm.items()),
                flush=True,
            )
