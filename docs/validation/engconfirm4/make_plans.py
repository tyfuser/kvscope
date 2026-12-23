"""Predictions for one target from its own three calibrations per model, written on the host
right after calibrating and before any truth (night.sh logs their sha256).
  plan_A_<m>.json: the twin as it is now: the decode context cost charged only beyond the
                   context the decode table already holds (TwinModel.ctx_ref). The truth sweeps
                   are centred on these, and soft scenarios (`soft` in the plan) are measured 4 times.
  plan_B_<m>.json: the same calibrations fitted with CTX_REF off: the twin engconfirm3 tested.
Usage: python3 make_plans.py DIR   (DIR holds cal/)"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "src", HERE.parents[2] / "src"):  # /data/yifan/src on the hosts, repo src here
    sys.path.insert(0, str(p))
import kvscope.twin as tw  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios  # noqa: E402

OUT = Path(sys.argv[1])
NAMES = {"l3": "Meta-Llama-3-8B-Instruct", "q7": "Qwen2.5-7B-Instruct", "q15": "Qwen2.5-1.5B-Instruct"}


def one(job) -> str:
    tag, name = job
    tw.CTX_REF = name == "A"
    files = [OUT / "cal" / f"{tag}cal{k}.json" for k in (1, 2, 3)]
    models = [TwinModel.fit(Calibration.load(str(f))) for f in files]
    scen = read_scenarios(str(HERE / f"scenarios_{tag}.jsonl"))
    plan = make_plan(models, EngineSpec(), scen, [str(f) for f in files], f"{NAMES[tag]} on {OUT.name} ({name})", None)
    (OUT / f"plan_{name}_{tag}.json").write_text(json.dumps(plan, indent=1) + "\n")
    return f"{name} {tag} " + " ".join(
        f"{s['key']} {s['predicted']:.2f}{'(soft)' if s['soft'] else ''}" for s in plan["scenarios"]
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        for line in ex.map(one, [(t, n) for t in NAMES for n in ("A", "B")]):
            print(line, flush=True)
