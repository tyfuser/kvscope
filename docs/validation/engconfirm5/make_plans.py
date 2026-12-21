"""Predictions for one target from its own three calibrations per model, written on the host
right after calibrating and before any truth (night.sh logs their sha256).
  plan_A_<m>.json: the twin with the mixed-step per-sequence cost (TwinModel.mix_seq_table,
                   KVSCOPE_MIX_SEQ=1). The truth sweeps are centred on these, and soft scenarios
                   (`soft` in the plan) are measured 4 times.
  plan_B_<m>.json: the same calibrations fitted without it: the default twin, as engconfirm4's A.
  plan_C_<m>.json: amendment (README): the default twin simplified, with neither ctx_ref nor the
                   per-batch context cost (ctx_cost_table), one context cost for every batch.
Usage: python3 make_plans.py DIR   (DIR holds cal/)"""

import dataclasses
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
    tw.MIX_SEQ = name == "A"
    tw.CTX_REF = name != "C"
    files = [OUT / "cal" / f"{tag}cal{k}.json" for k in (1, 2, 3)]
    models = [TwinModel.fit(Calibration.load(str(f))) for f in files]
    if name == "C":
        models = [dataclasses.replace(m, ctx_cost_table=[]) for m in models]
    scen = read_scenarios(str(HERE / f"scenarios_{tag}.jsonl"))
    plan = make_plan(models, EngineSpec(), scen, [str(f) for f in files], f"{NAMES[tag]} on {OUT.name} ({name})", None)
    (OUT / f"plan_{name}_{tag}.json").write_text(json.dumps(plan, indent=1) + "\n")
    return f"{name} {tag} " + " ".join(
        f"{s['key']} {s['predicted']:.2f}{'(soft)' if s['soft'] else ''}" for s in plan["scenarios"]
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        for line in ex.map(one, [(t, n) for t in NAMES for n in ("A", "B", "C")]):
            print(line, flush=True)
