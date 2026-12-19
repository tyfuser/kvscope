"""Predictions for one target from its own three calibrations per model, written on the host
right after calibrating and before any truth (night.sh logs their sha256).
  plan_A_<m>.json: the twin as it is now, with the mixed-step cost per token of decode context
                   from calibration step 6 (mix_ctx_table). The truth sweeps are centred on these.
  plan_B_<m>.json: the same calibrations without that cost: the twin as engconfirm2 tested it.
Usage: python3 make_plans.py DIR   (DIR holds cal/)"""

import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "src", HERE.parents[2] / "src"):  # /data/yifan/src on the hosts, repo src here
    sys.path.insert(0, str(p))
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios  # noqa: E402

OUT = Path(sys.argv[1])
NAMES = {"l3": "Meta-Llama-3-8B-Instruct", "q7": "Qwen2.5-7B-Instruct", "q15": "Qwen2.5-1.5B-Instruct"}


def one(tag: str) -> str:
    files = [OUT / "cal" / f"{tag}cal{k}.json" for k in (1, 2, 3)]
    fitted = [TwinModel.fit(Calibration.load(str(f))) for f in files]
    scen = read_scenarios(str(HERE / f"scenarios_{tag}.jsonl"))
    lines = []
    for name, models in (("A", fitted), ("B", [dataclasses.replace(m, mix_ctx_table=[]) for m in fitted])):
        plan = make_plan(
            models, EngineSpec(), scen, [str(f) for f in files], f"{NAMES[tag]} on {OUT.name} ({name})", None
        )
        (OUT / f"plan_{name}_{tag}.json").write_text(json.dumps(plan, indent=1) + "\n")
        lines.append(f"{name} {tag} " + " ".join(f"{s['key']} {s['predicted']:.2f}" for s in plan["scenarios"]))
    tables = [[(int(b), round(y * 1e9, 1)) for b, y in m.mix_ctx_table] for m in fitted]
    lines.append(f"mix_ctx_table {tag} (ns/token) {tables}")
    return "\n".join(lines)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        for line in ex.map(one, NAMES):
            print(line, flush=True)
