"""Stage 2: the twin's predictions for one target GPU from its own three calibrations per model,
written on the host right after calibrating and before any truth (night.sh logs their sha256).
Usage: python3 make_own_plans.py DIR   (DIR holds cal/ and receives plan_own_*.json)"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))  # /data/yifan/src on the hosts
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios  # noqa: E402

OUT = Path(sys.argv[1])
NAMES = {"l3": "Meta-Llama-3-8B-Instruct", "q7": "Qwen2.5-7B-Instruct", "q15": "Qwen2.5-1.5B-Instruct"}


def one(tag: str) -> str:
    files = [OUT / "cal" / f"{tag}cal{k}.json" for k in (1, 2, 3)]
    models = [TwinModel.fit(Calibration.load(str(f))) for f in files]
    scen = read_scenarios(str(HERE / f"scenarios_{tag}.jsonl"))
    plan = make_plan(models, EngineSpec(), scen, [str(f) for f in files], f"{NAMES[tag]} on {OUT.name}", None)
    (OUT / f"plan_own_{tag}.json").write_text(json.dumps(plan, indent=1) + "\n")
    return f"{tag} " + " ".join(f"{s['key']} {s['predicted']:.2f}" for s in plan["scenarios"])


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        for line in ex.map(one, NAMES):
            print(line, flush=True)
