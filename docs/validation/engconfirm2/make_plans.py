"""Predictions for one target from its own three calibrations per model, written on the host
right after calibrating and before any truth (night.sh logs their sha256).
  plan_A_<m>.json: the twin as it is now (decode to the batch cap, the server's own limits; no
                   engine-timed mixed table since engconfirm). The truth sweeps are centred on these.
  plan_B_<m>.json: the twin before the fix, rebuilt from the same calibrations: decode points
                   up to batch 256 only, no engine-timed mixed points, limits 1024/8192.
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


def before_fix(cal: Calibration) -> Calibration:
    return dataclasses.replace(
        cal,
        decode=[p for p in cal.decode if p.batch <= 256],
        mixed=[m for m in cal.mixed if not m.engine],
        batch_cap=0,
        max_batched_tokens=0,
    )


def one(tag: str) -> str:
    files = [OUT / "cal" / f"{tag}cal{k}.json" for k in (1, 2, 3)]
    cals = [Calibration.load(str(f)) for f in files]
    scen = read_scenarios(str(HERE / f"scenarios_{tag}.jsonl"))
    lines = []
    for name, mk in (("A", lambda c: c), ("B", before_fix)):
        models = [TwinModel.fit(mk(c)) for c in cals]
        plan = make_plan(
            models, EngineSpec(), scen, [str(f) for f in files], f"{NAMES[tag]} on {OUT.name} ({name})", None
        )
        (OUT / f"plan_{name}_{tag}.json").write_text(json.dumps(plan, indent=1) + "\n")
        lines.append(f"{name} {tag} " + " ".join(f"{s['key']} {s['predicted']:.2f}" for s in plan["scenarios"]))
    return "\n".join(lines)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        for line in ex.map(one, NAMES):
            print(line, flush=True)
