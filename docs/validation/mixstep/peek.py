"""Post-hoc look: predictions from the new calibrations against the engconfirm and engconfirm2
truths for one target and model. Usage: python peek.py TAG MODEL"""

import dataclasses
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parents[2] / "src"))
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios, truth_from_reports  # noqa: E402

tag, mod = sys.argv[1], sys.argv[2]
files = sorted(str(f) for f in (H / tag / "cal").glob(f"{mod}cal[123].json"))
models = [TwinModel.fit(Calibration.load(f)) for f in files]
for m in models:
    print("mix_ctx_table ns/token", [(int(b), round(y * 1e9, 1)) for b, y in m.mix_ctx_table])
base = [dataclasses.replace(m, mix_ctx_table=[]) for m in models]
V = H.parent
for r in ("engconfirm", "engconfirm2"):
    plan = make_plan(models, EngineSpec(), read_scenarios(str(V / r / f"scenarios_{mod}.jsonl")), files, mod, None)
    p0 = {
        x["key"]: x["predicted"]
        for x in make_plan(base, EngineSpec(), read_scenarios(str(V / r / f"scenarios_{mod}.jsonl")), files, mod, None)[
            "scenarios"
        ]
    }
    old = {x["key"]: x["predicted"] for x in json.load(open(V / r / tag / f"plan_A_{mod}.json"))["scenarios"]}
    for s in plan["scenarios"]:
        f = V / r / tag / "runs" / mod / f"{s['key']}_s1.json"
        if not f.exists():
            continue
        t = truth_from_reports([str(f)])
        print(f"{r:11s} {s['key']} truth {t:6.2f}  new {s['predicted']:6.2f} ({100 * (s['predicted'] / t - 1):+5.1f}%)"
              f"  without {p0[s['key']]:6.2f} ({100 * (p0[s['key']] / t - 1):+5.1f}%)")  # fmt: skip
