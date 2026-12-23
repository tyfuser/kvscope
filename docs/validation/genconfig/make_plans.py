"""Predictions for both arms from their own calibrations, written before any truth is measured."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios  # noqa: E402

scen = read_scenarios(str(HERE / "scenarios.jsonl"))
for arm in ("a", "b"):
    files = [HERE / "cal" / f"{arm}cal{k}.json" for k in (1, 2, 3)]
    models = [TwinModel.fit(Calibration.load(str(f))) for f in files]
    plan = make_plan(models, EngineSpec(), scen, [str(f) for f in files], f"Qwen2.5-7B arm {arm}", print)
    (HERE / f"plan_{arm}.json").write_text(json.dumps(plan, indent=1) + "\n")
