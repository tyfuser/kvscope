"""RTX 5090 pre-registration: predictions from the 5090's own calibrations (primary), and from
the A800 calibrations carried over with --gpu RTX5090 (secondary, experimental)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from kvscope.transfer import ModelShape, transfer  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios  # noqa: E402

say = lambda m: print(m, flush=True)  # noqa: E731
cfg = HERE.parent / "transfer" / "configs"
MODELS = {  # tag: (served name, scenarios, A800 calibrations for the transfer, config)
    "l3": ("Meta-Llama-3-8B-Instruct", "scenarios_l3.jsonl",
           [HERE.parent / "profile" / "recal" / f"l3cal{k}.json" for k in (1, 2, 3)], cfg / "l3.json"),
    "q7": ("Qwen2.5-7B-Instruct", "scenarios_q7.jsonl",
           [HERE.parent / "tp" / "fit" / f"q7cal{k}.json" for k in (1, 2, 3)], cfg / "7b.json"),
    "q15": ("Qwen2.5-1.5B-Instruct", "scenarios_q15.jsonl",
            [HERE.parent / "window" / f"v2cal{k}_15b.json" for k in (1, 2, 3)], cfg / "15b.json"),
}  # fmt: skip


def fit(files):
    return [TwinModel.fit(Calibration.load(str(f))) for f in files]


for tag, (name, scen_file, a800, conf) in MODELS.items():
    scen = read_scenarios(str(HERE / scen_file))
    own = [HERE / "cal" / f"{tag}cal{k}.json" for k in (1, 2, 3)]
    plan = make_plan(fit(own), EngineSpec(), scen, [str(f) for f in own], f"{name} on RTX 5090", say)
    (HERE / f"plan_{tag}.json").write_text(json.dumps(plan, indent=1) + "\n")
    if a800:
        shape = ModelShape.from_config(str(conf))
        models = [transfer(m, shape, shape, "A800", "RTX5090") for m in fit(a800)]
        plan = make_plan(models, EngineSpec(), scen, [str(f) for f in a800], f"{name}, A800 -> RTX5090", say)
        (HERE / f"plan_{tag}_from_a800.json").write_text(json.dumps(plan, indent=1) + "\n")
