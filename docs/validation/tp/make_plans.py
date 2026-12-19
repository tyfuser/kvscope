"""TP pre-registration: plans for Llama-3-8B TP=2 (its own TP=2 calibrations) and Qwen2.5-7B TP=2
(its TP=1 calibrations carried to TP=2 with the link fitted on Llama-3-8B only)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from kvscope.transfer import Link, ModelShape, transfer  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios  # noqa: E402

scen = read_scenarios(str(HERE / "scenarios.jsonl"))
cfg = HERE.parent / "transfer" / "configs"
d = json.loads((HERE / "link_a800.json").read_text())
link = Link(alpha=d["alpha"], busbw=d["busbw"], tau=d["tau"], fitted=True)


def fit(files):
    return [TwinModel.fit(Calibration.from_dict(json.loads(Path(f).read_text()))) for f in files]


say = lambda m: print(m, flush=True)  # noqa: E731
l3 = [str(HERE / "fit" / f"l3tp2cal{k}.json") for k in (1, 2, 3)]
plan = make_plan(fit(l3), EngineSpec(), scen, l3, "Meta-Llama-3-8B-Instruct TP=2", say)
(HERE / "plan_l3tp2.json").write_text(json.dumps(plan, indent=1) + "\n")

q7 = [str(HERE / "fit" / f"q7cal{k}.json") for k in (1, 2, 3)]
shape = ModelShape.from_config(str(cfg / "7b.json"))
models = [transfer(m, shape, shape, src_tp=1, dst_tp=2, link=link) for m in fit(q7)]
print("Qwen2.5-7B TP=2 predicted KV tokens:", [round(m.kv_tokens) for m in models], flush=True)
plan = make_plan(models, EngineSpec(), scen, q7, "Qwen2.5-7B-Instruct TP=2 (from TP=1)", say)
(HERE / "plan_q7tp2.json").write_text(json.dumps(plan, indent=1) + "\n")

# Reference only, in-sample (the link was fitted on these servers): Llama TP=1 -> TP=2.
rc = [str(HERE.parent / "profile" / "recal" / f"l3cal{k}.json") for k in (1, 2, 3)]
l3s = ModelShape.from_config(str(cfg / "l3.json"))
models = [transfer(m, l3s, l3s, src_tp=1, dst_tp=2, link=link) for m in fit(rc)]
print("Llama-3-8B TP=2 KV tokens: from TP=1", [round(m.kv_tokens) for m in models],
      "measured", [round(m.kv_tokens) for m in fit(l3)], flush=True)  # fmt: skip
plan = make_plan(models, EngineSpec(), scen, rc, "Llama-3-8B TP=2 (from TP=1, in-sample link)", say)
(HERE / "plan_l3tp2_from_tp1.json").write_text(json.dumps(plan, indent=1) + "\n")
