"""Post-hoc, not a validation: the A800 -> RTX 5090 transfer with the corrected datasheet figure
(209.5 TFLOPS), and the naive baseline (A800 predictions used unchanged), scored against the
RTX 5090 truths already measured. Run from the repository root."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = HERE.parent
sys.path.insert(0, str(V.parents[1] / "src"))
from kvscope.transfer import ModelShape, transfer  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios, truth_in_dir  # noqa: E402

cfg = V / "transfer" / "configs"
A800 = {
    "l3": ([V / "profile" / "recal" / f"l3cal{k}.json" for k in (1, 2, 3)], cfg / "l3.json"),
    "q7": ([V / "tp" / "fit" / f"q7cal{k}.json" for k in (1, 2, 3)], cfg / "7b.json"),
    "q15": ([V / "window" / f"v2cal{k}_15b.json" for k in (1, 2, 3)], cfg / "15b.json"),
}
quiet = lambda m: None  # noqa: E731
out = {}
for tag, (files, conf) in A800.items():
    scen = read_scenarios(str(V / "rtx5090" / f"scenarios_{tag}.jsonl"))
    fitted = [TwinModel.fit(Calibration.load(str(f))) for f in files]
    shape = ModelShape.from_config(str(conf))
    for kind, models in (("naive", fitted), ("v2", [transfer(m, shape, shape, "A800", "RTX5090") for m in fitted])):
        plan = make_plan(models, EngineSpec(), scen, [str(f) for f in files], tag, quiet)
        for sc in plan["scenarios"]:
            truth = truth_in_dir(str(V / "rtx5090" / "runs" / tag), sc["key"])
            out.setdefault(kind, []).append((tag, sc["key"], sc["predicted"], truth))
for kind, rows in out.items():
    errs = [p / t - 1 for _tag, _k, p, t in rows]
    print(f"{kind}: MAE {sum(map(abs, errs)) / len(errs):.1%}, bias {sum(errs) / len(errs):+.1%}")
    for (tag, k, p, t), e in zip(rows, errs):
        print(f"  {tag:4} {k} {p:6.2f} {t:6.2f} {e:+.1%}")
(HERE / "posthoc_5090.json").write_text(json.dumps(out, indent=1) + "\n")
