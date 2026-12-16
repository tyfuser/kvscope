"""Pre-registration, stage 1: predictions for two GPUs no kvscope calibration has run on yet,
RTX PRO 5000 Blackwell (72 GB) and RTX 5880 Ada (48 GB, vGPU), from calibrations on other GPUs.

Methods, from each source GPU (A800 and RTX 5090, three calibrations per model each):
  m0  the source's predictions unchanged (the same plan for both targets);
  m1  `transfer` with datasheet roofline ratios (what `--gpu` does);
  m2  speed as on the source, memory of the target: only the KV cache size changes.
Run from the repository root: python3 docs/validation/gpus2/make_transfer_plans.py"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = HERE.parent
sys.path.insert(0, str(V.parents[1] / "src"))
from kvscope.transfer import ModelShape, gpu, transfer  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel  # noqa: E402
from kvscope.validation import make_plan, read_scenarios  # noqa: E402

cfg = V / "transfer" / "configs"
CONF = {"l3": cfg / "l3.json", "q7": cfg / "7b.json", "q15": cfg / "15b.json"}
SOURCES = {  # src: (GPU name, {tag: calibration files})
    "a800": ("A800", {
        "l3": [V / "profile" / "recal" / f"l3cal{k}.json" for k in (1, 2, 3)],
        "q7": [V / "tp" / "fit" / f"q7cal{k}.json" for k in (1, 2, 3)],
        "q15": [V / "window" / f"v2cal{k}_15b.json" for k in (1, 2, 3)]}),
    "5090": ("RTX5090", {t: [V / "rtx5090" / "cal" / f"{t}cal{k}.json" for k in (1, 2, 3)] for t in CONF}),
}  # fmt: skip
TARGETS = {"pro5000": "RTXPRO5000", "5880": "RTX5880ADA"}


def job(args):
    tag, src, method, dst = args
    sname, cals = SOURCES[src]
    files = cals[tag]
    models = [TwinModel.fit(Calibration.load(str(f))) for f in files]
    shape = ModelShape.from_config(str(CONF[tag]))
    if method == "m1":
        models = [transfer(m, shape, shape, sname, TARGETS[dst]) for m in models]
    elif method == "m2":
        f, bw, _gb = gpu(sname)
        same_speed = f"{f},{bw},{gpu(TARGETS[dst])[2]}"
        models = [transfer(m, shape, shape, sname, same_speed) for m in models]
    scen = read_scenarios(str(V / "rtx5090" / f"scenarios_{tag}.jsonl"))
    title = f"{tag} from {sname}, {method}" + (f" -> {TARGETS[dst]}" if dst else "")
    plan = make_plan(models, EngineSpec(), scen, [str(f) for f in files], title, None)
    name = f"plan_{tag}_{src}_{method}" + (f"_{dst}" if dst else "") + ".json"
    (HERE / "plans" / name).write_text(json.dumps(plan, indent=1) + "\n")
    return name, [round(s["predicted"], 2) for s in plan["scenarios"]]


if __name__ == "__main__":
    (HERE / "plans").mkdir(exist_ok=True)
    jobs = [(t, s, "m0", "") for t in CONF for s in SOURCES]
    jobs += [(t, s, m, d) for t in CONF for s in SOURCES for m in ("m1", "m2") for d in TARGETS]
    with ProcessPoolExecutor(8) as ex:
        for name, preds in ex.map(job, jobs):
            print(name, preds, flush=True)
