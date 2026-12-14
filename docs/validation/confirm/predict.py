"""Both variants' predictions for the confirmation set, same settings as twin_bench.py."""
import json, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
from twin_bench import VARIANTS  # noqa: E402
from kvscope.tune import Workload  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel, predict_many  # noqa: E402

out = {}
for tag, cals in (("l3", "l3cal{}.json"), ("05b", "v2cal{}_05b.json")):
    cs = [Calibration.from_dict(json.load(open(HERE / cals.format(k)))) for k in (1, 2, 3)]
    scs = [json.loads(l) for l in open(HERE / f"scenarios_{tag}.jsonl")]
    for v in ("base", "no_arrival"):
        ms = [VARIANTS[v](TwinModel.fit(c), c) for c in cs]
        jobs = [(m, EngineSpec(), Workload(s["input_len"], s["output_len"], s["dist"], burstiness=s.get("burstiness", 1.0)),
                 s["slo_ttft"], s["slo_tpot"], {"seeds": (0, 1), "n_requests": 1500, "token_offset": 31})
                for s in scs for m in ms]
        res = predict_many(jobs)
        for i, s in enumerate(scs):
            out.setdefault(s["key"], {})[v] = round(statistics.median(res[3 * i: 3 * i + 3]), 3)
print(json.dumps(out, indent=1))
(HERE / "predictions.json").write_text(json.dumps(out, indent=1) + "\n")
