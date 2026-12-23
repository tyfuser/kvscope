"""Predictions for the rematch scenarios R1-R8 from the 2026-12-15 12:37 Llama calibrations, which
measure context cost at batch 8, 32 and 128: per-batch context cost (table) vs one cost (flat)."""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from twin_bench import VARIANTS  # noqa: E402

from kvscope.tune import Workload  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel, predict_many  # noqa: E402

cs = [Calibration.from_dict(json.load(open(HERE / f"l3cal{k}.json"))) for k in (1, 2, 3)]
scs = [json.loads(line) for line in open(HERE.parent / "rematch" / "scenarios.jsonl")]
out: dict = {}
for name, v in (("table", "base"), ("flat", "no_ctx_table")):
    ms = [VARIANTS[v](TwinModel.fit(c), c) for c in cs]
    assert (name == "table") == all(m.ctx_cost_table for m in ms)
    jobs = [(m, EngineSpec(), Workload(s["input_len"], s["output_len"], s["dist"], burstiness=s.get("burstiness", 1.0)),
             s["slo_ttft"], s["slo_tpot"], {"seeds": (0, 1), "n_requests": 1500, "token_offset": 31})
            for s in scs for m in ms]  # fmt: skip
    res = predict_many(jobs)
    out[name] = {s["key"]: round(statistics.median(res[3 * i : 3 * i + 3]), 3) for i, s in enumerate(scs)}
print(json.dumps(out, indent=1))
(HERE / "predictions.json").write_text(json.dumps(out, indent=1) + "\n")
