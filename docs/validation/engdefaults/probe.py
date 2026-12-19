"""Diagnosis probe, run on the GPU host against an idle vLLM server: step times the
calibration does not measure, next to what the twin fitted from that server's calibration
predicts for them.
  A. decode alone at batches past 256 (short context): the calibration stops at 256 and
     the twin extrapolates;
  B. one injected prompt beside B background streams with ~1000-token contexts, B = 16..512:
     the calibration measures this at B = 16 and 32 only; the twin adds the parts.
Usage: python3 probe.py URL CAL.json OUT.json"""

import json
import random
import statistics
import sys
import time

from kvscope.twin import (
    Calibration,
    TwinModel,
    _Client,
    _decode_point,
    _mixed_points,
    _prompt,
    fetch_model,
    stream_completion,
)

url, calf, outf = sys.argv[1:4]
base = url.rstrip("/")
model_name = fetch_model(base)
m = TwinModel.fit(Calibration.load(calf))
client = _Client(base, model_name, stream_completion, 300.0)
rng = random.Random(time.time_ns())
out = {"decode": [], "mixed": []}
client_burst = [client(_prompt(64, rng), 16) for _ in range(4)]  # warm-up

for b in (128, 256, 384, 512, 768):
    p = _decode_point(client, base, b, 32, 384, rng)
    row = {
        "batch": b,
        "running_max": p.running_max,
        "engine_step": p.engine_step,
        "tpot": p.tpot,
        "twin": m.decode(min(b, p.running_max or b)),
    }
    out["decode"].append(row)
    print("A", row, flush=True)
    if p.running_max and p.running_max < 0.75 * b:
        break

for b in (16, 64, 128, 256, 512):
    step = m.decode(b)
    pts = _mixed_points(base, model_name, b, [1024], rng, int(min(20000, max(300, 8.0 / max(step, 1e-4)))), 1024)
    for p in pts:
        ctx = p.context * p.batch
        cc = m.ctx_cost_at(p.batch) if m.ctx_cost_table else m.ctx_cost
        dec = m.decode_scale * (m.decode(p.batch) + cc * ctx)
        pre = m.prefill_scale * (m.prefill(p.prefill_tokens, 1, 0.0, p.prefill_tokens**2 / 2) + m.ctx_mixed * ctx)
        row = {
            "batch": p.batch,
            "context": p.context,
            "prefill": p.prefill_tokens,
            "step": p.step,
            "base": p.base,
            "twin_base": dec,
            "twin_step": dec + pre,
        }
        out["mixed"].append(row)
        print("B", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

json.dump(out, open(outf, "w"), indent=1)
print("PROBE-DONE", statistics.mean(r["step"] / r["twin_step"] for r in out["mixed"]) if out["mixed"] else None)
