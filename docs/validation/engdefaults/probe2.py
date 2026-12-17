"""Diagnosis probe 2: the engine-side cost of one prompt prefilled beside B decoding streams,
from vLLM's own prefill-time histogram (scheduled to first token, inside the engine), so that
API-server delivery cannot inflate it. Next to it: the twin's predicted mixed step.
Usage: python3 probe2.py URL CAL.json OUT.json [batches]"""

import json
import random
import statistics
import sys
import threading
import time

from kvscope.twin import _PREFILL_HIST, Calibration, TwinModel, _hist_totals, _prompt, fetch_model, stream_times

url, calf, outf = sys.argv[1:4]
batches = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "16,64,128,256").split(",")]
base = url.rstrip("/")
name = fetch_model(base)
m = TwinModel.fit(Calibration.load(calf))
rng = random.Random(time.time_ns())
out = []


def bg(n_out):
    stream_times(base, name, _prompt(1024, rng), n_out)


for b in batches:
    n_out = int(min(20000, max(400, 12.0 / max(m.decode(b), 1e-4))))
    ths = [threading.Thread(target=bg, args=(n_out,), daemon=True) for _ in range(b)]
    for t in ths:
        t.start()
    time.sleep(3.0 + b * 0.02)  # every background prompt prefilled, steady decode
    eng = []
    for _ in range(5):
        h0 = _hist_totals(base, (_PREFILL_HIST,))[_PREFILL_HIST]
        stream_times(base, name, _prompt(1024, rng), 1)
        time.sleep(0.3)
        h1 = _hist_totals(base, (_PREFILL_HIST,))[_PREFILL_HIST]
        if h1[1] > h0[1]:
            eng.append((h1[0] - h0[0]) / (h1[1] - h0[1]))
    ctx = 1024 + 0.5 * n_out * 0.1  # rough: contexts early in the background's decode
    cc = m.ctx_cost_at(b) if m.ctx_cost_table else m.ctx_cost
    dec = m.decode_scale * (m.decode(b) + cc * b * ctx)
    pre = m.prefill_scale * (m.prefill(1024, 1, 0.0, 1024**2 / 2) + m.ctx_mixed * b * ctx)
    row = {
        "batch": b,
        "engine_prefill": statistics.median(eng) if eng else None,
        "samples": eng,
        "twin_decode": dec,
        "twin_mixed": dec + pre,
    }
    out.append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "samples"}, flush=True)
    for t in ths:
        t.join()

json.dump(out, open(outf, "w"), indent=1)
print("PROBE2-DONE")
