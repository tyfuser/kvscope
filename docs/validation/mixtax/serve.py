"""One serving measurement per process; exits without draining, so the server aborts the streams.
python3 serve.py URL OUT.jsonl step BATCH INJ_RATE | rate REQ_PER_S"""

import json
import math
import os
import random
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from kvscope.twin import _STEP_HIST, _hist_totals, _prompt, _running_now, stream_times

url, out, kind = sys.argv[1:4]
args = [float(x) for x in sys.argv[4:]]
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
rng = random.Random(1)
while (_running_now(url) or 0) > 0:
    time.sleep(0.3)
pool = ThreadPoolExecutor(max_workers=2000)
hist = lambda: _hist_totals(url, (_STEP_HIST,))[_STEP_HIST]  # noqa: E731


def window(sec):
    a, ta = hist(), time.perf_counter()
    time.sleep(sec)
    b, tb = hist(), time.perf_counter()
    return {"step_ms": 1e3 * (tb - ta) / max(1, b[1] - a[1]), "tok_s": (b[0] - a[0]) / (tb - ta),
            "running": _running_now(url)}  # fmt: skip


def arrivals(rate, make, stop):
    futs = []
    while not stop.is_set():
        futs.append(pool.submit(stream_times, url, model, *make()))
        time.sleep(rng.expovariate(rate))
    return futs


stop = threading.Event()
if kind == "step":
    batch, rate = int(args[0]), args[1]
    for _ in range(batch):
        pool.submit(stream_times, url, model, _prompt(730, rng), 3000)
    t0 = time.time()
    while (_running_now(url) or 0) < batch and time.time() - t0 < 90:
        time.sleep(0.2)
    time.sleep(1.5)
    if rate:
        threading.Thread(target=arrivals, args=(rate, lambda: (_prompt(32, rng), 1), stop), daemon=True).start()
        time.sleep(1.0)
    row = {"batch": batch, "inj_rate": rate, **window(6.0)}
else:
    rate, sig = args[0], 0.6
    ln = lambda m: max(16, min(4 * m, int(rng.lognormvariate(math.log(m) - sig * sig / 2, sig))))  # noqa: E731
    box = []
    th = threading.Thread(target=lambda: box.extend(arrivals(rate, lambda: (_prompt(ln(384), rng), ln(640)), stop)))
    th.start()
    time.sleep(35.0)
    row = {"rate": rate, **window(20.0)}  # 35-55 s after the start
    stop.set()
    th.join()
    tp = []
    for f in box:
        if f.done() and not f.exception():
            t = f.result()[1]
            if len(t) > 1 and t[-1][1] > t[0][1]:
                tp.append(1e3 * (t[-1][0] - t[0][0]) / (t[-1][1] - t[0][1]))
    row |= {"sent": len(box), "done": len(tp), "tpot_p50_ms": statistics.median(tp) if tp else None}
row["kind"] = kind
print(row, flush=True)
open(out, "a").write(json.dumps(row) + "\n")
os._exit(0)
