"""Decode steps with and without arrivals mixed in. B long background streams decode; short
prompts are injected open-loop at a fixed rate, so most steps also prefill. The step time is the
engine's own (step counter over the window) and the background streams' median token gap.
Tests whether a mixed step slows the decode part itself, by more at a larger batch.
Usage: python3 mixrate.py URL OUT"""

import json
import random
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from kvscope.twin import _STEP_HIST, _hist_totals, _prompt, _running_now, stream_times

url, out = sys.argv[1], sys.argv[2]
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
rng = random.Random(0)
res = []


def one(batch, ctx, inj_len, inj_rate, n_out=1500):
    bg = [(_prompt(ctx, rng), n_out) for _ in range(batch)]
    results = [None] * batch
    pool = ThreadPoolExecutor(max_workers=batch + 64)
    futs = [pool.submit(stream_times, url, model, p, n) for p, n in bg]
    t0 = time.time()
    while (_running_now(url) or 0) < batch and time.time() - t0 < 120:
        time.sleep(0.2)
    time.sleep(2.0)
    stop = threading.Event()

    def inject():
        k = 0
        while not stop.is_set() and inj_rate > 0:
            pool.submit(stream_times, url, model, _prompt(inj_len, rng), 1)
            k += 1
            time.sleep(rng.expovariate(inj_rate))

    th = threading.Thread(target=inject, daemon=True)
    th.start()
    time.sleep(1.0)
    a = _hist_totals(url, (_STEP_HIST,))[_STEP_HIST]
    ta = time.perf_counter()
    time.sleep(8.0)
    b = _hist_totals(url, (_STEP_HIST,))[_STEP_HIST]
    tb = time.perf_counter()
    run = _running_now(url)
    stop.set()
    th.join()
    for i, f in enumerate(futs):
        results[i] = f.result()
    pool.shutdown(wait=True)
    gaps = []
    for _s, t, _p in results:
        inside = [x for x in t if ta <= x[0] <= tb]
        if len(inside) >= 2 and inside[-1][1] > inside[0][1]:
            gaps.append((inside[-1][0] - inside[0][0]) / (inside[-1][1] - inside[0][1]))
    steps = b[1] - a[1]
    toks = b[0] - a[0]
    row = {"batch": batch, "ctx": ctx, "inj_len": inj_len, "inj_rate": inj_rate, "running": run,
           "engine_step_ms": 1e3 * (tb - ta) / steps if steps else None, "tokens_per_step": toks / steps if steps else None,
           "client_tpot_ms": 1e3 * statistics.median(gaps) if gaps else None}  # fmt: skip
    print(row, flush=True)
    res.append(row)


for batch in (128, 256, 512):
    for inj_len, rate in ((0, 0), (32, 100), (256, 30), (256, 100)):
        one(batch, 730, inj_len, rate)
json.dump(res, open(out, "w"), indent=1)
