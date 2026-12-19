"""Closed-burst decode at a large batch: every prompt the same length vs lengths drawn lognormal
(sigma 0.6, clipped to [1/4, 4] x mean, as Workload does) with the same mean. Same output length.
Tests whether uneven contexts in one batch make the decode step slower than even ones.
Usage: python3 spread.py URL OUT"""

import json
import math
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from kvscope.twin import _common_window_step, _prompt, stream_times

url, out = sys.argv[1], sys.argv[2]
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
rng = random.Random(0)


def lengths(n, mean, spread):
    if not spread:
        return [mean] * n
    mu = math.log(mean) - 0.18  # sigma 0.6: mean of lognormal = exp(mu + sigma^2/2)
    return [int(min(4 * mean, max(mean / 4, rng.lognormvariate(mu, 0.6)))) for _ in range(n)]


res = []
for b, mean in ((256, 730), (512, 730), (512, 1400), (1024, 730)):
    for spread in (False, True):
        lens = lengths(b, mean, spread)
        jobs = [(_prompt(n, rng), 200) for n in lens]
        with ThreadPoolExecutor(max_workers=b) as pool:
            runs = list(pool.map(lambda j: stream_times(url, model, j[0], j[1]), jobs))
        step, ptoks = _common_window_step(runs)
        row = {"batch": b, "mean_prompt": ptoks, "max_prompt": max(lens), "spread": spread, "tpot_ms": step * 1e3}
        print(row, flush=True)
        res.append(row)
json.dump(res, open(out, "w"), indent=1)
