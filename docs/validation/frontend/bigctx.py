"""Closed-burst decode steps at large batches, short vs long context, timed as calibration times
them (twin._decode_point: client token gaps and the engine's step counter). Tests whether a
large batch with long contexts costs more than calibration's batch-128 context probe implies.
Usage: python3 bigctx.py URL OUT"""

import json
import random
import sys

from kvscope.tune import _Client, stream_completion
from kvscope.twin import _decode_point

url, out = sys.argv[1], sys.argv[2]
model = json.load(__import__("urllib.request").request.urlopen(url + "/v1/models"))["data"][0]["id"]
client = _Client(url, model, stream_completion, 300.0)
rng = random.Random(0)
res = []
for b, p in ((128, 32), (128, 700), (512, 32), (512, 700), (1024, 32), (1024, 700), (1024, 1400)):
    pt = _decode_point(client, url, b, p, 200, rng)
    row = {"batch": b, "prompt": pt.prompt_tokens, "tpot_ms": pt.tpot * 1e3, "engine_ms": pt.engine_step * 1e3,
           "peak": pt.running_max}  # fmt: skip
    print(row, flush=True)
    res.append(row)
json.dump(res, open(out, "w"), indent=1)
