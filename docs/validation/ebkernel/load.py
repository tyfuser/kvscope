"""Closed loop at a fixed concurrency; throughput and latency from the server's own counters.
Usage: python3 load.py URL OUT.jsonl TAG CONCURRENCY WARM_S WINDOW_S  (two windows)
Lengths as in the paper's runs: random tokens, uniform in 0.5-1.5x of 512 in / 256 out."""

import asyncio
import json
import os
import random
import sys
import time

import aiohttp

url, out, tag = sys.argv[1:4]
conc, warm, win = int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
L_IN, L_OUT = int(os.environ.get("L_IN", 512)), int(os.environ.get("L_OUT", 256))
rng = random.Random(7)
KEYS = ["prompt_tokens_total", "generation_tokens_total", "request_success_total", "num_preemptions_total",
        "time_to_first_token_seconds_sum", "time_to_first_token_seconds_count",
        "request_time_per_output_token_seconds_sum", "request_time_per_output_token_seconds_count",
        "num_requests_running", "num_requests_waiting", "iteration_tokens_total_count"]  # fmt: skip


async def metrics(s):
    async with s.get(url + "/metrics") as r:
        text = await r.text()
    m = dict.fromkeys(KEYS, 0.0) | {"t": time.perf_counter()}
    for x in text.splitlines():
        name = x.split("{")[0].removeprefix("vllm:")
        if name in KEYS:
            m[name] += float(x.rsplit(" ", 1)[1])
    c = os.environ.get("EB_COUNTS")
    if c and os.path.exists(c):
        m["steps"] = json.load(open(c))
    return m


async def main():
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=None)
    ) as s:
        async with s.get(url + "/v1/models") as r:
            model = (await r.json())["data"][0]["id"]

        async def worker():
            while True:
                n = rng.randint(L_IN // 2, L_IN * 3 // 2)
                body = {"model": model, "prompt": [rng.randint(1000, 90000) for _ in range(n)],
                        "max_tokens": rng.randint(L_OUT // 2, L_OUT * 3 // 2), "ignore_eos": True, "temperature": 0}  # fmt: skip
                async with s.post(url + "/v1/completions", json=body) as r:
                    assert r.status == 200, await r.text()
                    await r.read()

        ws = [asyncio.create_task(worker()) for _ in range(conc)]
        await asyncio.sleep(warm)
        ms = [await metrics(s)]
        for _ in range(2):
            await asyncio.sleep(win)
            assert not any(w.done() for w in ws), [w.exception() for w in ws if w.done()][:1]
            ms.append(await metrics(s))
        row = {"tag": tag, "conc": conc, "windows": []}
        for a, b in zip(ms, ms[1:]):
            d = {k: b[k] - a[k] for k in KEYS}
            dt = b["t"] - a["t"]
            row["windows"].append({
                "req_s": d["request_success_total"] / dt, "out_tok_s": d["generation_tokens_total"] / dt,
                "in_tok_s": d["prompt_tokens_total"] / dt, "preempt": d["num_preemptions_total"],
                "ttft_s": d[KEYS[4]] / max(1, d[KEYS[5]]), "tpot_ms": 1e3 * d[KEYS[6]] / max(1, d[KEYS[7]]),
                "running": b["num_requests_running"], "waiting": b["num_requests_waiting"],
                "steps_s": d["iteration_tokens_total_count"] / dt,
                "step_kinds": {k: b["steps"][k] - a["steps"][k] for k in b["steps"]} if "steps" in a and "steps" in b else None,
            })  # fmt: skip
        print(json.dumps(row), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        os._exit(0)


asyncio.run(main())
