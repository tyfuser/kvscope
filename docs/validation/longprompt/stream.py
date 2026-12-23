"""Open-loop Poisson load with token-id prompts, streaming, recording every token's arrival time.
Usage: python3 stream.py PORT MODEL RATE SECONDS PROMPT_TOKENS OUTPUT_TOKENS OUT [SEED]
Writes OUT (JSON lines, one per request: t0, token times relative to the run's start)."""

import asyncio
import json
import random
import sys
import time

import aiohttp

PORT, MODEL, RATE, SECS, PT, OT, OUT = sys.argv[1:8]
RATE, SECS, PT, OT = float(RATE), float(SECS), int(PT), int(OT)
rng = random.Random(int(sys.argv[8]) if len(sys.argv) > 8 else 0)


async def one(session, t_start, rec):
    ids = [rng.randrange(1000, 30000) for _ in range(PT)]  # random ids: no prefix-cache hits
    body = {"model": MODEL, "prompt": ids, "max_tokens": OT, "ignore_eos": True, "stream": True, "temperature": 0}
    rec["t0"] = time.perf_counter() - t_start
    rec["tok"] = []
    async with session.post(f"http://localhost:{PORT}/v1/completions", json=body) as r:
        async for line in r.content:
            if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                rec["tok"].append(time.perf_counter() - t_start)


async def main():
    recs, tasks = [], []
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as s:
        t_start = time.perf_counter()
        t = 0.0
        while True:
            t += rng.expovariate(RATE)
            if t > SECS:
                break
            await asyncio.sleep(max(0.0, t - (time.perf_counter() - t_start)))
            rec = {"sched": t}
            recs.append(rec)
            tasks.append(asyncio.create_task(one(s, t_start, rec)))
        await asyncio.gather(*tasks, return_exceptions=True)
    with open(OUT, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


asyncio.run(main())
