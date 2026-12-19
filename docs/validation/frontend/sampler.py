"""Every second: CPU% of each vLLM / load-generator process (from /proc), and the engine's steps
per second and running count (from /metrics). Usage: python3 sampler.py PORT OUT"""

import os
import sys
import time
import urllib.request

PORT, OUT = sys.argv[1], sys.argv[2]
HZ = os.sysconf("SC_CLK_TCK")


def procs():
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            st = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if "EngineCore" in cmd or "vllm serve" in cmd or "multiprocessing.spawn" in cmd or "kvscope tune" in cmd:
            tag = ("engine" if "EngineCore" in cmd else "api" if "vllm serve" in cmd
                   else "client" if "multiprocessing.spawn" in cmd else "tune")  # fmt: skip
            out[p] = (tag, int(st[11]) + int(st[12]))
    return out


def metrics():
    try:
        txt = urllib.request.urlopen(f"http://localhost:{PORT}/metrics", timeout=2).read().decode()
    except OSError:
        return None, None
    steps = run = 0.0
    for line in txt.splitlines():
        if line.startswith("vllm:iteration_tokens_total_count"):
            steps += float(line.split()[-1])
        elif line.startswith("vllm:num_requests_running"):
            run += float(line.split()[-1])
    return steps, run


prev, (ps, _), pt = procs(), metrics(), time.time()
with open(OUT, "w") as f:
    while True:
        time.sleep(1.0)
        cur, (s, run), t = procs(), metrics(), time.time()
        dt = t - pt
        cpu = {}
        for p, (tag, ticks) in cur.items():
            if p in prev:
                cpu.setdefault(tag, []).append(100.0 * (ticks - prev[p][1]) / HZ / dt)
        sps = (s - ps) / dt if s is not None and ps is not None else -1
        top = {k: round(max(v), 1) for k, v in cpu.items()}
        tot = {k: round(sum(v), 1) for k, v in cpu.items()}
        f.write(f"{time.strftime('%T')} steps/s {sps:7.1f} running {run} max% {top} sum% {tot}\n")
        f.flush()
        prev, ps, pt = cur, s, t
