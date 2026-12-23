"""Like sampler.py, plus GPU utilization and SM clock, and the busiest threads of the engine core.
Usage: python3 sampler2.py PORT OUT"""

import os
import subprocess
import sys
import time
import urllib.request

PORT, OUT = sys.argv[1], sys.argv[2]
HZ = os.sysconf("SC_CLK_TCK")


def engine_pid():
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                if b"EngineCore" in open(f"/proc/{p}/cmdline", "rb").read():
                    return p
            except OSError:
                pass


def threads(pid):
    out = {}
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            try:
                st = open(f"/proc/{pid}/task/{t}/stat").read()
                name = st.split("(", 1)[1].rsplit(")", 1)[0]
                f = st.rsplit(")", 1)[1].split()
                out[t] = (name, int(f[11]) + int(f[12]))
            except OSError:
                pass
    except OSError:
        pass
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


pid = None
prev, ps, pt = {}, None, time.time()
with open(OUT, "w") as f:
    while True:
        time.sleep(1.0)
        pid = pid or engine_pid()
        cur = threads(pid) if pid else {}
        s, run = metrics()
        t = time.time()
        dt = t - pt
        busy = sorted(
            ((100.0 * (v[1] - prev[k][1]) / HZ / dt, v[0]) for k, v in cur.items() if k in prev), reverse=True
        )
        try:
            g = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,power.draw", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=5).stdout.strip()  # fmt: skip
        except Exception:
            g = "?"
        sps = (s - ps) / dt if s is not None and ps is not None else -1
        f.write(f"{time.strftime('%T')} steps/s {sps:6.1f} running {run} gpu [{g}] engine threads "
                f"{[(round(c), n) for c, n in busy[:3]]}\n")  # fmt: skip
        f.flush()
        prev, ps, pt = cur, s, t
