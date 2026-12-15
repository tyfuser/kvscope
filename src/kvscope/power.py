"""GPU power during a load test, for energy per token: nvidia-smi sampled once a second.

Works when kvscope runs on the GPU host. `gpus` limits it to the server's devices (the
indices nvidia-smi uses); by default every GPU is summed.
"""

from __future__ import annotations

import shutil
import subprocess  # nosec B404
import threading
import time
from typing import List, Optional, Sequence, Tuple


def read_watts(gpus: Optional[Sequence[int]] = None) -> Optional[float]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    cmd = [exe, "--query-gpu=index,power.draw", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout  # nosec B603
    except (OSError, subprocess.SubprocessError):
        return None
    total, seen = 0.0, 0
    for line in out.splitlines():
        try:
            idx, w = (x.strip() for x in line.split(","))
            if gpus is None or int(idx) in gpus:
                total += float(w)
                seen += 1
        except ValueError:
            continue
    return total if seen else None


class PowerSampler:
    def __init__(self, gpus: Optional[Sequence[int]] = None, every: float = 1.0, read=read_watts):
        self.gpus = gpus
        self.every = every
        self.read = read
        self.samples: List[Tuple[float, float]] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.read(self.gpus) is not None

    def start(self) -> "PowerSampler":
        def loop() -> None:
            while not self._stop.is_set():
                w = self.read(self.gpus)
                if w is not None:
                    with self._lock:
                        self.samples.append((time.time(), w))
                self._stop.wait(self.every)

        threading.Thread(target=loop, daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def mean_watts(self, t0: float, t1: float) -> Optional[float]:
        with self._lock:
            ws = [w for t, w in self.samples if t0 <= t <= t1]
        return sum(ws) / len(ws) if ws else None
