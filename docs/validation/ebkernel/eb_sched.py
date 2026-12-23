"""Exclusive batching EB(theta) on vLLM 0.32, as a scheduler class (nothing in vLLM is changed).

vllm serve ... --scheduler-cls eb_sched.EB, with EB_THETA set. EB_THETA="" keeps vLLM's mixed
batching and only counts steps. The switch rule is the one in the authors' schedule_pd
(github.com/weifang231/eb-vllm): decode until min(waiting, N-n) * (N-k) >= n * k with k = theta*N,
then prefill that many requests with nothing else in the batch, then decode again.
"""

import json
import os
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class EB(AsyncScheduler):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        t = os.environ.get("EB_THETA", "")
        self.theta = float(t) if t else None
        self.phase, self.target, self.admitted = "decode", 0, 0
        self.counts = {"mixed": 0, "prefill": 0, "decode": 0, "empty": 0, "switches": 0}
        self.log = os.environ.get("EB_COUNTS")
        self.last = 0.0

    def schedule(self, *a, **kw):
        out = super().schedule(*a, **kw) if self.theta is None else self._exclusive(*a, **kw)
        n = out.num_scheduled_tokens
        # a decode row is one token of a request that is past its prompt
        dec = sum(1 for r, k in n.items() if k == 1 and not self.requests[r].is_prefill_chunk
                  and self.requests[r].num_computed_tokens > self.requests[r].num_prompt_tokens)  # fmt: skip
        self.counts["empty" if not n else "decode" if dec == len(n) else "prefill" if not dec else "mixed"] += 1
        if self.log and time.time() - self.last > 1:
            self.last = time.time()
            with open(self.log, "w") as f:
                json.dump(self.counts, f)
        return out

    def _exclusive(self, *a, **kw):
        N = self.max_num_running_reqs
        chunks = [r for r in self.running if r.is_prefill_chunk]
        if self.phase == "decode":
            n, k = len(self.running), max(1, round(self.theta * N))
            fill = min(len(self.waiting), N - n)
            if chunks or (fill > 0 and fill * (N - k) >= n * k):
                self.phase, self.target, self.admitted = "prefill", fill, 0
                self.counts["switches"] += 1
        active = self.max_num_active_reqs
        if self.phase == "decode":
            self.max_num_active_reqs = 0  # admit nobody
            try:
                return super().schedule(*a, **kw)
            finally:
                self.max_num_active_reqs = active
        ids = {r.request_id for r in chunks}
        hidden = [r for r in self.running if r.request_id not in ids]
        self.running = chunks
        self.max_num_active_reqs = min(active - len(hidden), len(chunks) + self.target - self.admitted)
        try:
            out = super().schedule(*a, **kw)
        finally:
            self.max_num_active_reqs = active
            self.running = hidden + self.running
        self.admitted += len(self.running) - len(hidden) - len(chunks)
        left = any(r.is_prefill_chunk for r in self.running)
        if not left and (self.admitted >= self.target or not self.waiting or not out.num_scheduled_tokens):
            self.phase = "decode"
        return out
