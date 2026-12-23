"""kvscope twin: a black-box performance model of a running vLLM / SGLang server.

Calibrate once through the public API (about four to eight minutes), then answer "what request rate
can it sustain under these SLOs?" for any workload or scheduler setting in seconds, by
simulating continuous batching instead of load-testing.

Calibration (all black-box, through /v1/completions and /metrics):
  1. idle      - sequential tiny requests: front-end overhead and the single-sequence step.
  2. decode    - B requests released together with short prompts, B = 1, 2, 4 ... : the
                 decode step time as a function of batch size (a lookup table, so CPU
                 overhead and CUDA-graph buckets are captured as measured).
  3. context   - the same with long prompts: the extra decode cost per cached token.
  4. prefill   - single requests with prompts of 128 ... 8k tokens: prefill cost per token
                 and its growth with context (attention).
  5. limits    - the KV cache size from /metrics (vllm:cache_config_info) and the batch
                 cap from the most sequences ever seen running.

Standard library only.
"""

from __future__ import annotations

import bisect
import dataclasses
import json
import math
import os
import random
import statistics
import threading
import time
import urllib.request
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from kvscope import __version__
from kvscope import net as _net
from kvscope.tune import _WORDS, RequestResult, Workload, _base_url, _Client, fetch_model, stream_completion


def _prompt(n_tokens: int, rng: random.Random) -> str:
    """About n_tokens tokens with a unique head, so the prefix cache never helps."""
    head = " ".join(str(rng.randint(0, 10**9)) for _ in range(4))
    return head + " " + " ".join(rng.choice(_WORDS) for _ in range(max(0, n_tokens - 8)))


# ----------------------------------------------------------------------------- server info


def read_server_limits(base_url: str) -> Dict[str, float]:
    """KV capacity (tokens) and block size from /metrics, when the engine exports them."""
    out: Dict[str, float] = {}
    try:
        with _net.urlopen(base_url + "/metrics", timeout=5) as resp:
            text = resp.read().decode("utf-8", "replace")
    except OSError:
        return out
    for line in text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            labels = dict(kv.split("=", 1) for kv in _split_labels(line[line.index("{") + 1 : line.rindex("}")]))
            for key, name in (("kv_cache_size_tokens", "kv_tokens"), ("block_size", "block_size")):
                try:
                    out[name] = float(labels.get(key, "").strip('"'))
                except ValueError:
                    pass
            if "kv_tokens" not in out:
                try:
                    out["kv_tokens"] = float(labels["num_gpu_blocks"].strip('"')) * out.get("block_size", 16)
                except (KeyError, ValueError):
                    pass
        elif line.startswith("sglang:max_total_num_tokens"):
            try:
                out["kv_tokens"] = float(line.split()[-1])
            except ValueError:
                pass
    return out


def _split_labels(s: str) -> List[str]:
    parts, cur, quoted = [], "", False
    for ch in s:
        if ch == '"':
            quoted = not quoted
        if ch == "," and not quoted:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        parts.append(cur)
    return [p for p in parts if "=" in p]


def _hist_totals(base_url: str, names: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    """(sum, count) of server-side histograms, summed over engines."""
    out: Dict[str, List[float]] = {n: [0.0, 0.0] for n in names}
    try:
        with _net.urlopen(base_url + "/metrics", timeout=5) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace")
                for n in names:
                    for suffix, idx in (("_sum", 0), ("_count", 1)):
                        if line.startswith(n + suffix + "{") or line.startswith(n + suffix + " "):
                            out[n][idx] += float(line.split()[-1])
    except OSError:
        pass
    return {n: (v[0], v[1]) for n, v in out.items()}


_COUNTERS = {
    "cpu": "process_cpu_seconds_total",  # the API server process (HTTP, tokenizer, detokenizer)
    "req": "vllm:request_success_total",
    "prompt": "vllm:prompt_tokens_total",
    "gen": "vllm:generation_tokens_total",
    "steps": "vllm:iteration_tokens_total_count",
}


def _counters(base_url: str) -> Dict[str, float]:
    """Server counters for the front-end CPU fit, summed over label sets."""
    out = {k: 0.0 for k in _COUNTERS}
    try:
        with _net.urlopen(base_url + "/metrics", timeout=5) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace")
                for k, n in _COUNTERS.items():
                    if line.startswith(n + "{") or line.startswith(n + " "):
                        out[k] += float(line.split()[-1])
    except (OSError, ValueError):
        pass
    return out


_PREFILL_HIST = "vllm:request_prefill_time_seconds"
_STEP_HIST = "vllm:iteration_tokens_total"
_QUEUE_HIST = "vllm:request_queue_time_seconds"


def _running_now(base_url: str) -> Optional[int]:
    try:
        with _net.urlopen(base_url + "/metrics", timeout=3) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace")
                if line.startswith(("vllm:num_requests_running", "sglang:num_running_reqs")):
                    return int(float(line.split()[-1]))
    except OSError:
        return None
    return None


# ----------------------------------------------------------------------------- calibration data


# Two context-cost refinements, off by default since engconfirm5 (2026-12-23): the twin
# without them did as well (7.2% vs 7.7% mean error on 32 pre-registered truths, two GPUs).
# KVSCOPE_CTX_DETAIL=1 turns both on:
# - ctx_ref: charge the decode context cost only beyond the context the decode table holds;
# - ctx_cost_table: a context cost per batch instead of one for every batch.
# KVSCOPE_CTX_REF=0/1 still sets the first on its own.
CTX_DETAIL = os.environ.get("KVSCOPE_CTX_DETAIL", "0") == "1"
CTX_REF = os.environ.get("KVSCOPE_CTX_REF", "1" if CTX_DETAIL else "0") != "0"
# Mixed steps cost more per decoding sequence than pure ones (TwinModel.mix_seq_table).
# Off by default: it helps the RTX 5880 and hurts Llama-3-8B on the RTX PRO 5000 in the
# backtest; "1" turns it on (docs/validation/overpred).
MIX_SEQ = os.environ.get("KVSCOPE_MIX_SEQ", "0") == "1"
MIX_SEQ_REF = 16  # the decode batch the prefill table's mixed steps were measured at


@dataclass
class DecodePoint:
    batch: int  # requests released together
    prompt_tokens: float  # per request, as counted by the server
    output_tokens: int
    tpot: float  # client-side seconds per token while every request was decoding
    running_max: int  # most sequences the server reported running
    engine_step: float = 0.0  # engine-side seconds per step over the burst (vLLM step counter); 0 = unknown


@dataclass
class PrefillPoint:
    prompt_tokens: float
    ttft: float  # median of repeats, idle server, as the client sees it
    engine: float = 0.0  # mean queue + prefill time inside the engine (vLLM histograms); 0 = unknown


@dataclass
class MixedPoint:
    batch: int  # background requests decoding
    prefill_tokens: float  # one injected prompt, scheduled in a single step
    step: float  # the longest gap the background streams saw around the injection (s)
    base: float  # their typical gap without injection (s)
    context: float = 0.0  # mean KV context of a background stream at the injection (tokens)
    bg_prompt: int = 32  # prompt length of the background streams
    # Engine-side seconds from scheduling the injected prompt to its first token (vLLM's
    # prefill-time histogram): the mixed step plus the decode step in flight when it was
    # scheduled. API delivery cannot inflate it, unlike `step`. 0 = not measured.
    engine: float = 0.0
    # Slow background steps while the prompt was prefilled: the chunks it was split into,
    # which gives the server's max-num-batched-tokens. 0 = not counted.
    chunks: float = 0.0


@dataclass
class FrontendSample:
    """Counter deltas over one calibration phase: API-server CPU seconds and the work done."""

    cpu: float
    req: float
    prompt: float
    gen: float
    steps: float


@dataclass
class ArrivalSample:
    """The engine kept busy by `batch` decode streams while prompts of `prompt_tokens` arrive
    open-loop: engine steps run over `seconds` with `arrivals`, and the step time without them."""

    batch: int
    prompt_tokens: float
    context: float  # mean KV context of a background stream (tokens)
    arrivals: int
    seconds: float
    steps: float
    base_step: float  # s per step with the background alone

    @property
    def cost(self) -> float:
        """Engine time each arrival took away from the background (s)."""
        return max(0.0, self.seconds - self.steps * self.base_step) / max(1, self.arrivals)


@dataclass
class Calibration:
    target: str
    model: str
    engine: str
    kv_tokens: float = 0.0
    block_size: int = 16
    ttft_idle: float = 0.0  # tiny prompt, idle server
    decode: List[DecodePoint] = field(default_factory=list)
    context: List[DecodePoint] = field(default_factory=list)
    prefill: List[PrefillPoint] = field(default_factory=list)
    mixed: List[MixedPoint] = field(default_factory=list)
    frontend: List[FrontendSample] = field(default_factory=list)
    arrival: List[ArrivalSample] = field(default_factory=list)
    batch_cap_seen: int = 0
    # The server's own limits, as calibration found them (0 = not found): its batch cap, when a
    # decode run saturated below the batch sent, and the tokens one step takes, from how many
    # steps a lone long prompt needed. vLLM picks both by GPU memory (0.32: 1024 / 8192 at
    # 70 GiB or more, else 256 / 2048), so the twin must not assume one GPU's values.
    batch_cap: int = 0
    max_batched_tokens: int = 0
    seconds: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["kvscope_version"] = __version__
        return d

    @classmethod
    def load(cls, path: str) -> "Calibration":
        """Read a `kvscope twin calibrate --out` file, with errors that say what to do."""
        hint = "calibration files come from `kvscope twin calibrate URL --out cal.json` (or try --demo)"
        try:
            text = Path(path).read_text(encoding="utf-8")
        except FileNotFoundError:
            raise ValueError(f"no such file: {path}; {hint}") from None
        except IsADirectoryError:
            raise ValueError(f"{path} is a directory, not a calibration file; {hint}") from None
        try:
            d = json.loads(text)
        except ValueError:
            raise ValueError(f"{path} is not JSON, so not a calibration file; {hint}") from None
        if not isinstance(d, dict) or "decode" not in d:
            what = ("a `kvscope tune` report" if isinstance(d, dict) and "max_sustainable_rate" in d
                    else "a validation plan" if isinstance(d, dict) and "scenarios" in d
                    else "not a calibration")  # fmt: skip
            raise ValueError(f"{path} is {what}; {hint}")
        try:
            return cls.from_dict(d)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{path} is a damaged or older calibration ({exc}); calibrate again") from None

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "Calibration":
        c = cls(target=str(d["target"]), model=str(d["model"]), engine=str(d["engine"]))
        for k in ("kv_tokens", "ttft_idle", "seconds"):
            setattr(c, k, float(d.get(k, 0.0) or 0.0))  # type: ignore[arg-type]
        c.block_size = int(d.get("block_size", 16) or 16)  # type: ignore[arg-type]
        c.batch_cap_seen = int(d.get("batch_cap_seen", 0) or 0)  # type: ignore[arg-type]
        c.batch_cap = int(d.get("batch_cap", 0) or 0)  # type: ignore[arg-type]
        c.max_batched_tokens = int(d.get("max_batched_tokens", 0) or 0)  # type: ignore[arg-type]
        c.decode = [DecodePoint(**p) for p in d.get("decode", [])]  # type: ignore[union-attr]
        c.context = [DecodePoint(**p) for p in d.get("context", [])]  # type: ignore[union-attr]
        c.prefill = [PrefillPoint(**p) for p in d.get("prefill", [])]  # type: ignore[union-attr]
        c.mixed = [MixedPoint(**p) for p in d.get("mixed", [])]  # type: ignore[union-attr]
        c.frontend = [FrontendSample(**p) for p in d.get("frontend", [])]  # type: ignore[union-attr]
        c.arrival = [ArrivalSample(**p) for p in d.get("arrival", [])]  # type: ignore[union-attr]
        return c


def stream_times(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float = 300.0):
    """Stream one request; return (start, [(arrival time, tokens so far) per chunk], prompt_tokens)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
        # continuous_usage_stats (vLLM) reports the token count with every chunk, so chunks
        # that carry several tokens (a busy front end coalesces them) are counted right.
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    req = urllib.request.Request(
        base_url + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    times: List[float] = []
    prompt_tokens = 0
    with _net.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            obj = json.loads(line[5:])
            usage = obj.get("usage")
            if isinstance(usage, dict) and usage.get("prompt_tokens"):
                prompt_tokens = int(usage["prompt_tokens"])
            ch = obj.get("choices") or []
            if ch and ch[0].get("text"):
                n = usage.get("completion_tokens") if isinstance(usage, dict) else None
                times.append((time.perf_counter(), int(n) if n else len(times) + 1))
    return start, times, prompt_tokens


def _common_window_step(runs) -> Tuple[float, float]:
    """Median gap between streamed tokens while every request was decoding.

    The window starts when the last request got its first token (so no prefill is mixed in)
    and ends when the first request finished (so the batch is still full). Returns
    (median gap, mean prompt tokens)."""
    starts = [t[0][0] for _s, t, _p in runs if t]
    ends = [t[-1][0] for _s, t, _p in runs if t]
    lo, hi = max(starts), min(ends)
    steps = []
    for _s, t, _p in runs:
        inside = [x for x in t if lo <= x[0] <= hi]
        if len(inside) >= 2 and inside[-1][1] > inside[0][1]:
            steps.append((inside[-1][0] - inside[0][0]) / (inside[-1][1] - inside[0][1]))
    if len(steps) < max(1, len(runs) // 2):  # window too short: whole-request time per token
        steps = [(t[-1][0] - t[0][0]) / max(1, t[-1][1] - t[0][1]) for _s, t, _p in runs if len(t) > 1]
    return statistics.median(steps), statistics.mean(p for _s, _t, p in runs)


def _burst(client: _Client, jobs: Sequence[Tuple[str, int]], workers: int = 0) -> List[RequestResult]:
    with ThreadPoolExecutor(max_workers=workers or len(jobs)) as pool:
        return list(pool.map(lambda j: client(j[0], j[1]), jobs))


def _decode_point(client: _Client, base: str, batch: int, prompt_len: int, out_len: int, rng) -> DecodePoint:
    jobs = [(_prompt(prompt_len, rng), out_len) for _ in range(batch)]
    peak = [0]
    stop = threading.Event()

    def watch() -> None:
        while not stop.is_set():
            r = _running_now(base)
            if r is not None:
                peak[0] = max(peak[0], r)
            time.sleep(0.05)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    s0 = _hist_totals(base, (_STEP_HIST,))[_STEP_HIST][1]
    with ThreadPoolExecutor(max_workers=batch) as pool:
        runs = list(pool.map(lambda j: stream_times(base, client.model, j[0], j[1]), jobs))
    s1 = _hist_totals(base, (_STEP_HIST,))[_STEP_HIST][1]
    stop.set()
    th.join()
    step, ptoks = _common_window_step(runs)
    # Engine steps per second over the burst: the engine's own pace, which the client only
    # sees if the front end keeps up.
    span = max(t[-1][0] for _s, t, _p in runs if t) - min(s for s, _t, _p in runs)
    engine_step = span / (s1 - s0) if s1 > s0 else 0.0
    return DecodePoint(
        batch=batch,
        prompt_tokens=ptoks or float(prompt_len),
        output_tokens=out_len,
        tpot=step,
        running_max=peak[0],
        engine_step=engine_step,
    )


def _mixed_points(
    base: str,
    model: str,
    batch: int,
    lengths: Sequence[int],
    rng,
    n_out: int,
    bg_len: int = 32,
    engine_side: bool = False,
) -> List[MixedPoint]:
    """B background streams decode while single prompts of each length are injected, one at a
    time. The step that prefills an injected prompt also advances every background stream, so
    their gap at that moment is the mixed step time."""
    bg_jobs = [_prompt(bg_len, rng) for _ in range(batch)]
    results: List[object] = [None] * batch
    marks: List[Tuple[float, float, float, int]] = []  # (send, first token, prompt tokens, length asked)
    engine: Dict[int, List[float]] = {}  # length asked -> engine-side prefill seconds
    done = threading.Event()

    def bg(i: int) -> None:
        results[i] = stream_times(base, model, bg_jobs[i], n_out)

    threads = [threading.Thread(target=bg, args=(i,), daemon=True) for i in range(batch)]
    for th in threads:
        th.start()
    time.sleep(1.5)  # let all background requests reach steady decode
    if engine_side:
        # Long background prompts at a large batch take longer to prefill. vLLM records a
        # request's prefill time only when it finishes, so wait on the steps instead: all
        # streams running and steps scheduling about one token per stream.
        t_end = time.time() + 120
        while time.time() < t_end:
            s0 = _hist_totals(base, (_STEP_HIST,)).get(_STEP_HIST, (0.0, 0.0))
            time.sleep(0.3)
            s1 = _hist_totals(base, (_STEP_HIST,)).get(_STEP_HIST, (0.0, 0.0))
            steps = s1[1] - s0[1]
            if (_running_now(base) or 0) >= batch and steps > 0 and (s1[0] - s0[0]) / steps <= 1.5 * batch:
                break
    for n in lengths:
        for _ in range(3):
            h0 = _hist_totals(base, (_PREFILL_HIST,)).get(_PREFILL_HIST) if engine_side else None
            st, times, pt = stream_times(base, model, _prompt(n, rng), 1)
            if times:
                marks.append((st, times[0][0], pt or n, n))
            time.sleep(0.25)
            if h0 is not None:
                h1 = _hist_totals(base, (_PREFILL_HIST,)).get(_PREFILL_HIST)
                if h1 and h1[1] > h0[1]:
                    engine.setdefault(n, []).append((h1[0] - h0[0]) / (h1[1] - h0[1]))
    done.set()
    for th in threads:  # n_out is sized so the background outlasts the injections
        th.join()
    streams = [r[1] for r in results if r]  # type: ignore[index]
    pts_bg = [r[2] for r in results if r and r[2]]  # type: ignore[index]
    bg_tokens = statistics.mean(pts_bg) if pts_bg else bg_len
    out: List[MixedPoint] = []
    by_len: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for st, ft, pt, n_asked in marks:
        gaps_all = [
            (b - a) / max(1, nb - na) for t in streams for (a, na), (b, nb) in zip(t, t[1:]) if ft + 0.2 < a < ft + 0.6
        ]
        if not gaps_all:
            continue
        base = statistics.median(gaps_all)
        # Time each background stream lost while the prompt was prefilled: the whole window's
        # gaps minus what plain decode steps would have taken. The cost can spread over more
        # than one step, so the single worst gap understates it.
        end = ft + 3 * base + 0.02
        lost = []
        for t in streams:
            span = [(b - a) - base * (nb - na) for (a, na), (b, nb) in zip(t, t[1:]) if st <= b <= end]
            if span:
                lost.append(sum(span))
        ctx = [bg_tokens + next((n for t_, n in t if t_ >= st), t[-1][1] if t else 0) for t in streams]
        slow = [
            sum(
                1
                for (a, na), (b, nb) in zip(t, t[1:])
                if st < b <= ft + 0.5 * base and b - a > 1.8 * base * max(1, nb - na)
            )
            for t in streams
        ]
        if lost:
            by_len.setdefault(n_asked, []).append(
                (
                    base + max(0.0, statistics.median(lost)),
                    base,
                    statistics.mean(ctx) if ctx else 0.0,
                    pt,
                    statistics.median(slow) if slow else 0.0,
                )
            )
    for _n, vals in sorted(by_len.items()):  # median of the repeats: one disturbed sample is outvoted
        out.append(
            MixedPoint(
                batch=batch,
                prefill_tokens=statistics.mean(v[3] for v in vals),
                step=statistics.median(v[0] for v in vals),
                base=statistics.median(v[1] for v in vals),
                context=statistics.mean(v[2] for v in vals),
                bg_prompt=bg_len,
                engine=statistics.median(engine[_n]) if engine.get(_n) else 0.0,
                chunks=statistics.median(v[4] for v in vals),
            )
        )
    return out


def _arrival_sample(
    client: _Client,
    base: str,
    rng,
    batch: int,
    prompt_len: int,
    est_cost: float,
    seconds: float = 15.0,
    rate: float = 0.0,
) -> Optional[ArrivalSample]:
    """Keep the engine busy with `batch` long decodes, then send prompts open-loop (Poisson)
    and count engine steps: each arrival's whole cost to the engine, including what the
    in-step prefill timing cannot see (admission, scheduling, the API server)."""
    stop = threading.Event()
    lo, hi = 500, 1500  # background lengths, mixed so that their contexts stay steady

    def bg(i: int) -> None:
        r = random.Random(rng.random())
        time.sleep(0.1 * i)
        while not stop.is_set():
            client(_prompt(32, r), r.randint(lo, hi))

    def base_step(seconds: float) -> float:
        c0, t0 = _counters(base), time.perf_counter()
        time.sleep(seconds)
        c1, t1 = _counters(base), time.perf_counter()
        return (t1 - t0) / (c1["steps"] - c0["steps"]) if c1["steps"] > c0["steps"] else 0.0

    threads = [threading.Thread(target=bg, args=(i,), daemon=True) for i in range(batch)]
    for th in threads:
        th.start()
    try:
        time.sleep(3.0 + 0.1 * batch)
        before = base_step(4.0)
        if not before:
            return None  # no engine step counter
        rate = rate or min(60.0, max(0.5, 0.2 / max(est_cost, 1e-3)))  # aim to take ~20-30% of the engine
        arr_rng = random.Random(rng.random())
        senders: List[threading.Thread] = []
        c0, t0 = _counters(base), time.perf_counter()
        t = t0
        while t < t0 + seconds:
            t += arr_rng.expovariate(rate)
            d = t - time.perf_counter()
            if d > 0:
                time.sleep(d)
            th = threading.Thread(target=client, args=(_prompt(prompt_len, rng), 1), daemon=True)
            th.start()
            senders.append(th)
        c1, t1 = _counters(base), time.perf_counter()
        for th in senders:
            th.join(60)
        after = base_step(4.0) or before
        pt = c1["prompt"] - c0["prompt"]
        mean, var = (lo + hi) / 2, (hi - lo) ** 2 / 12
        return ArrivalSample(
            batch=batch,
            prompt_tokens=pt / len(senders) if pt > 0 else float(prompt_len),
            context=32 + (mean**2 + var) / (2 * mean),  # length-biased: a running stream's age
            arrivals=len(senders),
            seconds=t1 - t0,
            steps=c1["steps"] - c0["steps"],
            base_step=(before + after) / 2,
        )
    finally:
        stop.set()


class ServerBusy(RuntimeError):
    """The server is serving other traffic; a calibration taken now would be wrong."""


def wait_idle(base: str, wait: float = 30.0, say: Callable[[str], None] = lambda _m: None) -> None:
    """Return once /metrics shows no running request; raise ServerBusy after `wait` seconds.
    A server without the gauge (or without /metrics) is taken as idle."""
    t_end = time.monotonic() + wait
    n = _running_now(base)
    if not n:
        return
    say(f"the server is running {n} request(s); waiting up to {wait:.0f}s for it to go idle")
    while time.monotonic() < t_end:
        time.sleep(2.0)
        n = _running_now(base)
        if not n:
            return
    raise ServerBusy(
        f"the server is still running {n} request(s) from other clients. Calibration measures step times "
        "and would count their load as the server's own. Calibrate a replica with no traffic "
        "(or pass --force if that load is yours and will stop)"
    )


def calibrate(
    url: str,
    model: Optional[str] = None,
    max_batch: int = 1024,
    max_prompt: int = 16384,
    progress: Optional[Callable[[str], None]] = None,
    send=stream_completion,
    seed: int = 0,
    require_idle: bool = False,
) -> Calibration:
    say = progress or (lambda _m: None)
    base = _base_url(url)
    model = model or fetch_model(base)
    if require_idle:
        wait_idle(base, say=say)
    limits = read_server_limits(base)
    from kvscope.scraper import MetricsScraper

    try:
        engine = MetricsScraper(base).scrape().engine
    except (ValueError, ConnectionError):
        engine = "unknown"
    cal = Calibration(target=base, model=model, engine=engine)
    cal.kv_tokens = limits.get("kv_tokens", 0.0)
    cal.block_size = int(limits.get("block_size", 16))
    client = _Client(base, model, send, 300.0)
    # Fresh prompts every run: a repeated calibration must not hit the prefix cache.
    rng = random.Random(seed ^ time.time_ns())
    t0 = time.perf_counter()
    say(f"calibrating {model} at {base}: 7 steps, about 4-8 minutes; keep other traffic off this server")

    # warm-up (CUDA graphs, compilation)
    _burst(client, [(_prompt(64, rng), 16) for _ in range(16)])
    last = [_counters(base)]

    def mark() -> None:
        now = _counters(base)
        d = {k: now[k] - last[0][k] for k in now}
        last[0] = now
        if d["cpu"] > 0 and d["req"] > 0:
            cal.frontend.append(FrontendSample(**d))

    say("1/7 idle requests")
    idle = [client(_prompt(16, rng), 16) for _ in range(5)]
    cal.ttft_idle = statistics.median(r.ttft for r in idle if r.ok)

    say("2/7 decode step vs batch size")
    # Powers of two, plus midpoints from 64 up: capacity near the cliff rests on the upper
    # part of this table, so it gets more points; large batches decode longer so that the
    # window with every stream running is long enough to time.
    # Up to the server's own batch cap: past the table the twin extrapolates, and decode steps
    # grow faster than linearly there (RTX PRO 5000, batch 768: 27% above the line through
    # 64-256 on Qwen2.5-1.5B, 30% on Llama-3-8B).
    sizes = [x for x in (1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024) if x <= max_batch]
    for b in sizes:
        if cal.kv_tokens and b > 256 and b * (32 + 400) > 0.9 * cal.kv_tokens:
            break  # the KV cache cannot hold the batch; the engine would queue, not batch
        p = _decode_point(client, base, b, 32, 128 if b < 96 else 384 if b <= 384 else 256, rng)
        cal.decode.append(p)
        mark()
        cal.batch_cap_seen = max(cal.batch_cap_seen, p.running_max)
        say(
            f"  batch {b:4d}: {p.tpot * 1000:7.2f} ms/token at the client, engine {p.engine_step * 1000:6.2f} ms/step "
            f"(running peak {p.running_max})"
        )
        if p.running_max and p.running_max < 0.75 * b:
            cal.batch_cap = p.running_max
            break  # the engine caps the batch below b; larger batches only queue

    say("3/7 decode step vs context")
    long_len = min(2048, max_prompt)
    for b in (8, 32, 128):
        n = long_len
        if cal.kv_tokens and b * (n + 300) > 0.7 * cal.kv_tokens:
            # Shorten the context rather than skip the batch: the cost per context token falls
            # with batch (attention kernels reach the bandwidth roof only at large batch; on
            # Llama-3-8B it is 105 us per 1000 tokens at batch 32, 71 at 128), so a single
            # value fitted at small batches over-states large-batch steps.
            n = int(0.7 * cal.kv_tokens / b) - 300
        if b > max_batch or n < 512:
            break
        p = _decode_point(client, base, b, n, 256, rng)
        cal.context.append(p)
        mark()
        say(f"  batch {b:4d} x {p.prompt_tokens:.0f} tokens: {p.tpot * 1000:7.2f} ms/step")

    say("4/7 mixed steps (decode batch + one prefill)")
    for b in (16, 64):
        if b > max_batch:
            break
        lens = [n for n in (256, 1024, 2048, 4096, 8000) if n <= max_prompt]
        step = min(cal.decode, key=lambda p: abs(p.batch - b)).tpot if cal.decode else 0.01
        n_out = int(min(20000, max(200, (3.0 + len(lens) * 3 * 0.9) / max(step, 1e-4))))
        pts = _mixed_points(base, model, b, lens, rng, n_out)
        cal.mixed += pts
        mark()
        for p in pts:
            say(
                f"  batch {b:4d} + {p.prefill_tokens:5.0f} prefill: {p.step * 1000:7.2f} ms (decode alone {p.base * 1000:5.2f})"
            )
    # The server's max-num-batched-tokens, from the longest prompt: each chunk of it stalled the
    # background streams once, and every chunk also carried one token per stream.
    longest = max((m for m in cal.mixed if m.chunks >= 1), key=lambda m: m.prefill_tokens, default=None)
    if longest:
        k = round(longest.chunks)
        cal.max_batched_tokens = 1 << math.ceil(math.log2((longest.prefill_tokens + k * longest.batch) / k))

    if max_batch >= 32 and max_prompt >= 2048:  # decodes with long contexts beside a prefill
        step = min(cal.decode, key=lambda p: abs(p.batch - 32)).tpot if cal.decode else 0.01
        pts = _mixed_points(base, model, 32, [1024], rng, int(min(20000, max(200, 6.0 / max(step, 1e-4)))), 2048)
        cal.mixed += pts
        mark()
        for p in pts:
            say(f"  batch   32 x {p.context:.0f} context + {p.prefill_tokens:5.0f} prefill: {p.step * 1000:7.2f} ms")

    say("5/7 prefill time vs prompt length")
    n = 128
    while n <= max_prompt:  # up to the longest prompt the server takes (default 16k)
        before = _hist_totals(base, (_PREFILL_HIST, _QUEUE_HIST, _STEP_HIST))
        reps = [client(_prompt(n, rng), 2) for _ in range(3)]
        after = _hist_totals(base, (_PREFILL_HIST, _QUEUE_HIST, _STEP_HIST))
        ok = [r for r in reps if r.ok]
        if not ok:
            break
        engine = 0.0
        dc = after[_PREFILL_HIST][1] - before[_PREFILL_HIST][1]
        if dc > 0:
            engine = sum(after[h][0] - before[h][0] for h in (_PREFILL_HIST, _QUEUE_HIST)) / dc
        pt = statistics.mean(r.prompt_tokens for r in ok) if ok[0].prompt_tokens else float(n)
        cal.prefill.append(PrefillPoint(prompt_tokens=pt, ttft=statistics.median(r.ttft for r in ok), engine=engine))
        mark()
        say(f"  {pt:6.0f} tokens: TTFT {cal.prefill[-1].ttft * 1000:7.1f} ms (engine {engine * 1000:6.1f} ms)")
        n *= 2
    if cal.batch_cap or cal.max_batched_tokens:
        say(
            f"  server limits: batch cap {cal.batch_cap or 'not reached'}, {cal.max_batched_tokens or '?'} tokens per step"
        )
    if max_batch >= 32:
        # A step that prefills anything runs its decode part slower than a pure decode step,
        # and by more at a larger batch: on an RTX PRO 5000, Qwen2.5-1.5B at batch 512 took
        # 25 ms per pure step and 87 ms with short prompts arriving, whatever their length
        # (docs/validation/frontend). Under heavy traffic most steps are mixed, so this sets
        # where a small model collapses. Measured on the engine's step counter: short prompts
        # sent at about one per mixed step: most steps take one in, without the prefill of
        # many filling the step (at 141/s a 7B model's steps were mostly prefill).
        say("6/7 mixed steps on a busy engine")
        cap = cal.batch_cap or (max(p.batch for p in cal.decode) if cal.decode else 0)
        for b in (32, 128, 256, 512):
            if b > max_batch or (cap and b > 0.9 * cap):
                break
            pure = min(cal.decode, key=lambda p: abs(p.batch - b)).tpot if cal.decode else 0.01
            if cal.kv_tokens and b * (32 + 1500 + 8.0 / max(pure, 1e-3)) > 0.7 * cal.kv_tokens:
                break
            # most steps mixed, about two prompts each: the pure step, a short prompt's prefill,
            # and as much again for the penalty being measured
            short = min(cal.prefill, key=lambda p: p.prompt_tokens).ttft if cal.prefill else pure
            est = 2.0 * pure + short
            a = _arrival_sample(client, base, rng, b, 64, 0.0, seconds=8.0, rate=min(150.0, 1.5 / max(est, 1e-3)))
            if not a:
                break
            cal.arrival.append(a)
            mark()
            say(
                f"  batch {b:4d}: {a.base_step * 1000:6.2f} ms per step alone, {a.seconds / max(a.steps, 1) * 1000:6.2f} ms "
                f"with {a.arrivals / a.seconds:.0f} short prompts/s"
            )
        last[0] = _counters(base)
    say("7/7 front-end cost per request")
    before = len(cal.frontend)
    for n_in, n_req in ((32, 256), (1024, 128)):
        _burst(client, [(_prompt(n_in, rng), 2) for _ in range(n_req)], 64)
        mark()
    fe = cal.frontend[before:]
    if fe and sum(f.req for f in fe) > 0:
        say(f"  API server: {sum(f.cpu for f in fe) / sum(f.req for f in fe) * 1000:.2f} ms of CPU per request")
    else:
        say("  no API-server CPU counter in /metrics: front-end cost left out")
    cal.seconds = time.perf_counter() - t0
    return cal


if __name__ == "__main__":  # pragma: no cover - manual calibration run
    import sys

    c = calibrate(sys.argv[1], progress=print, max_prompt=int(sys.argv[3]) if len(sys.argv) > 3 else 16384)
    with open(sys.argv[2], "w") as f:
        json.dump(c.to_dict(), f, indent=1)
    print(f"calibrated in {c.seconds:.0f}s; KV {c.kv_tokens:.0f} tokens")


# ----------------------------------------------------------------------------- model


def _lstsq(rows: Sequence[Sequence[float]], ys: Sequence[float]) -> List[float]:
    """Small least squares by normal equations (Gauss-Jordan)."""
    k = len(rows[0])
    A = [
        [sum(r[i] * r[j] for r in rows) for j in range(k)] + [sum(r[i] * y for r, y in zip(rows, ys))] for i in range(k)
    ]
    for i in range(k):
        piv = max(range(i, k), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]
        if abs(A[i][i]) < 1e-18:
            return [0.0] * k
        for r in range(k):
            if r != i:
                f = A[r][i] / A[i][i]
                A[r] = [a - f * b for a, b in zip(A[r], A[i])]
    return [A[i][k] / A[i][i] for i in range(k)]


@dataclass
class TwinModel:
    """Step time = decode(B) + ctx_cost * decode context tokens + prefill_cost * prefill tokens
    + attn_cost * sum(prefill chunk x its context); TTFT adds a fixed front-end delay."""

    decode_table: List[Tuple[float, float]]  # (batch, seconds per step), measured
    ctx_cost: float  # s per cached context token per decode step
    prefill_cost: float  # s per prefill token
    attn_cost: float  # s per (prefill token x context token)
    frontend: float  # s added to every TTFT (HTTP, tokenization, first detokenize)
    kv_tokens: float
    block_size: int = 16
    frontend_per_token: float = 0.0  # s of front-end latency per prompt token (tokenization, HTTP)
    prefill_fixed: float = 0.0  # s per prefill chunk in a step, beyond its tokens
    decode_scale: float = 1.0  # corrections learned from a short real run under load (anchor)
    prefill_scale: float = 1.0
    # API-server CPU per unit of work (from process_cpu_seconds_total). The server is one
    # Python process; a step's outputs and new requests must pass through it, so a step
    # takes at least this long: fe_step + fe_gen * tokens out + (fe_req + fe_tok * prompt)
    # for each request that arrived since the last step.
    # (prefill tokens in a step, added seconds), from mixed steps; when present it replaces
    # prefill_cost / prefill_fixed, and attn_cost covers only attention to earlier chunks.
    prefill_table: List[Tuple[float, float]] = field(default_factory=list)
    ctx_mixed: float = 0.0  # s per decode context token, extra, in a step that also prefills
    # Context cost per token by batch, (batch, s), when calibrated at a large batch too: a
    # larger batch reads each cached token more efficiently. Replaces ctx_cost when present.
    ctx_cost_table: List[Tuple[float, float]] = field(default_factory=list)
    fe_req: float = 0.0
    fe_tok: float = 0.0
    fe_step: float = 0.0
    fe_gen: float = 0.0
    arrival_cost: float = 0.0  # s a step that takes in new requests stalls beyond their prefill
    # Beyond the largest measured batch: a line fitted to the upper part of the table, not
    # the slope of its last two points, which one noisy point can double.
    decode_tail: Tuple[float, float] = (0.0, 0.0)  # (intercept, slope); slope 0 = last two points
    # Smallest batch at which a long decode run went at a CPU pace (engine and client both
    # slowed, ~50 us per sequence on small models). The twin does not model that regime and
    # over-predicts capacity once a workload runs near it; 0 = not seen.
    cpu_paced_batch: float = 0.0
    # Under sustained load a small model's engine is CPU-bound (py-spy: GPU waits are 13-17%
    # of the engine's time at batch 64-256; the scheduler's share grows with the batch), so a
    # step takes at least this many seconds per running sequence. vLLM prepares the next step
    # on the CPU while the GPU runs this one, so this bounds the step (max), it does not add.
    # Measured as engine step / batch in the long decode runs that went at that pace; 0 = not seen.
    cpu_step_per_seq: float = 0.0
    # (decode batch, s): what a step that also prefills costs beyond the parts above, by how
    # many sequences decode in it, from engine-timed mixed steps (16 = 0 by construction).
    # Linear in between, the last slope beyond. Not fitted by default (docs/validation/engconfirm).
    mix_table: List[Tuple[float, float]] = field(default_factory=list)
    # (decode batch, s per context token): what a step that also prefills costs beyond the parts
    # above, per token of decode context, by how many sequences decode in it. In a mixed step
    # the decodes' attention runs in the prefill kernel, whose cost grows with the context read
    # and, at a large batch, faster than ctx_mixed (fitted at batch 32) says. From calibration
    # step 6 (`_fit_mix_rate`); 0 at its smallest batch. Empty: calibrated before 2026-12-20.
    mix_ctx_table: List[Tuple[float, float]] = field(default_factory=list)
    batch_cap: int = 0  # the calibrated server's limits (Calibration); 0 = not found
    max_batched_tokens: int = 0
    # (batch, tokens): the context each sequence already had when the decode table's step at
    # that batch was measured (prompt + half the output). The table's steps include reading it,
    # so the context cost is charged only for context beyond it. Empty: charge all of it (the
    # twin before 2026-12-20, which counted that context twice; docs/validation/ctxref).
    ctx_ref: List[Tuple[float, float]] = field(default_factory=list)
    # (prefill tokens, s): how much longer a step that also prefills gets per decoding sequence
    # beyond MIX_SEQ_REF, from calibration step 4's mixed steps at batch 16 and 64. A decode
    # step's per-sequence cost is small (CUDA graphs, paged decode kernels); in a mixed step
    # it is not: 0.4-0.6 ms per sequence on an RTX 5880 Ada, 0.2-0.3 ms on an RTX PRO 5000,
    # about 0 on an A800. Empty: not charged (the twin before 2026-12-21).
    mix_seq_table: List[Tuple[float, float]] = field(default_factory=list)

    def mix_seq(self, tokens: float) -> float:
        """Seconds per decoding sequence beyond MIX_SEQ_REF that a step prefilling `tokens` adds."""
        t = self.mix_seq_table
        if not t:
            return 0.0
        if tokens <= t[0][0]:
            return t[0][1]
        for (x0, y0), (x1, y1) in zip(t, t[1:]):
            if tokens <= x1:
                return y0 + (y1 - y0) * (tokens - x0) / (x1 - x0)
        return t[-1][1]

    def ref_ctx(self, b: float) -> float:
        """Context per sequence already inside decode(b), interpolated; 0 when not recorded."""
        t = self.ctx_ref
        if not t:
            return 0.0
        if b <= t[0][0]:
            return t[0][1]
        for (b0, y0), (b1, y1) in zip(t, t[1:]):
            if b <= b1:
                return y0 + (y1 - y0) * (b - b0) / (b1 - b0)
        return t[-1][1]

    def ctx_term(self, b: float, ctx_total: float) -> float:
        """Decode-step seconds for reading ctx_total cached tokens over b sequences, beyond decode(b)."""
        cc = self.ctx_cost_at(b) if self.ctx_cost_table else self.ctx_cost
        return cc * (ctx_total - b * self.ref_ctx(b))

    def mix_extra(self, b: float) -> float:
        return self._interp(self.mix_table, b)

    def mix_ctx(self, b: float) -> float:
        return self._interp(self.mix_ctx_table, b)

    @staticmethod
    def _interp(t: List[Tuple[float, float]], b: float) -> float:
        if len(t) < 2 or b <= t[0][0]:
            return 0.0
        for (b0, y0), (b1, y1) in zip(t, t[1:]):
            if b <= b1:
                return y0 + (y1 - y0) * (b - b0) / (b1 - b0)
        (b0, y0), (b1, y1) = t[-2], t[-1]
        return y1 + max(0.0, (y1 - y0) / (b1 - b0)) * (b - b1)

    def prefill(self, tokens: float, chunks: int, attn_prior: float, attn_all: float) -> float:
        t = self.prefill_table
        if not t:
            return self.prefill_cost * tokens + self.attn_cost * attn_all + self.prefill_fixed * chunks
        if tokens <= t[0][0]:
            base = t[0][1] * tokens / t[0][0]
        else:
            for (x0, y0), (x1, y1) in zip(t, t[1:]):
                if tokens <= x1:
                    base = y0 + (y1 - y0) * (tokens - x0) / (x1 - x0)
                    break
            else:
                (x0, y0), (x1, y1) = t[-2], t[-1]
                base = y1 + max((y1 - y0) / (x1 - x0), self.prefill_cost) * (tokens - x1)
        return base + self.attn_cost * attn_all  # the table holds the part linear in tokens

    def ctx_cost_at(self, b: float) -> float:
        """Context cost per token at batch b: the table interpolated in log batch, flat beyond its ends."""
        t = self.ctx_cost_table
        if not t:
            return self.ctx_cost
        if b <= t[0][0]:
            return t[0][1]
        for (b0, c0), (b1, c1) in zip(t, t[1:]):
            if b <= b1:
                f = (math.log(b) - math.log(b0)) / (math.log(b1) - math.log(b0))
                return c0 + (c1 - c0) * f
        return t[-1][1]

    def decode(self, b: int) -> float:
        t = self.decode_table
        if b <= t[0][0]:
            return t[0][1]
        for (b0, s0), (b1, s1) in zip(t, t[1:]):
            if b <= b1:
                return s0 + (s1 - s0) * (b - b0) / (b1 - b0)
        if self.decode_tail[1] > 0:
            a, k = self.decode_tail
            return max(t[-1][1], a + k * b)
        (b0, s0), (b1, s1) = t[-2], t[-1]  # extrapolate linearly beyond the last point
        return s1 + (s1 - s0) / (b1 - b0) * (b - b1)

    @classmethod
    def fit(cls, cal: Calibration) -> "TwinModel":
        # Decode table: measured batch -> step; use the running peak when the engine admitted
        # fewer requests than were sent.
        pts: Dict[float, float] = {}
        fe = _fit_frontend(cal.frontend)
        api = lambda b: fe.get("fe_step", 0.0) + fe.get("fe_gen", 0.0) * b  # noqa: E731
        paced_batch = 0.0
        refs: Dict[float, float] = {}
        cpu_per_seq: List[float] = []
        for p in cal.decode:
            if p.running_max and p.running_max < 0.75 * p.batch and len(cal.decode) > 2:
                continue  # admission-limited: the engine never ran this batch, so TPOT is not a step
            b = float(min(p.batch, p.running_max) if p.running_max else p.batch)
            if fe and len(pts) >= 2:
                (b0, s0), (b1, s1) = sorted(pts.items())[-2:]
                trend = s1 + max(0.0, (s1 - s0) / (b1 - b0)) * (b - b1)
                if p.tpot > 1.5 * trend and api(b) > 0.6 * p.tpot:
                    if p.engine_step >= 0.8 * p.tpot:  # the engine itself slowed to that pace
                        paced_batch = min(paced_batch or b, b)
                        cpu_per_seq.append(p.engine_step / b)
                    continue  # a jump the API server explains: it paces the client, not the GPU
            pts[b] = p.tpot
            refs[b] = p.prompt_tokens + p.output_tokens / 2
        table = sorted(pts.items())
        tail = [(b, y) for b, y in table if b >= table[-1][0] / 4] if table else []
        decode_tail = (0.0, 0.0)
        if len(tail) >= 3:
            a, k = _lstsq([[1.0, b] for b, _ in tail], [y for _, y in tail])
            if k > 0:
                decode_tail = (a, k)
        ctx_short = statistics.mean(p.prompt_tokens + p.output_tokens / 2 for p in cal.decode) if cal.decode else 0
        tmp = cls(table, 0.0, 0.0, 0.0, 0.0, cal.kv_tokens, cal.block_size)
        ctx_ref = sorted(refs.items()) if CTX_REF else []
        tmp.ctx_ref = ctx_ref
        if ctx_ref:
            ctx_short = 0.0  # each point's own reference, below
        ctx_rows, ctx_ys = [], []
        for p in cal.context:
            extra = p.batch * (p.prompt_tokens + p.output_tokens / 2 - ctx_short - tmp.ref_ctx(p.batch))
            if extra > 0:
                ctx_rows.append([extra])
                ctx_ys.append(max(0.0, p.tpot - tmp.decode(p.batch)))
        ctx_cost = max(0.0, _lstsq(ctx_rows, ctx_ys)[0]) if ctx_rows else 0.0
        per_b: Dict[int, List[float]] = {}
        for row, y, p in zip(
            ctx_rows,
            ctx_ys,
            [
                p
                for p in cal.context
                if p.batch * (p.prompt_tokens + p.output_tokens / 2 - ctx_short - tmp.ref_ctx(p.batch)) > 0
            ],
        ):
            per_b.setdefault(p.batch, []).append(y / row[0])
        ctx_table = sorted((float(b), max(0.0, statistics.median(v))) for b, v in per_b.items())
        if not (CTX_DETAIL and len(ctx_table) >= 3 and ctx_table[-1][0] >= 64):
            ctx_table = []
        # Prefill on an idle server. With engine-side timings (vLLM) the GPU part is fitted
        # from them and the rest of the client's TTFT is front-end time (HTTP, tokenization),
        # which adds latency but no GPU work. Without them, all of TTFT is fitted as prefill.
        have_engine = bool(cal.prefill) and all(p.engine > 0 for p in cal.prefill)
        # Per-token prefill cost c and attention growth e from idle prefills (engine-side
        # time when the engine reports it, else the client's TTFT): y = g + c*L + e*L^2/2.
        rows = [[1.0, p.prompt_tokens, p.prompt_tokens**2 / 2] for p in cal.prefill]
        ys = [p.engine if have_engine else p.ttft for p in cal.prefill]
        g0, c, e = _lstsq(rows, ys) if len(rows) >= 3 else (cal.ttft_idle, 0.0, 0.0)
        if e < 0 or c < 0:
            g0, c = _lstsq([[1.0, r[1]] for r in rows], ys)
            e = 0.0
        # Fixed cost of a prefill chunk inside a decode step, beyond its tokens: from mixed
        # steps (skipped when the front end coalesced the background streams).
        # The time background streams lose to one prompt: its prefill and whatever else
        # stalls the engine around it. Points where the background collapsed are skipped.
        clean = [m for m in cal.mixed if m.base > 0.5 * tmp.decode(m.batch) and not m.engine]  # engine-timed: mix_table
        extra = [m.step - m.base - c * m.prefill_tokens - e * m.prefill_tokens**2 / 2 for m in clean]
        h = max(0.0, statistics.median(extra)) if extra else 0.0
        # In-step prefill cost vs prefill tokens, measured: the GPU's cost per token is not
        # constant (kernel and CUDA-graph regimes), and idle prefill timings span more
        # than one step.
        # Decode attention costs more in a step that also prefills (one varlen kernel for
        # both): extra = ctx_mixed * sum of decode contexts, fitted on points of one length.
        # Fitted from the batch-16 short-context point and the batch-32 long-context point
        # only: on small models the gap a batch-64 stream sees also holds API delivery
        # hiccups (1.5B: 38-158 ms across three calibrations, vs 12-16 ms at batch 16-32),
        # which made this term 0 in some calibrations and 67 ns in others.
        mix_seq_table = _fit_mix_seq(clean) if MIX_SEQ else []
        tmp.mix_seq_table = mix_seq_table

        ctx_mixed = 0.0
        ref = [m for m in clean if m.context > 0 and abs(m.prefill_tokens - 1050) < 60 and m.batch <= 32]
        lo = [m for m in ref if m.bg_prompt <= 256]
        hi = [m for m in ref if m.bg_prompt > 256]
        if lo and hi:
            x0, y0 = statistics.mean(m.batch * m.context for m in lo), min(m.step - m.base for m in lo)
            x1, y1 = statistics.mean(m.batch * m.context for m in hi), min(m.step - m.base for m in hi)
            # the batch differs too (32 vs 16): take off what mix_seq charges for that
            y1 -= statistics.mean(tmp.mix_seq(m.prefill_tokens) * (m.batch - MIX_SEQ_REF) for m in hi)
            y0 -= statistics.mean(tmp.mix_seq(m.prefill_tokens) * (m.batch - MIX_SEQ_REF) for m in lo)
            if x1 > 2 * x0:
                # Small models' steps are noisy: cap at a few times the plain decode cost per
                # context token.
                ctx_mixed = min(max(0.0, (y1 - y0) / (x1 - x0)), 4 * ctx_cost)
        clean = [
            dataclasses.replace(m, step=m.step - ctx_mixed * m.batch * m.context) if ctx_mixed else m for m in clean
        ]
        groups: List[List[MixedPoint]] = []
        short_bg = [m for m in clean if m.bg_prompt <= 256]  # long-context points are for ctx_mixed only
        for m in sorted(short_bg, key=lambda m: m.prefill_tokens):  # same length within 3%
            if groups and m.prefill_tokens <= 1.03 * groups[-1][0].prefill_tokens:
                groups[-1].append(m)
            else:
                groups.append([m])
        # Stored without each prompt's own attention (e * L^2 / 2), which the simulator adds
        # per prompt: several short prompts in one step are cheaper than one long one.
        ptable = []
        for g in groups:
            n_tok = statistics.mean(m.prefill_tokens for m in g)
            # The lowest, not the median: the GPU work a prefill adds hardly depends on the
            # background batch (7B: within 5% at 16 and 64), but on small models the gap the
            # client sees at a large batch also holds API delivery hiccups (0.5B: 170-270 ms
            # for a 300-token prefill at batch 64, 3 ms at batch 16). Those only add.
            y = min(max(0.0, m.step - m.base) for m in g) - max(0.0, e) * n_tok**2 / 2
            ptable.append((n_tok, max(y, ptable[-1][1] if ptable else 0.0)))
        if len(ptable) < 3:
            ptable = []
        g = g0
        if have_engine:
            fr = [[1.0, p.prompt_tokens] for p in cal.prefill]
            f0, f1 = _lstsq(fr, [p.ttft - p.engine for p in cal.prefill])
        else:
            f0, f1 = g - table[0][1], 0.0
        m = cls(
            table,
            ctx_cost,
            max(0.0, c),
            max(0.0, e),
            max(0.0, f0),
            cal.kv_tokens or 1e12,
            cal.block_size,
            frontend_per_token=max(0.0, f1),
            prefill_fixed=max(0.0, h),
            prefill_table=ptable,
            ctx_mixed=ctx_mixed,
            ctx_cost_table=ctx_table,
            decode_tail=decode_tail,
            cpu_paced_batch=paced_batch,
            cpu_step_per_seq=statistics.median(cpu_per_seq) if cpu_per_seq else 0.0,
            **fe,
        )
        # No per-arrival stall beyond the in-step prefill. Earlier versions fitted one from an
        # open-loop busy-engine sample (`cal.arrival`, still recorded); it made the twin
        # under-predict short, high-rate workloads. Dropping it lowered the error on all 38
        # measured scenarios (9.5% -> 7.6%) and passed a pre-registered confirmation on 8 new
        # ones: 12.6% -> 6.9% (docs/validation/confirm).
        m.arrival_cost = 0.0
        m.batch_cap, m.max_batched_tokens = cal.batch_cap, cal.max_batched_tokens
        m.ctx_ref = ctx_ref
        m.mix_seq_table = mix_seq_table
        # Mixed steps beyond the parts, from step 6's step rates (`_fit_mix_rate`). The earlier
        # table from vLLM's prefill histogram (`_fit_mix_table`, kept only to reproduce its plan)
        # made every prediction ~12% low and lost a pre-registered confirmation
        # (docs/validation/engconfirm).
        m.mix_ctx_table = _fit_mix_rate(m, cal.arrival)
        return m

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _fit_mix_table(m: "TwinModel", mixed: Sequence[MixedPoint]) -> List[Tuple[float, float]]:
    """What engine-timed mixed steps cost beyond decode + context + prefill + ctx_mixed, by
    decode batch. Relative to the batches the prefill table was fitted at (the client-timed
    mixed steps, batch 16 and 64, averaged), which already hold their share; that also
    absorbs what vLLM's prefill time adds to the step (the decode step in flight when the
    prompt was scheduled). Non-decreasing."""
    by_b: Dict[int, List[float]] = {}
    for p in mixed:
        # At the server's batch cap the injected prompt waits for a free slot inside the step
        # loop, so its prefill time is not one mixed step.
        if p.engine <= 0 or (m.batch_cap and p.batch >= m.batch_cap):
            continue
        ctx = p.batch * p.context
        cc = m.ctx_cost_at(p.batch) if m.ctx_cost_table else m.ctx_cost
        dec = m.decode(p.batch) + cc * ctx
        pre = m.prefill(p.prefill_tokens, 1, 0.0, p.prefill_tokens**2 / 2) + m.ctx_mixed * ctx
        by_b.setdefault(p.batch, []).append(p.engine - dec - (dec + pre))
    if len(by_b) < 2:
        return []
    rows = sorted((b, statistics.median(v)) for b, v in by_b.items())
    seen = sorted({p.batch for p in mixed if p.engine <= 0 and p.bg_prompt <= 256}) or [rows[0][0]]
    near = [r for b, r in rows if b in seen] or [rows[0][1]]
    ref = statistics.mean(near)
    out: List[Tuple[float, float]] = []
    for b, r in rows:
        out.append((float(b), max(out[-1][1] if out else 0.0, r - ref, 0.0)))
    return out


def _fit_mix_seq(mixed: Sequence[MixedPoint]) -> List[Tuple[float, float]]:
    """(prefill tokens, s per decoding sequence) from step 4's mixed steps of one prompt length
    at batch 16 and 64 (short background prompts). Only lengths up to one chunk (2100 tokens),
    since a step never prefills more. A length is left out where the batch-64 gap is more than
    3x the batch-16 one: on small models that gap holds API delivery hiccups (0.5B: 160-280 ms
    against 3 ms), not engine time. Needs two lengths; never negative."""
    by: Dict[int, Dict[int, List[float]]] = {}
    for p in mixed:
        if p.bg_prompt > 256 or p.batch not in (16, 64) or p.prefill_tokens > 2100:
            continue
        by.setdefault(int(round(p.prefill_tokens, -1)), {}).setdefault(p.batch, []).append(max(0.0, p.step - p.base))
    out: List[Tuple[float, float]] = []
    for n, v in sorted(by.items()):
        if 16 in v and 64 in v:
            lo, hi = min(v[16]), min(v[64])
            if hi > 3.0 * max(lo, 1e-4):
                continue
            out.append((float(n), max(0.0, (hi - lo) / 48.0)))
    return out if len(out) >= 2 else []


def _fit_mix_rate(m: "TwinModel", samples: Sequence[ArrivalSample]) -> List[Tuple[float, float]]:
    """What a mixed step costs beyond a pure decode step, its prefill and ctx_mixed, per token of
    decode context, by decode batch, from step 6's busy-engine samples: B streams decode while
    short prompts arrive open-loop, and the engine's step counter gives the mean step. The pure
    step is the decode model's (closed bursts agree with it at batch 1024, docs/validation/
    frontend); with Poisson arrivals, a share 1 - exp(-rate x step) of the steps are mixed.
    What the smallest batch shows is taken as a per-step constant the prefill table (fitted from
    mixed steps at batch 16 and 64) already holds; what grows beyond it is charged per token of
    decode context. Samples with more than 4 prompts per mixed step are left out: their steps
    are mostly prefill. Non-decreasing. Empty for calibrations made before 2026-12-20."""
    rows: List[Tuple[int, float, float]] = []
    for a in sorted(samples, key=lambda x: x.batch):
        if a.steps <= 0 or a.seconds <= 0 or a.prompt_tokens > 256:
            continue
        s = a.seconds / a.steps
        ctx = a.batch * a.context
        pure = m.decode(a.batch) + m.ctx_term(a.batch, ctx)
        r = a.arrivals / a.seconds + a.batch / 1000.0 / max(s, 1e-4)  # injected + background restarts
        f = 1.0 - math.exp(-r * s)
        k = r * s / max(f, 1e-9)  # prompts per mixed step
        if f < 0.3 or k > 4.0:
            continue
        tok = a.prompt_tokens * (a.arrivals / a.seconds) * s / f
        pre = m.prefill(tok, max(1, round(k)), 0.0, tok * tok / (2 * max(1.0, k))) + m.ctx_mixed * ctx
        pre += m.mix_seq(tok) * (a.batch - MIX_SEQ_REF)
        rows.append((a.batch, (s - pure) / f - pre, ctx))
    if len(rows) < 2:
        return []
    ref = max(0.0, rows[0][1])  # below 0 the parts already cover the smallest batch: nothing to take off
    out: List[Tuple[float, float]] = []
    for b, r, ctx in rows:
        out.append((float(b), max(out[-1][1] if out else 0.0, (r - ref) / ctx, 0.0)))
    return out


def _fit_frontend(samples: Sequence[FrontendSample]) -> Dict[str, float]:
    """Non-negative least squares of API-server CPU on (requests, prompt tokens, steps,
    output tokens). Empty when the server does not export its CPU time."""
    keys = ["req", "prompt", "steps", "gen"]
    names = {"req": "fe_req", "prompt": "fe_tok", "steps": "fe_step", "gen": "fe_gen"}
    if len(samples) < 6:
        return {}
    active = list(keys)
    while active:
        coef = _lstsq([[getattr(x, k) for k in active] for x in samples], [x.cpu for x in samples])
        if all(c >= 0 for c in coef):
            return {names[k]: c for k, c in zip(active, coef)}
        active.pop(min(range(len(active)), key=lambda i: coef[i]))
    return {}


@dataclass
class EngineSpec:
    max_num_seqs: int = 0  # 0: the calibrated server's (found by calibration), else 1024
    max_batched_tokens: int = 0  # 0: the calibrated server's, else 8192
    kv_tokens: Optional[float] = None  # None: the calibrated server's
    prefix_caching: bool = True  # vLLM's default: a preempted request resumes from cached blocks


# ----------------------------------------------------------------------------- simulator


@dataclass
class SimResult:
    rate: float
    attainment: float
    ttft_p90: float
    tpot_p90: float
    mean_running: float
    preemptions: int
    stable: bool
    ttft_p50: float = 0.0
    tpot_p50: float = 0.0
    steps_per_s: float = 0.0  # comparable to vllm:iteration_tokens_total_count over time
    tokens_per_step: float = 0.0
    ttft_mean: float = 0.0
    tpot_mean: float = 0.0  # mean over requests of their own TPOT, as vLLM's histogram _sum/_count


class _Req:
    __slots__ = ("arr", "prompt", "out", "done", "gen", "first", "end", "blocks", "pre", "kept", "ready", "seen",
                 "hashes", "unit", "refs", "shared")  # fmt: skip

    def __init__(self, arr: float, prompt: int, out: int, hashes: Optional[List[int]] = None, unit: int = 0):
        self.arr, self.prompt, self.out = arr, prompt, out
        self.hashes = hashes  # prefix-cache units, in order: equal ids, equal tokens
        self.unit = unit  # tokens per unit
        self.refs: List[int] = []  # units this request holds a reference to (blocks not in self.blocks)
        self.shared = 0  # blocks held through refs
        self.pre = prompt  # tokens to prefill: the prompt, plus generated tokens after a preemption
        self.kept = 0  # generated tokens folded into pre (recomputed, not regenerated)
        self.done = 0  # of pre, computed
        self.gen = 0  # output tokens produced
        self.first = -1.0
        self.end = -1.0
        self.blocks = 0
        self.ready = -1.0  # handed to the engine by the API server
        self.seen = [-1.0, -1.0]  # first and last token delivered to the client


def resolve_spec(spec: EngineSpec, model: TwinModel) -> EngineSpec:
    """Fill the limits left at 0 with the calibrated server's, else vLLM's large-GPU defaults."""
    if spec.max_num_seqs and spec.max_batched_tokens:
        return spec
    return dataclasses.replace(
        spec,
        max_num_seqs=spec.max_num_seqs or model.batch_cap or 1024,
        max_batched_tokens=spec.max_batched_tokens or model.max_batched_tokens or 8192,
    )


def simulate(
    model: TwinModel,
    spec: EngineSpec,
    workload: Workload,
    rate: float,
    slo_ttft: float,
    slo_tpot: float,
    n_requests: int = 2000,
    seed: int = 0,
    token_ratio: float = 1.0,
    token_offset: int = 0,
) -> SimResult:
    """Discrete-event simulation of a vLLM-style scheduler (Poisson or bursty arrivals, see Workload)."""
    spec = resolve_spec(spec, model)
    rng = random.Random(seed * 7919 + int(rate * 1000))
    arrivals: List[_Req] = []
    t = 0.0
    tr = workload.trace
    if tr:
        # Replay the trace from a random start: its own gaps, scaled to `rate`, and its own
        # prompt and output lengths, request by request (bursts of long prompts stay bursts).
        k, n = rng.randrange(len(tr)), len(tr)
        scale = workload.trace_rate / rate
        for j in range(n_requests):
            a, b = tr[(k + j) % n], tr[(k + j + 1) % n]
            t += (max(0.0, b.t - a.t) if (k + j + 1) % n else 1.0 / workload.trace_rate) * scale
            arrivals.append(_Req(t, max(1, int(b.n_in * token_ratio) + token_offset), max(1, b.n_out),
                                 b.hashes, int(b.block * token_ratio)))  # fmt: skip
    plen = getattr(workload, "prefix_len", 0)
    for _ in range(0 if tr else n_requests):
        t += workload.gap(rng, rate)
        n_in, n_out = _lengths(workload, rng)
        if plen:  # one of the shared prefixes, then the request's own text
            g = rng.randrange(workload.prefix_groups)
            n_in = plen + max(8, n_in - plen)
            arrivals.append(_Req(t, max(1, int(n_in * token_ratio) + token_offset), n_out, [-1 - g],
                                 int(plen * token_ratio)))  # fmt: skip
        else:
            arrivals.append(_Req(t, max(1, int(n_in * token_ratio) + token_offset), n_out))
    horizon = t
    kv_blocks = int((spec.kv_tokens or model.kv_tokens) // model.block_size)
    bs = model.block_size
    free = kv_blocks
    waiting: Deque[_Req] = deque()
    running: List[_Req] = []
    now, i = 0.0, 0
    preempt = 0
    run_area = 0.0
    n_steps, n_step_tokens, busy = 0, 0, 0.0
    finished: List[_Req] = []
    budget_cap = spec.max_batched_tokens
    # Prefix cache (vLLM v1): full blocks of a prompt are cached by content. A unit in use is
    # shared by reference; at zero references its blocks go back to the free pool but stay
    # cached, least recently used first out when new blocks are needed.
    active: Dict[int, int] = {}
    lru: "OrderedDict[int, int]" = OrderedDict()
    lru_blocks = 0
    use_prefix = spec.prefix_caching

    def take(n: int) -> None:
        nonlocal free, lru_blocks
        free -= n
        while lru_blocks > free and lru:
            _h, nb = lru.popitem(last=False)
            lru_blocks -= nb

    def release(r: _Req) -> None:
        nonlocal free, lru_blocks
        free += r.blocks
        r.blocks = 0
        nb = r.unit // bs
        for h in r.refs:
            c = active[h] - 1
            if c:
                active[h] = c
            else:
                del active[h]
                lru[h] = nb
                lru_blocks += nb
                free += nb
        r.refs, r.shared = [], 0

    # The API server runs beside the engine, one job at a time in arrival order: taking in
    # a request (HTTP, tokenization), which the engine waits for, and delivering the
    # engine's output, which the client waits for. Output that piles up while it is busy
    # goes out as one batch. Without its CPU costs, requests reach the engine after a
    # fixed front-end latency.
    api_on = any((model.fe_req, model.fe_tok, model.fe_step, model.fe_gen))
    inf = float("inf")

    def api_cost(r: _Req) -> float:
        return model.fe_req + model.fe_tok * r.prompt

    def avail(r: _Req) -> float:  # reaches the API server's queue
        lat = model.frontend + model.frontend_per_token * r.prompt
        return r.arr + (max(0.0, lat - api_cost(r)) if api_on else lat)

    api_t = 0.0
    out_q: List[Tuple[float, int, List[Tuple[_Req, int]]]] = []
    out_head = 0
    ready_q: Deque[_Req] = deque()

    def advance_api(limit: float) -> None:
        nonlocal api_t, out_head, i
        while True:
            a = avail(arrivals[i]) if i < len(arrivals) else inf
            o = out_q[out_head][0] if api_on and out_head < len(out_q) else inf
            start = max(api_t, min(a, o))
            if start > limit or start == inf:
                return
            if not api_on:
                arrivals[i].ready = a
                ready_q.append(arrivals[i])
                i += 1
                continue
            if o <= a:
                tok, evs = 0, []
                while out_head < len(out_q) and out_q[out_head][0] <= start:
                    tok += out_q[out_head][1]
                    evs += out_q[out_head][2]
                    out_head += 1
                api_t = start + model.fe_step + model.fe_gen * tok
                for r, kind in evs:
                    r.seen[kind] = api_t
            else:
                r = arrivals[i]
                i += 1
                api_t = start + api_cost(r)
                r.ready = api_t
                ready_q.append(r)

    # A step that takes in newly arrived requests stalls the engine beyond their prefill
    # (admission): charged once to the next step, however many arrived.
    fe_pending = 0.0

    while i < len(arrivals) or ready_q or waiting or running:
        advance_api(now)
        while ready_q and ready_q[0].ready <= now:
            r = ready_q.popleft()
            waiting.append(r)
            fe_pending = model.arrival_cost
        if not waiting and not running:
            if not ready_q and i < len(arrivals):
                advance_api(max(api_t, now, avail(arrivals[i])))
            if ready_q:
                now = max(now, ready_q[0].ready)
            continue
        if len(waiting) > 20 * spec.max_num_seqs + 5000:
            break  # hopelessly overloaded
        budget = budget_cap
        preempted_now = False
        dec_n = 0
        dec_ctx = 0
        pre_tok = 0
        n_chunks = 0
        attn = 0.0
        attn_prior = 0.0
        sched: List[Tuple[_Req, int]] = []
        fin: List[_Req] = []
        n_fast = 0
        # running requests first (decode, or continue a chunked prefill), in admission order
        k = 0
        n_run = len(running)
        while k < n_run:
            r = running[k]
            if budget <= 0:
                break
            if r.done >= r.pre:
                # decoding: one token; a new block only when it crosses a block boundary
                ctx = r.done + r.gen - r.kept
                if ctx < (r.blocks + r.shared) * bs:
                    # settled here rather than after the step: no preemption reaches an
                    # earlier request, so this token is certain
                    r.gen += 1
                    if r.gen >= r.out:
                        fin.append(r)
                    budget -= 1
                    dec_n += 1
                    n_fast += 1
                    dec_ctx += ctx
                    k += 1
                    continue
                n = 1
            else:
                n = min(r.pre - r.done, budget)
            need = -(-(r.done + r.gen - r.kept + n) // bs) - r.blocks - r.shared
            lost = False
            while need > free and running:
                victim = running.pop()  # preempt the newest; it recomputes, keeping its tokens
                n_run -= 1
                release(victim)
                victim.done = 0
                victim.pre, victim.kept = victim.prompt + victim.gen, victim.gen
                waiting.appendleft(victim)
                preempt += 1
                preempted_now = True
                if victim is r:
                    lost = True
                    break
            if lost:
                break
            if need > 0:
                take(need)
                r.blocks += need
            sched.append((r, n))
            budget -= n
            if n == 1 and r.done >= r.pre:
                dec_n += 1
                dec_ctx += r.done + r.gen - r.kept
            else:
                pre_tok += n
                n_chunks += 1
                attn += n * (r.done + n / 2)
                attn_prior += n * r.done
            k += 1
        # admit new requests (vLLM v1 admits none in a step that had to preempt)
        while waiting and budget > 0 and len(running) < spec.max_num_seqs and not preempted_now:
            r = waiting[0]
            if r.kept and spec.prefix_caching and r.done == 0:
                r.done = r.pre - 1  # resumed after preemption: its freed blocks are prefix-cache hits
            hits: List[int] = []
            from_lru = 0
            if use_prefix and r.hashes and r.done == 0 and r.unit >= bs:
                nb = r.unit // bs
                for j, h in enumerate(r.hashes):
                    if (j + 1) * r.unit > r.prompt or not (h in active or h in lru):
                        break
                    hits.append(h)
                    from_lru += nb if h in lru else 0
                if hits:  # vLLM recomputes at least the prompt's last token
                    r.done = min(len(hits) * r.unit, r.pre - 1)
            shared = len(hits) * (r.unit // bs) if hits else 0
            n = min(r.pre - r.done, budget)
            need = max(0, -(-(r.done + n) // bs) - shared)
            if need + from_lru > free:
                if r.kept and spec.prefix_caching and r.done == r.pre - 1:
                    r.done = 0
                if hits:
                    r.done = 0
                break
            waiting.popleft()
            for h in hits:
                if h in lru:
                    lru_blocks -= lru.pop(h)
                    free -= r.unit // bs
                    active[h] = 1
                else:
                    active[h] += 1
            r.refs, r.shared = list(hits), shared
            take(need)
            r.blocks = need
            running.append(r)
            sched.append((r, n))
            budget -= n
            pre_tok += n
            n_chunks += 1
            attn += n * (r.done + n / 2)
            attn_prior += n * r.done
        if not sched and not dec_n:
            now = max(now + 1e-4, ready_q[0].ready if ready_q else now + 1e-3)
            continue
        base = model.decode(max(1, dec_n))
        dt = model.decode_scale * max(0.5 * base, base + model.ctx_term(dec_n, dec_ctx))
        if pre_tok:
            dt += model.prefill_scale * (
                model.prefill(pre_tok, n_chunks, attn_prior, attn)
                + (model.ctx_mixed + model.mix_ctx(dec_n)) * dec_ctx
                + model.mix_extra(dec_n)
                + (model.mix_seq(pre_tok) * (dec_n - MIX_SEQ_REF) if dec_n else 0.0)
            )
        # vLLM schedules the next step on the CPU while the GPU runs this one, so the CPU's
        # per-sequence work bounds the whole step rather than adding to it.
        dt = max(dt, model.cpu_step_per_seq * len(running))
        dt += fe_pending
        fe_pending = 0.0
        run_area += len(running) * dt
        n_steps += 1
        busy += dt
        now += dt
        evs: List[Tuple[_Req, int]] = []
        n_out = n_fast
        n_step_tokens += n_fast
        ended = bool(fin)
        for r in fin:
            r.end = now
            evs.append((r, 1))
        for r, n in sched:
            n_step_tokens += n
            pre = r.pre
            if r.done < pre:
                if r.done + n >= pre:
                    n_out += 1
                r.done += n
                if r.done >= pre and use_prefix and r.hashes and r.first < 0 and r.unit >= bs:
                    # its prompt's units are now cached: hand their blocks to the cache
                    nb = r.unit // bs
                    for j in range(len(r.refs), len(r.hashes)):
                        h = r.hashes[j]
                        if (j + 1) * r.unit > r.prompt or h in active or h in lru or r.blocks < nb:
                            break
                        active[h] = 1
                        r.refs.append(h)
                        r.blocks -= nb
                        r.shared += nb
                if r.done >= pre:  # prefill (or recompute) done: it samples a token
                    r.gen += 1
                    if r.first < 0:
                        r.first = now
                        evs.append((r, 0))
                    if r.gen >= r.out:
                        r.end = now
                        evs.append((r, 1))
                        ended = True
            else:
                n_out += 1
                r.gen += 1
                if r.gen >= r.out:
                    r.end = now
                    evs.append((r, 1))
                    ended = True
        if api_on:
            out_q.append((now, n_out, evs))
        if ended:
            for r in running:
                if r.end >= 0:
                    release(r)
                    finished.append(r)
            running = [r for r in running if r.end < 0]
    advance_api(inf)  # deliver what is left
    warm = horizon * 0.15
    meas = [r for r in arrivals if r.arr >= warm]
    ok = 0
    ttfts, tpots = [], []
    for r in meas:
        if r.end < 0:
            continue
        first, end = (r.seen[0], r.seen[1]) if api_on else (r.first, r.end)
        ttft = first - r.arr
        tpot = (end - first) / max(1, r.out - 1)
        ttfts.append(ttft)
        tpots.append(tpot)
        ok += ttft <= slo_ttft and tpot <= slo_tpot
    from kvscope.tune import percentile

    unfinished = sum(1 for r in meas if r.end < 0)

    # Growth test, like tune's trend check: requests in the system late in the run vs mid-run.
    # Past a front-end or decode cliff the queue grows for as long as arrivals continue.
    arr_t = [r.arr for r in arrivals]  # already in arrival order
    end_t = sorted(r.end for r in arrivals if r.end >= 0)

    def in_system(t0: float, t1: float) -> float:
        pts = [t0 + (t1 - t0) * k / 20 for k in range(21)]
        return statistics.mean(bisect.bisect_right(arr_t, t) - bisect.bisect_right(end_t, t) for t in pts)

    mid, late = in_system(0.4 * horizon, 0.6 * horizon), in_system(0.8 * horizon, horizon)
    # Heavy-tailed outputs make the count wander by tens; real growth past a cliff does not
    # stop, so it must be large as well as relative.
    growing = late > 1.5 * mid + 10
    return SimResult(
        rate=rate,
        attainment=ok / max(1, len(meas)),
        ttft_p90=percentile(ttfts, 0.9),
        tpot_p90=percentile(tpots, 0.9),
        mean_running=run_area / max(now, 1e-9),
        steps_per_s=n_steps / max(busy, 1e-9),
        tokens_per_step=n_step_tokens / max(1, n_steps),
        preemptions=preempt,
        stable=unfinished < 0.02 * len(meas) and not growing,
        ttft_p50=percentile(ttfts, 0.5),
        tpot_p50=percentile(tpots, 0.5),
        ttft_mean=statistics.mean(ttfts) if ttfts else 0.0,
        tpot_mean=statistics.mean(tpots) if tpots else 0.0,
    )


def _lengths(workload: Workload, rng: random.Random) -> Tuple[int, int]:
    if workload.rows:
        prompt, out = rng.choice(workload.rows)
        return max(1, len(prompt) // 4), out
    return max(8, workload._length(workload.input_len, rng)), max(2, workload._length(workload.output_len, rng))


def predict_capacity(
    model: TwinModel,
    spec: EngineSpec,
    workload: Workload,
    slo_ttft: float,
    slo_tpot: float,
    target: float = 0.9,
    seeds: Sequence[int] = (0, 1),
    n_requests: int = 1500,
    token_ratio: float = 1.0,
    hi: float = 0.0,
    token_offset: int = 31,
    window: bool = True,
) -> float:
    """Highest Poisson rate whose simulated attainment (mean over seeds) meets the target.

    The defaults are the settings every pre-registered validation round used
    (docs/validation): every command predicts with them, so they all give the same number."""

    def ok(rate: float) -> bool:
        # about 90 s of traffic, the length of a long tune window
        n = int(min(12000, max(n_requests, rate * 90))) if window else n_requests
        # Stop at the first seed that settles the answer: an unstable run fails the rate, and
        # so does attainment too low for the mean to reach the target. Same answer, but an
        # overloaded rate (the slowest to simulate) costs one run, not one per seed.
        total = 0.0
        for k, s in enumerate(seeds):
            r = simulate(model, spec, workload, rate, slo_ttft, slo_tpot, n, s, token_ratio, token_offset)
            total += r.attainment
            if not r.stable or total + (len(seeds) - k - 1) < target * len(seeds):
                return False
        return total / len(seeds) >= target

    # upper bound: decode throughput at the batch cap
    spec = resolve_spec(spec, model)
    if hi <= 0:
        cap = min(spec.max_num_seqs, 512)
        hi = 2.0 * cap / (model.decode(cap) * max(1, workload.output_len))
    lo = 0.0
    while ok(hi):
        lo, hi = hi, hi * 2
    for _ in range(14):
        mid = (lo + hi) / 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.005 * hi:
            break
    return lo


def _predict_job(job) -> float:
    model, spec, workload, slo_ttft, slo_tpot, kw = job
    return predict_capacity(model, spec, workload, slo_ttft, slo_tpot, **kw)


def predict_many(
    jobs: Sequence[Tuple[TwinModel, EngineSpec, Workload, float, float, Dict[str, object]]],
) -> List[float]:
    """predict_capacity for each (model, spec, workload, slo_ttft, slo_tpot, kwargs) job, in
    parallel processes (each takes seconds to tens of seconds), in the order given."""
    if len(jobs) <= 1:
        return [_predict_job(j) for j in jobs]
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    workers = max(1, min(len(jobs), os.cpu_count() or 1))
    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            return list(ex.map(_predict_job, jobs))
    except (OSError, RuntimeError):  # no processes available here: do it in this one
        return [_predict_job(j) for j in jobs]


def predict_capacities(
    models: Sequence[TwinModel], spec: EngineSpec, workload: Workload, slo_ttft: float, slo_tpot: float, **kw
) -> List[float]:
    """predict_capacity for each model (several calibrations of one server), sorted."""
    return sorted(predict_many([(m, spec, workload, slo_ttft, slo_tpot, kw) for m in models]))


def predict_capacity_range(
    models: Sequence[TwinModel], spec: EngineSpec, workload: Workload, slo_ttft: float, slo_tpot: float, **kw
) -> Tuple[float, float, float]:
    """(low, median, high) capacity over several calibrations of the same server.

    One calibration is a sample: repeated ones move the prediction by a few percent, and by
    more when the answer rests on extrapolating the decode table. Report the spread instead
    of hiding it behind one number."""
    caps = sorted(predict_capacity(m, spec, workload, slo_ttft, slo_tpot, **kw) for m in models)
    return caps[0], statistics.median(caps), caps[-1]


def capacity_sensitivity(
    model: TwinModel,
    spec: EngineSpec,
    workload: Workload,
    capacity: float,
    slo_ttft: float,
    slo_tpot: float,
    seeds: Sequence[int] = (0, 1, 2),
) -> float:
    """How far the capacity moves, as a fraction of it, when attainment moves by 0.05: from the
    slope of the twin's attainment over 0.85-1.15x the predicted capacity (least squares).

    Where attainment falls off a cliff past capacity (most scenarios) this is 1-3%. Where it
    falls slowly, a measurement of the capacity is noisy: the attainment of one window is a
    sample (about +-0.03 on 130 requests), and that moves the 90% crossing by this much. Long
    prompts with short outputs on a GPU with slow prefill are the case seen: each arrival
    brings a ~300 ms step, and whether a request's TPOT passes depends on how many land in
    its lifetime (docs/validation/longprompt: one scenario measured 1.48 and 1.95 req/s)."""
    if capacity <= 0:
        return 0.0

    def att(rate: float) -> float:
        n = int(min(12000, max(1500, rate * 90)))
        return statistics.mean(
            simulate(model, spec, workload, rate, slo_ttft, slo_tpot, n, s, token_offset=31).attainment for s in seeds
        )

    xs = (0.85, 0.95, 1.05, 1.15)
    ys = [att(x * capacity) for x in xs]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = -sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return 0.05 / max(slope, 0.05)  # attainment per unit of relative rate; at most 100%


# Above this, a capacity is "soft": attainment falls slowly past it, and one measurement of it is
# noisy. On 63 pre-registered truths (docs/validation/longprompt) the 16 above it missed by 13.4%
# on average, the rest by 9.0%; one of them measured 1.48 and 1.95 req/s on two runs.
SOFT_SENSITIVITY = 0.05


def soft_capacity_note(sensitivity: float) -> str:
    """A note for a soft capacity, or "" (see capacity_sensitivity)."""
    if sensitivity < SOFT_SENSITIVITY:
        return ""
    return (
        f"the SLO attainment falls slowly past this rate: 0.05 of attainment is {sensitivity:.0%} of the rate. "
        "A single measurement of this capacity is noisy (two runs of one such scenario gave 1.48 and "
        "1.95 req/s); measure it several times, and expect it to vary with small changes in speed."
    )


def cpu_regime_warning(
    model: TwinModel, spec: EngineSpec, workload: Workload, rate: float, slo_ttft: float, slo_tpot: float
) -> str:
    """A note when the predicted operating point runs near the batch at which calibration saw
    the server go at a CPU pace. The twin models that regime (a CPU floor per running sequence),
    but it is where its error is largest (held-out, 0.5B: 8-25% under)."""
    if model.cpu_paced_batch <= 0 or rate <= 0:
        return ""
    r = simulate(model, spec, workload, rate, slo_ttft, slo_tpot, 1500, 0, token_offset=31)
    if r.mean_running < 0.75 * model.cpu_paced_batch:
        return ""
    return (
        f"about {r.mean_running:.0f} requests would be running; past ~{model.cpu_paced_batch:.0f} this server "
        "went at a CPU pace in calibration. The twin models that regime but is least accurate there "
        "(held-out, 0.5B: 8-25% under the real capacity). Confirm it with `kvscope tune`."
    )
