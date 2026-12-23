"""`kvscope tune`: measure how much load a running vLLM / SGLang server sustains, and why not more.

Methodology (see docs/tune-methodology.md for the full write-up):

1. Capacity probe (closed loop). Keep c requests in flight for c = 1, 2, 4, ... until
   throughput stops growing. Gives the peak request rate X_max and a concurrency table.
2. Goodput sweep (open loop). Requests arrive as a Poisson process at fixed rates around
   X_max. Arrival times are scheduled in advance and latency is measured from the scheduled
   arrival, so a slow server cannot slow the client down (no coordinated omission).
   A request "meets the SLO" when TTFT <= slo_ttft and mean time per output token
   <= slo_tpot; goodput is the rate of such requests (as in DistServe, OSDI'24).
3. Max sustainable rate. The highest rate whose SLO attainment is >= the target (90% by
   default), refined by bisection between the last passing and first failing rate.
   Each rate runs until a 99% batch-means interval for attainment clears the target
   (adaptive windows), with a warm-up of two request lifetimes.
4. Attribution. /metrics is sampled throughout. At the first failing rate the scheduler
   state (queueing, KV occupancy, preemptions, running vs the batch cap) plus which SLO
   failed (TTFT or TPOT) names the bottleneck and the engine flags that move it.
5. Self-check. Little's law: mean in-flight requests seen by the client (lambda * W) should
   match running + waiting reported by the server. A mismatch flags other traffic on the
   server or a broken measurement.

Standard library only.
"""

from __future__ import annotations

import bisect
import itertools
import json
import math
import multiprocessing
import os
import queue
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from kvscope import __version__
from kvscope import net as _net
from kvscope.scraper import MetricsScraper

# (KV memory flag, batch-size cap flag, prefill chunk flag) per engine.
TUNE_FLAGS: Dict[str, Tuple[str, str, str]] = {
    "vllm": ("--gpu-memory-utilization", "--max-num-seqs", "--max-num-batched-tokens"),
    "sglang": ("--mem-fraction-static", "--max-running-requests", "--chunked-prefill-size"),
}

_WORDS = (
    "the cache keeps every token of a request so decoding can reuse attention keys and values "
    "while the scheduler decides which sequences fit into the next batch on the device"
).split()

_UA = {"User-Agent": f"kvscope/{__version__}"}


# ----------------------------------------------------------------------------- workload


class Workload:
    """Synthetic or dataset-driven requests: (prompt, max_tokens).

    Synthetic prompts start with random numbers, so no two requests share a cached prefix
    and the prefix cache does not inflate results. Lengths are fixed, or log-normal with
    the given mean (sigma 0.6, clipped to [1/4, 4] x mean), which is closer to chat traffic.
    A dataset is a JSONL file with {"prompt": ..., "max_tokens": ...} or ShareGPT-style
    {"conversations": [{"value": ...}, {"value": ...}]} rows.

    Arrivals are Poisson by default (burstiness 1). Production LLM traffic is burstier: its
    inter-arrival times have a coefficient of variation above 1 (BurstGPT, ServeGen). With
    burstiness = CV > 1 they are Gamma-distributed with that CV and the same mean rate.
    """

    def __init__(
        self,
        input_len: int = 512,
        output_len: int = 128,
        dist: str = "fixed",
        dataset: Optional[str] = None,
        seed: int = 0,
        burstiness: float = 1.0,
        trace: Optional[str] = None,
        prefix_len: int = 0,
        prefix_groups: int = 1,
    ):
        if dist not in ("fixed", "lognormal"):
            raise ValueError(f"unknown length distribution: {dist}")
        if not burstiness > 0:
            raise ValueError("burstiness (the CV of inter-arrival times) must be positive")
        self.burstiness = burstiness
        # Shared prefixes: every prompt starts with one of `prefix_groups` fixed texts of
        # `prefix_len` tokens (a system prompt, a few-shot block), then its own text.
        if prefix_len < 0 or prefix_groups < 1:
            raise ValueError("prefix length must be >= 0 and prefix groups >= 1")
        self.prefix_len, self.prefix_groups = prefix_len, prefix_groups
        self.input_len = input_len
        self.output_len = output_len
        self.dist = dist
        self.seed = seed
        self.rows: List[Tuple[str, int]] = []
        self.trace: List[TraceRow] = []
        self.trace_name = ""
        self._cursor: Dict[int, List[int]] = {}
        if trace:
            self.trace = load_trace(trace)
            if len(self.trace) < 2:
                raise ValueError(f"{trace}: fewer than two usable requests")
            self.trace_name = Path(trace).name
            span = self.trace[-1].t - self.trace[0].t
            self.trace_rate = (len(self.trace) - 1) / span if span > 0 else 0.0
            if self.trace_rate <= 0:
                raise ValueError(f"{trace}: all requests have the same timestamp")
            self.input_len = int(statistics.mean(r.n_in for r in self.trace))
            self.output_len = int(statistics.mean(r.n_out for r in self.trace))
        if dataset:
            self.rows = load_dataset(dataset, output_len)
            if not self.rows:
                raise ValueError(f"no usable rows in {dataset}")

    def describe(self) -> str:
        bursty = f", bursty arrivals (CV {self.burstiness:g})" if self.burstiness != 1.0 else ""
        if self.trace:
            gaps = [b.t - a.t for a, b in zip(self.trace, self.trace[1:])]
            cv = statistics.pstdev(gaps) / statistics.mean(gaps) if statistics.mean(gaps) > 0 else 0.0
            shared = " with prefix hashes" if self.trace[0].hashes is not None else ""
            return (f"trace {self.trace_name} ({len(self.trace)} requests{shared}, mean {self.input_len} in / "
                    f"{self.output_len} out, arrivals CV {cv:.1f}, recorded at {self.trace_rate:.2f} req/s)")  # fmt: skip
        if self.rows:
            return f"dataset ({len(self.rows)} rows){bursty}"
        pre = ""
        if self.prefix_len:
            groups = f", {self.prefix_groups} of them" if self.prefix_groups > 1 else ""
            pre = f", shared {self.prefix_len}-token prefix{groups}"
        return f"{self.input_len} in / {self.output_len} out tokens ({self.dist}){pre}{bursty}"

    def _cur(self, rng: random.Random) -> List[int]:
        # Each rate level has its own rng: it replays the trace from its own random start.
        c = self._cursor.get(id(rng))
        if c is None:
            start = rng.randrange(len(self.trace))
            c = self._cursor[id(rng)] = [start, start]
        return c

    def gap(self, rng: random.Random, rate: float) -> float:
        """Time to the next arrival: exponential (Poisson), Gamma with CV = burstiness, or the
        trace's own gaps scaled to `rate` (its pattern of bursts, at the requested mean rate)."""
        if self.trace:
            c = self._cur(rng)
            i, n = c[0], len(self.trace)
            c[0] += 1
            a, b = self.trace[i % n], self.trace[(i + 1) % n]
            g = b.t - a.t if (i + 1) % n else 1.0 / self.trace_rate  # wrap: one mean gap
            return max(0.0, g) * self.trace_rate / rate
        if self.burstiness == 1.0:
            return rng.expovariate(rate)
        k = 1.0 / (self.burstiness * self.burstiness)
        return rng.gammavariate(k, 1.0 / (k * rate))

    def _length(self, mean: int, rng: random.Random) -> int:
        if self.dist == "fixed":
            return mean
        sigma = 0.6
        val = rng.lognormvariate(math.log(mean) - sigma * sigma / 2, sigma)
        return int(min(4 * mean, max(mean / 4, val)))

    def sample(self, rng: random.Random) -> Tuple[str, int]:
        if self.trace:
            c = self._cur(rng)
            row = self.trace[c[1] % len(self.trace)]
            c[1] += 1
            return trace_prompt(row, rng), max(1, row.n_out)
        if self.rows:
            return rng.choice(self.rows)
        n_in = max(8, self._length(self.input_len, rng))
        n_out = max(2, self._length(self.output_len, rng))
        if self.prefix_len:
            g = rng.randrange(self.prefix_groups)
            own = max(8, n_in - self.prefix_len)
            head = " ".join(str(rng.randint(0, 10**9)) for _ in range(4))
            body = " ".join(rng.choice(_WORDS) for _ in range(own - 8))
            return f"{shared_prefix(g, self.prefix_len)} {head} {body}", n_out
        head = " ".join(str(rng.randint(0, 10**9)) for _ in range(4))
        body = " ".join(rng.choice(_WORDS) for _ in range(n_in - 8))
        return f"{head} {body}", n_out


def shared_prefix(group: int, n_tokens: int) -> str:
    """The same text for the same group, about n_tokens long, different across groups from its first token."""
    r = random.Random(group * 1_000_033 + 17)
    return f"p{group} " + " ".join(r.choice(_WORDS) for _ in range(max(1, n_tokens - 1)))


@dataclass
class TraceRow:
    t: float  # arrival, seconds
    n_in: int
    n_out: int
    hashes: Optional[List[int]] = None  # prefix block ids (Mooncake): equal ids, equal text
    block: int = 512  # tokens per hashed block


def _num(d: Dict[str, object], *keys: str) -> Optional[float]:
    for k in keys:
        v = d.get(k)
        if v not in (None, ""):
            return float(v)  # type: ignore[arg-type]
    return None


def load_trace(path: str) -> List[TraceRow]:
    """A request trace: Mooncake-style JSONL ({"timestamp": ms, "input_length", "output_length",
    "hash_ids"}), BurstGPT CSV (Timestamp in s, "Request tokens", "Response tokens"; rows with
    no response are skipped), or JSONL/CSV with time (s) / input_len / output_len."""
    import csv

    rows: List[TraceRow] = []
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith(".csv"):
        recs: List[Dict[str, object]] = list(csv.DictReader(text.splitlines()))
    else:
        recs = [json.loads(x) for x in text.splitlines() if x.strip()]
    for d in recs:
        if "timestamp" in d and ("input_length" in d or "hash_ids" in d):
            t = float(d["timestamp"]) / 1000.0  # type: ignore[arg-type]  # Mooncake: milliseconds
        else:
            t = _num(d, "Timestamp", "time", "arrival_time", "timestamp")  # type: ignore[assignment]
        n_in = _num(d, "input_length", "Request tokens", "input_len", "prompt_tokens")
        n_out = _num(d, "output_length", "Response tokens", "output_len", "completion_tokens")
        if t is None or not n_in or not n_out:
            continue
        h = d.get("hash_ids")
        rows.append(TraceRow(t, int(n_in), int(n_out), [int(x) for x in h] if isinstance(h, list) else None))
    rows.sort(key=lambda r: r.t)
    return rows


def trace_prompt(row: TraceRow, rng: random.Random) -> str:
    """Synthetic text of row.n_in tokens. With prefix hashes, block k's text is a function of
    its hash id, so requests that share leading blocks in the trace share a cached prefix here."""
    if row.hashes is None:
        head = " ".join(str(rng.randint(0, 10**9)) for _ in range(4))
        return head + " " + " ".join(rng.choice(_WORDS) for _ in range(max(1, row.n_in - 8)))
    parts: List[str] = []
    left = row.n_in
    for h in row.hashes:
        if left <= 0:
            break
        n = min(row.block, left)
        r = random.Random(h * 1_000_003 + 7)
        parts.append(f"b{h} " + " ".join(r.choice(_WORDS) for _ in range(max(1, n - 1))))
        left -= n
    if left > 0:
        parts.append(" ".join(rng.choice(_WORDS) for _ in range(left)))
    return " ".join(parts)


def load_dataset(path: str, default_out: int) -> List[Tuple[str, int]]:
    rows: List[Tuple[str, int]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj.get("prompt"), str):
            rows.append((obj["prompt"], int(obj.get("max_tokens") or default_out)))
            continue
        conv = obj.get("conversations") or obj.get("conversation") or []
        if len(conv) >= 2 and isinstance(conv[0], dict):
            prompt = conv[0].get("value") or conv[0].get("content") or ""
            reply = conv[1].get("value") or conv[1].get("content") or ""
            if prompt:
                # ~4 characters per token for the reply length, as other serving benchmarks do
                rows.append((prompt, max(2, min(4 * default_out, len(reply) // 4 or default_out))))
    return rows


# ----------------------------------------------------------------------------- client


@dataclass
class RequestResult:
    ok: bool
    ttft: float = 0.0  # seconds from scheduled arrival to the first token
    latency: float = 0.0  # seconds from scheduled arrival to the last token
    output_tokens: int = 0
    error: str = ""
    prompt_tokens: int = 0  # from the server's usage block, 0 if not reported

    @property
    def tpot(self) -> float:
        """Mean seconds per output token after the first."""
        if self.output_tokens <= 1:
            return 0.0
        return (self.latency - self.ttft) / (self.output_tokens - 1)


def _base_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    for suffix in ("/metrics", "/v1"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    return url


def _get_json(url: str, timeout: float = 5.0) -> Dict[str, object]:
    req = urllib.request.Request(url, headers=_UA)
    with _net.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data if isinstance(data, dict) else {}


def _connect_hint(exc: BaseException) -> str:
    """One line on what to try, for the usual reasons a server cannot be reached."""
    reason = getattr(exc, "reason", exc)
    text = str(reason).lower()
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
        return "\n  hint: this is not an OpenAI-compatible server; give the base URL (http://host:port), not a path"
    if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403):
        return "\n  hint: the server wants an API key; kvscope sends none, so serve without --api-key to measure it"
    if "refused" in text:
        return (
            "\n  hint: nothing listens there. Is the server up and its port right? A vLLM server in docker "
            "needs --network host or -p PORT:PORT"
        )
    if "timed out" in text or isinstance(reason, TimeoutError):
        return "\n  hint: no answer; a firewall, a wrong host, or a server still loading the model (wait and retry)"
    if "nodename nor servname" in text or "name or service not known" in text:
        return "\n  hint: the host name does not resolve; check the URL"
    if "closed connection" in text or "connection reset" in text:
        return (
            "\n  hint: the connection was cut without an answer: not an HTTP server, or a VPN / proxy in "
            "TUN mode intercepting the address"
        )
    if isinstance(exc, ValueError):
        return "\n  hint: the answer was not JSON; is this a vLLM / SGLang server?"
    return ""


def fetch_model(base_url: str) -> str:
    try:
        data = _get_json(base_url + "/v1/models")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ConnectionError(f"could not list models at {base_url}/v1/models: {exc}{_connect_hint(exc)}") from exc
    models = data.get("data") or []
    if not isinstance(models, list) or not models:
        raise ConnectionError(f"{base_url}/v1/models lists no models")
    return str(models[0].get("id"))


def fetch_server_version(base_url: str) -> str:
    for path, key in (("/version", "version"), ("/get_server_info", "version")):
        try:
            val = _get_json(base_url + path, timeout=3.0).get(key)
        except (urllib.error.URLError, OSError, ValueError):
            continue
        if val:
            return str(val)
    return ""


def stream_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float = 300.0,
    ignore_eos: bool = True,
    t0: Optional[float] = None,
) -> RequestResult:
    """Send one streaming /v1/completions request. Times are measured from t0 (default: now)."""
    payload: Dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True  # fixed output length, so runs are comparable
    req = urllib.request.Request(
        base_url + "/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **_UA},
        method="POST",
    )
    start = time.perf_counter() if t0 is None else t0
    ttft = 0.0
    chunks = 0
    usage_tokens: Optional[int] = None
    prompt_tokens = 0
    try:
        with _net.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                usage = obj.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    usage_tokens = int(usage["completion_tokens"])
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                choices = obj.get("choices") or []
                if choices and choices[0].get("text"):
                    if chunks == 0:
                        ttft = time.perf_counter() - start
                    chunks += 1
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:200].strip()
        return RequestResult(ok=False, error=f"HTTP {exc.code}: {body}")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return RequestResult(ok=False, error=str(exc))
    latency = time.perf_counter() - start
    if chunks == 0:
        return RequestResult(ok=False, latency=latency, error="no tokens streamed")
    return RequestResult(
        ok=True, ttft=ttft, latency=latency, output_tokens=usage_tokens or chunks, prompt_tokens=prompt_tokens
    )


Sender = Callable[..., RequestResult]


class _Client:
    """Wraps the sender; drops ignore_eos once if the engine rejects it."""

    def __init__(self, base_url: str, model: str, send: Sender, timeout: float):
        self.base_url = base_url
        self.model = model
        self.send = send
        self.timeout = timeout
        self.ignore_eos = True
        self._lock = threading.Lock()
        self.n_ok = 0
        self.prompt_tokens = 0
        self.output_tokens = 0

    def __call__(self, prompt: str, max_tokens: int, t0: Optional[float] = None) -> RequestResult:
        res = self.send(
            self.base_url, self.model, prompt, max_tokens, timeout=self.timeout, ignore_eos=self.ignore_eos, t0=t0
        )
        if not res.ok and self.ignore_eos and res.error.startswith(("HTTP 400", "HTTP 422")):
            with self._lock:
                self.ignore_eos = False
            res = self.send(
                self.base_url, self.model, prompt, max_tokens, timeout=self.timeout, ignore_eos=False, t0=t0
            )
        if res.ok:
            self.count(res)
        return res

    def count(self, res: RequestResult) -> None:
        with self._lock:
            self.n_ok += 1
            self.prompt_tokens += res.prompt_tokens
            self.output_tokens += res.output_tokens


def _pool_main(base_url: str, model: str, send: Sender, timeout: float, jobs, out) -> None:
    """A request process: one thread per request, results back to the parent."""
    client = _Client(base_url, model, send, timeout)

    def run(tag: int, i: int, prompt: str, max_tokens: int, t_sched: float) -> None:
        out.put((tag, i, client(prompt, max_tokens, t0=t_sched)))

    while True:
        item = jobs.get()
        if item is None:
            return
        threading.Thread(target=run, args=item, daemon=True).start()


class RequestPool:
    """Sends open-loop requests from several processes.

    One Python process streams at most a few tens of thousands of tokens per second: every
    SSE chunk is parsed under the GIL. Against a fast server (a small model, several vLLM
    API processes) the client then falls behind its arrival schedule and the measured
    capacity is the client's. Arrivals are dealt round-robin to `procs` processes; times
    are taken from time.perf_counter, which is system-wide on Linux and macOS, so a request
    is still timed from its scheduled arrival.
    """

    def __init__(self, base_url: str, model: str, send: Sender, timeout: float, procs: int):
        ctx = multiprocessing.get_context("spawn")  # the parent has threads: do not fork it
        self._out = ctx.Queue()
        self._jobs = [ctx.Queue() for _ in range(procs)]
        self._procs = [
            ctx.Process(target=_pool_main, args=(base_url, model, send, timeout, q, self._out), daemon=True)
            for q in self._jobs
        ]
        for pr in self._procs:
            pr.start()
        self._k = 0
        self._tag = 0
        self._sink: Optional[Callable[[int, RequestResult], None]] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self.procs = procs

    def _read(self) -> None:
        while not self._stop.is_set():
            try:
                tag, i, res = self._out.get(timeout=0.2)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                return
            with self._lock:
                sink = self._sink if tag == self._tag else None
            if sink is not None:
                sink(i, res)

    def begin(self, sink: Callable[[int, RequestResult], None]) -> None:
        """Start a level: results of earlier levels that arrive late are discarded."""
        with self._lock:
            self._tag += 1
            self._sink = sink

    def submit(self, i: int, prompt: str, max_tokens: int, t_sched: float) -> None:
        self._jobs[self._k].put((self._tag, i, prompt, max_tokens, t_sched))
        self._k = (self._k + 1) % len(self._jobs)

    def close(self) -> None:
        for q in self._jobs:
            q.put(None)
        for pr in self._procs:
            pr.join(timeout=5)
            if pr.is_alive():
                pr.terminate()
        self._stop.set()


def default_client_procs() -> int:
    return max(1, min(8, (os.cpu_count() or 2) // 2))


# ----------------------------------------------------------------------------- server metrics


@dataclass
class SchedSummary:
    """Scheduler state over a window, from /metrics samples."""

    samples: int = 0
    mean_running: float = 0.0
    max_running: int = 0
    mean_waiting: float = 0.0
    max_waiting: int = 0
    frac_waiting: float = 0.0  # share of samples with a non-empty queue
    mean_kv: float = 0.0
    max_kv: float = 0.0
    preemptions: float = 0.0
    queue_growth: float = 0.0  # least-squares trend of the queue across the window, in requests

    def to_dict(self) -> Dict[str, object]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


class MetricsTimeline:
    """Samples /metrics in the background: (t, running, waiting, kv_usage, preemptions_total)."""

    def __init__(self, scraper: Optional[MetricsScraper], interval: float = 0.25):
        self.scraper = scraper
        self.interval = interval
        self.samples: List[Tuple[float, int, int, float, float]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _sample(self) -> None:
        if self.scraper is None:
            return
        try:
            snap = self.scraper.scrape()
        except ConnectionError:
            return
        if len(self.scraper.history) > 4:
            del self.scraper.history[:-4]
        if snap.engine == "unknown":
            return
        self.samples.append(
            (
                time.perf_counter(),
                snap.requests_running,
                snap.requests_waiting,
                snap.kv_cache_usage,
                snap.preemptions_total,
            )
        )

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self) -> "MetricsTimeline":
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()

    def summary(self, t_start: float = -math.inf, t_end: float = math.inf) -> SchedSummary:
        window = [s for s in self.samples if t_start <= s[0] <= t_end]
        if not window:
            return SchedSummary()
        n = len(window)
        # preemptions: counter delta across the window, using the last sample before it as base
        before = [s for s in self.samples if s[0] < t_start]
        base = before[-1][4] if before else window[0][4]
        return SchedSummary(
            samples=n,
            mean_running=sum(s[1] for s in window) / n,
            max_running=max(s[1] for s in window),
            mean_waiting=sum(s[2] for s in window) / n,
            max_waiting=max(s[2] for s in window),
            frac_waiting=sum(1 for s in window if s[2] > 0) / n,
            mean_kv=sum(s[3] for s in window) / n,
            max_kv=max(s[3] for s in window),
            preemptions=max(0.0, window[-1][4] - base),
            queue_growth=_trend([s[0] for s in window], [float(s[2]) for s in window]),
        )


def _trend(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares slope of ys over xs, times the span of xs: how much ys grew across the window."""
    n = len(xs)
    if n < 4:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var <= 0:
        return 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    return slope * (max(xs) - min(xs))


# ----------------------------------------------------------------------------- statistics


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in [0, 1])."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return ordered[idx]


def bootstrap_ci(flags: Sequence[bool], iters: int = 1000, seed: int = 0) -> Tuple[float, float]:
    """95% percentile-bootstrap interval for the mean of a 0/1 sample."""
    n = len(flags)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals = [1.0 if f else 0.0 for f in flags]
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return (means[int(0.025 * iters)], means[min(iters - 1, int(0.975 * iters))])


# ----------------------------------------------------------------------------- phase 1: probe


@dataclass
class ProbeLevel:
    concurrency: int
    requests: int
    errors: int
    req_per_s: float
    output_tok_per_s: float
    ttft_p50: float
    tpot_p50: float
    sched: SchedSummary = field(default_factory=SchedSummary)
    first_error: str = ""

    def to_dict(self) -> Dict[str, object]:
        d = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items() if k != "sched"}
        d["sched"] = self.sched.to_dict()
        return d


_DRAWS = itertools.count()


def _fresh_rng(*key: object) -> random.Random:
    """An rng for one measurement's prompts. The process-wide counter makes every call draw
    different prompts: re-measuring a rate (a confirmation run, autotune's repeats) with the
    same prompts would hit the server's prefix cache and look much faster than it is."""
    return random.Random(":".join(map(str, key + (next(_DRAWS),))))


def closed_loop_level(
    client: _Client,
    workload: Workload,
    concurrency: int,
    num_requests: int,
    timeline: MetricsTimeline,
    seed: int = 0,
) -> ProbeLevel:
    rng = _fresh_rng("probe", seed, concurrency)
    jobs = [workload.sample(rng) for _ in range(num_requests)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda job: client(job[0], job[1]), jobs))
    end = time.perf_counter()
    duration = max(1e-6, end - start)
    good = [r for r in results if r.ok]
    bad = [r for r in results if not r.ok]
    return ProbeLevel(
        concurrency=concurrency,
        requests=len(results),
        errors=len(bad),
        req_per_s=len(good) / duration,
        output_tok_per_s=sum(r.output_tokens for r in good) / duration,
        ttft_p50=percentile([r.ttft for r in good], 0.5),
        tpot_p50=percentile([r.tpot for r in good if r.output_tokens > 1], 0.5),
        sched=timeline.summary(start, end),
        first_error=bad[0].error if bad else "",
    )


# ----------------------------------------------------------------------------- phase 2: sweep


@dataclass
class RateLevel:
    rate: float  # offered load, requests/s
    duration_s: float  # measured window (after warm-up)
    arrivals: int  # requests that arrived in the measured window
    completed: int
    errors: int
    dropped: int  # not sent because the client hit its in-flight cap
    attainment: float  # share of arrivals that met both SLOs (errors count as misses)
    attainment_ci: Tuple[float, float]
    goodput: float  # SLO-meeting requests per second
    output_tok_per_s: float
    ttft_p50: float
    ttft_p90: float
    ttft_p99: float
    tpot_p50: float
    tpot_p90: float
    tpot_p99: float
    e2e_p50: float
    e2e_p99: float
    ttft_ok: float  # share of completed requests meeting the TTFT SLO
    tpot_ok: float  # share of completed requests meeting the TPOT SLO
    client_inflight: float  # Little's law: lambda * mean latency
    ttft_trend: float = 1.0  # median TTFT of the last third of arrivals / first third
    stable: bool = True  # False when the queue keeps growing: the rate is above capacity
    sched: SchedSummary = field(default_factory=SchedSummary)
    first_error: str = ""
    warmup_s: float = 0.0  # unmeasured seconds at the start of this rate
    decided: str = "fixed"  # fixed | pass | fail (adaptive, decided early) | limit (hit max window)
    confirmation: bool = False  # a long re-run of the rate that would have been reported
    client_late: float = 0.0  # share of requests the client sent >100 ms after their scheduled time
    gpu_watts: Optional[float] = None  # mean GPU power over the measured window (--gpu-power)
    output_tok_per_joule: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        d: Dict[str, object] = {}
        for k, v in asdict(self).items():
            if k == "sched":
                continue
            if isinstance(v, float):
                v = round(v, 4)
            elif isinstance(v, (tuple, list)):
                v = [round(x, 4) for x in v]
            d[k] = v
        d["sched"] = self.sched.to_dict()
        return d


# Two-sided Student-t quantiles by degrees of freedom, for 95% and 99% intervals.
_T95 = {
    1: 12.71,
    2: 4.30,
    3: 3.18,
    4: 2.78,
    5: 2.57,
    6: 2.45,
    7: 2.36,
    8: 2.31,
    9: 2.26,
    10: 2.23,
    15: 2.13,
    20: 2.09,
    30: 2.04,
}
_T99 = {
    1: 63.66,
    2: 9.92,
    3: 5.84,
    4: 4.60,
    5: 4.03,
    6: 3.71,
    7: 3.50,
    8: 3.36,
    9: 3.25,
    10: 3.17,
    15: 2.95,
    20: 2.85,
    30: 2.75,
}


def t_quantile(df: int, level: float = 0.95) -> float:
    """Two-sided Student-t critical value (conservative: rounds df down to the table)."""
    table = _T99 if level >= 0.99 else _T95
    if df < 1:
        return math.inf
    if df > 30:
        return 2.576 if level >= 0.99 else 1.960
    return table[max(k for k in table if k <= df)]


def batch_means_ci(times: Sequence[float], flags: Sequence[bool], block: float, level: float = 0.95):
    """Attainment and its interval from batch means: (mean, lo, hi, blocks).

    Requests that overlap in time share a batch, so their outcomes are correlated and an
    i.i.d. interval (or bootstrap) is too narrow. Grouping arrivals into blocks at least one
    request lifetime long and treating each block as one observation is the standard
    batch-means fix from simulation output analysis. The estimate is the pooled ratio; its
    standard error is the ratio estimator's, from the spread of the block means.
    """
    if not times:
        return 0.0, 0.0, 0.0, 0
    t0 = min(times)
    hits: Dict[int, List[int]] = {}
    for t, f in zip(times, flags):
        b = hits.setdefault(int((t - t0) // block), [0, 0])
        b[0] += 1 if f else 0
        b[1] += 1
    blocks = list(hits.values())
    n = sum(b[1] for b in blocks)
    mean = sum(b[0] for b in blocks) / n
    k = len(blocks)
    if k < 2:
        return mean, 0.0, 1.0, k
    nbar = n / k
    var = sum((b[0] - mean * b[1]) ** 2 for b in blocks) / (k * (k - 1) * nbar * nbar)
    half = t_quantile(k - 1, level) * math.sqrt(var)
    return mean, max(0.0, mean - half), min(1.0, mean + half), k


@dataclass
class Adaptive:
    """Sequential stopping rule for one open-loop rate.

    Measure for at least `min_duration` seconds and `min_blocks` blocks, then stop as soon as
    the 99% batch-means interval for attainment lies entirely above or below the target (the
    stricter level pays for looking repeatedly). Stop at `max_duration` regardless; such a
    rate is reported as undecided and judged by its point estimate.
    """

    min_duration: float = 10.0
    max_duration: float = 90.0
    min_blocks: int = 3
    check_every: float = 1.0
    level: float = 0.99
    min_block: float = 2.0  # seconds; a block is at least one median request lifetime


def _settled_bound(max_tokens: int, slo_ttft: float, slo_tpot: float) -> float:
    """A request still running after this long cannot meet both SLOs (latency <= TTFT + TPOT x (n-1))."""
    return slo_ttft + slo_tpot * max(0, max_tokens - 1) + 0.5


def open_loop_level(
    client: _Client,
    workload: Workload,
    rate: float,
    duration: float,
    warmup: float,
    slo_ttft: float,
    slo_tpot: float,
    timeline: MetricsTimeline,
    seed: int = 0,
    max_inflight: int = 2048,
    adaptive: Optional[Adaptive] = None,
    target: float = 0.9,
    pool: Optional[RequestPool] = None,
) -> RateLevel:
    """Poisson arrivals at `rate` req/s; stats over arrivals after the warm-up.

    Fixed mode (adaptive=None): warmup + duration seconds. Adaptive mode: the warm-up grows to
    two median request lifetimes (open-loop concurrency needs about one lifetime to reach its
    steady state, and a window that starts under-loaded is biased toward passing), and the
    window ends when `Adaptive`'s rule decides.
    """
    rng = _fresh_rng("rate", seed, rate)
    arrivals: List[float] = []
    jobs: List[Tuple[str, int]] = []
    results: List[Optional[RequestResult]] = []
    dropped: set = set()
    inflight = [0]
    lock = threading.Lock()
    threads: List[threading.Thread] = []
    stop_at = warmup + (duration if adaptive is None else adaptive.max_duration)
    warm = warmup
    block = 0.0
    decided = "fixed" if adaptive is None else "limit"
    last_check = 0.0
    next_at = workload.gap(rng, rate)
    # Incremental state for check(): it runs every second, so it must not rescan the level.
    # Outcomes in the settled prefix are final (a request past its bound can no longer meet
    # both SLOs), so the prefix only grows.
    lat: List[float] = []  # sorted latencies of completed requests
    flags_pre: List[bool] = []  # SLO outcome of arrivals[0:len(flags_pre)]
    bound_med = [0.0, 0]  # median settled bound, and the job count it was computed from
    n_late = [0]

    def record(i: int, res: RequestResult) -> None:
        with lock:
            results[i] = res
            if res.ok:
                bisect.insort(lat, res.latency)
            inflight[0] -= 1
        if pool is not None and res.ok:  # in-process requests are counted by the client itself
            client.count(res)

    def worker(i: int, t_sched: float) -> None:
        try:
            res = client(jobs[i][0], jobs[i][1], t0=t_sched)
        except Exception as exc:  # never leave inflight counted
            res = RequestResult(ok=False, error=repr(exc))
        record(i, res)

    if pool is not None:
        pool.begin(record)

    def meets(r: Optional[RequestResult]) -> bool:
        return r is not None and r.ok and r.ttft <= slo_ttft and r.tpot <= slo_tpot

    def check(now_rel: float) -> Optional[str]:
        """Adaptive decision from the settled prefix of arrivals: 'pass', 'fail' or None."""
        nonlocal warm, block, stop_at
        assert adaptive is not None
        with lock:
            if len(lat) < 5:
                return None
            med = lat[len(lat) // 2]
            n_arr = len(arrivals)
            k = len(flags_pre)
            while k < n_arr:  # extend the settled prefix
                r = results[k]
                if r is not None:
                    flags_pre.append(meets(r))
                elif k in dropped or now_rel - arrivals[k] > _settled_bound(jobs[k][1], slo_ttft, slo_tpot):
                    flags_pre.append(False)
                else:
                    break  # settled prefix ends at the first request whose outcome is unknown
                k += 1
        # Past capacity latency grows without bound, so the warm-up is capped at two lifetimes
        # of a request that meets both SLOs: a ramp longer than that is itself a failure.
        if bound_med[1] < min(len(jobs), 4096) and len(jobs) >= 2 * bound_med[1]:
            sample = sorted(_settled_bound(n, slo_ttft, slo_tpot) for _p, n in jobs[:4096])
            bound_med[:] = [sample[len(sample) // 2], len(jobs)]
        warm = max(warm, min(2 * med, 2 * bound_med[0]))
        stop_at = max(stop_at, warm + adaptive.max_duration)
        if now_rel < warm + adaptive.min_duration:
            return None
        block = block or max(adaptive.min_block, med)  # fixed once chosen, so blocks stay comparable
        n_set = len(flags_pre)
        j0 = bisect.bisect_left(arrivals, warm, 0, n_set)
        times = arrivals[j0:n_set]
        flags = flags_pre[j0:n_set]
        if not times or times[-1] - warm < adaptive.min_duration:
            return None
        att, lo, hi, k = batch_means_ci(times, flags, block, adaptive.level)
        if k < adaptive.min_blocks:
            return None
        q = timeline.summary(start + warm, start + now_rel)
        growing = q.samples >= 4 and q.queue_growth >= max(4.0, q.mean_running)
        if lo >= target:
            return None if growing else "pass"  # passing so far but the queue still grows: keep watching
        if hi < target or (growing and att < target):
            return "fail"
        return None

    start = time.perf_counter()
    i = 0
    while next_at < stop_at:
        # Arrival times are in schedule time. If the client cannot keep up (CPU-bound), real
        # time runs ahead of them and the level would never end; cap it on the wall clock.
        if time.perf_counter() - start > stop_at + max(10.0, 0.25 * stop_at):
            break
        at = next_at
        next_at += workload.gap(rng, rate)
        arrivals.append(at)
        jobs.append(workload.sample(rng))
        results.append(None)
        t_sched = start + at
        while True:
            now_rel = time.perf_counter() - start
            if adaptive is not None and now_rel - last_check >= adaptive.check_every:
                last_check = now_rel
                verdict = check(now_rel)
                if verdict is not None:
                    decided = verdict
                    # Schedule time: if the client is behind, `at` < now_rel, and ending at
                    # now_rel would keep the loop sending.
                    stop_at = min(now_rel, at)
                    break
            delay = t_sched - time.perf_counter()
            if delay <= 0:
                if delay < -0.1:
                    n_late[0] += 1
                break
            time.sleep(min(delay, adaptive.check_every if adaptive else delay))
        if at >= stop_at or decided in ("pass", "fail"):
            arrivals.pop(), jobs.pop(), results.pop()
            break
        with lock:
            if inflight[0] >= max_inflight:
                dropped.add(i)
                i += 1
                continue
            inflight[0] += 1
        if pool is not None:
            pool.submit(i, jobs[i][0], jobs[i][1], t_sched)
        else:
            th = threading.Thread(target=worker, args=(i, t_sched), daemon=True)
            th.start()
            threads.append(th)
        i += 1
    for th in threads:
        th.join()
    while True:  # requests in other processes: wait for every result
        with lock:
            if inflight[0] <= 0:
                break
        time.sleep(0.05)

    total = stop_at
    if adaptive is None:
        warm = warmup
    duration = max(1e-6, total - warm)
    idx = [j for j, at in enumerate(arrivals) if at >= warm]
    measured = [results[j] for j in idx]
    times = [arrivals[j] for j in idx]
    dropped_measured = sum(1 for j in idx if j in dropped)
    sent = [r for r in measured if r is not None]
    good = [r for r in sent if r.ok]
    bad = [r for r in sent if not r.ok]

    flags = [meets(r) for r in measured]
    n_arr = len(measured)
    ttfts = [r.ttft for r in good]
    tpots = [r.tpot for r in good if r.output_tokens > 1]
    e2es = [r.latency for r in good]
    attain = sum(flags) / n_arr if n_arr else 0.0
    if adaptive is not None and block:
        _m, lo, hi, _k = batch_means_ci(times, flags, block, 0.95)
        ci = (lo, hi)
    else:
        ci = bootstrap_ci(flags, seed=seed)
    win_start, win_end = start + warm, start + total
    sched = timeline.summary(win_start, win_end)
    # Steady-state check: an over-capacity open-loop rate shows a queue that keeps growing
    # and TTFT that rises from the start of the window to the end.
    third = max(1, len(measured) // 3)
    early = [r.ttft for r in measured[:third] if r is not None and r.ok]
    late = [r.ttft for r in measured[-third:] if r is not None and r.ok]
    trend = percentile(late, 0.5) / max(1e-6, percentile(early, 0.5)) if early and late else 1.0
    if sched.samples >= 4:
        stable = not (sched.queue_growth >= max(4.0, sched.mean_running) and trend > 1.5)
    else:
        stable = not (trend > 2.5 and percentile(late, 0.5) > 0.2 * slo_ttft)
    # The early decision used only the settled prefix. Requests still running at that moment
    # are drained and counted now; if the server collapsed right at the end, the full window
    # overrules the early pass.
    if decided == "pass" and attain < target:
        decided = "fail"
    return RateLevel(
        rate=rate,
        duration_s=duration,
        arrivals=n_arr,
        completed=len(good),
        errors=len(bad),
        dropped=dropped_measured,
        attainment=attain,
        attainment_ci=ci,
        goodput=rate * attain,
        output_tok_per_s=sum(r.output_tokens for r in good) / duration,
        ttft_p50=percentile(ttfts, 0.5),
        ttft_p90=percentile(ttfts, 0.9),
        ttft_p99=percentile(ttfts, 0.99),
        tpot_p50=percentile(tpots, 0.5),
        tpot_p90=percentile(tpots, 0.9),
        tpot_p99=percentile(tpots, 0.99),
        e2e_p50=percentile(e2es, 0.5),
        e2e_p99=percentile(e2es, 0.99),
        ttft_ok=(sum(1 for r in good if r.ttft <= slo_ttft) / len(good)) if good else 0.0,
        tpot_ok=(sum(1 for r in good if r.tpot <= slo_tpot) / len(good)) if good else 0.0,
        client_inflight=(n_arr / duration) * (sum(e2es) / len(e2es)) if e2es else 0.0,
        ttft_trend=trend,
        stable=stable,
        sched=sched,
        first_error=bad[0].error if bad else "",
        warmup_s=warm,
        decided=decided,
        client_late=n_late[0] / max(1, len(arrivals)),
    )


# ----------------------------------------------------------------------------- report


@dataclass
class TuneConfig:
    slo_ttft: float = 2.0
    slo_tpot: float = 0.1
    attainment_target: float = 0.9
    duration: float = 30.0  # fixed window per rate, used when adaptive is False
    warmup: float = 5.0  # minimum warm-up; adaptive mode extends it to two request lifetimes
    adaptive: bool = True
    min_duration: float = 10.0
    max_duration: float = 90.0
    confirm: int = 2  # adaptive: long re-runs of the answer before reporting it (0 = off)
    confirm_requests: int = 150  # adaptive: a confirmation window holds at least this many arrivals (0 = off)
    max_concurrency: int = 256
    probe_requests: int = 0  # per concurrency level; 0 = max(8, 3 * concurrency)
    rate_fractions: Tuple[float, ...] = (0.3, 0.5, 0.7, 0.85, 1.0, 1.15)
    bisect_steps: int = 2
    max_extensions: int = 4  # extra rates (x1.3 each) when every tested rate passes
    seed: int = 0
    timeout: float = 300.0
    client_procs: int = 1  # processes sending open-loop requests (see RequestPool)
    power_gpus: Optional[List[int]] = None  # sample GPU power with nvidia-smi ([] = every GPU)


def confirm_window(rate: float, e2e_p50: float, cfg: TuneConfig) -> float:
    """Minimum window for a confirmation re-run: three minimum windows, six request lifetimes,
    and, with `confirm_requests`, that many arrivals; never past `max_duration`.

    Near a KV-memory limit with heavy-tailed outputs, whether a window meets the SLO depends on
    a few long requests, so a window of a few dozen arrivals passes rates that do not hold."""
    w = max(3 * cfg.min_duration, 6 * e2e_p50)
    if cfg.confirm_requests and rate > 0:
        w = max(w, cfg.confirm_requests / rate)
    return min(cfg.max_duration, w)


@dataclass
class TuneReport:
    target: str
    model: str
    engine: str
    server_version: str
    workload: str
    config: TuneConfig
    probe: List[ProbeLevel] = field(default_factory=list)
    sweep: List[RateLevel] = field(default_factory=list)
    peak_req_per_s: float = 0.0
    max_sustainable_rate: Optional[float] = None
    best_concurrency: Optional[int] = None
    bottleneck: str = "unknown"
    findings: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    checks: List[str] = field(default_factory=list)
    mean_prompt_tokens: float = 0.0  # measured by the server, across all requests
    knee_sched: Optional[SchedSummary] = None  # scheduler state at the first failing rate
    observed_batch_cap: int = 0  # most requests ever seen running at once
    mean_output_tokens: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        cfg = asdict(self.config)
        cfg["rate_fractions"] = list(self.config.rate_fractions)
        return {
            "kvscope_version": __version__,
            "target": self.target,
            "model": self.model,
            "engine": self.engine,
            "server_version": self.server_version,
            "workload": self.workload,
            "mean_prompt_tokens": round(self.mean_prompt_tokens, 1),
            "mean_output_tokens": round(self.mean_output_tokens, 1),
            "config": cfg,
            "probe": [p.to_dict() for p in self.probe],
            "sweep": [r.to_dict() for r in sorted(self.sweep, key=lambda r: r.rate)],
            "peak_req_per_s": round(self.peak_req_per_s, 4),
            "max_sustainable_rate": None if self.max_sustainable_rate is None else round(self.max_sustainable_rate, 4),
            "best_concurrency": self.best_concurrency,
            "bottleneck": self.bottleneck,
            "findings": self.findings,
            "actions": self.actions,
            "checks": self.checks,
            "knee_sched": self.knee_sched.to_dict() if self.knee_sched else None,
            "observed_batch_cap": self.observed_batch_cap,
        }


def _passes(lv: RateLevel, cfg: TuneConfig) -> bool:
    if lv.decided in ("pass", "fail"):  # adaptive: decided by the interval, not the point estimate
        return lv.decided == "pass" and lv.arrivals > 0 and lv.stable
    return lv.arrivals > 0 and lv.attainment >= cfg.attainment_target and lv.stable


def split_sweep(sweep: Sequence[RateLevel], cfg: TuneConfig) -> Tuple[List[RateLevel], List[RateLevel]]:
    """(sustainable, rest): sustainable is the longest run of passing rates from the lowest up.

    A rate only counts if every lower rate passed too. A pass above a failure is noise (or a
    bimodal server) and must not be reported as capacity.
    """
    ordered = sorted(sweep, key=lambda r: r.rate)
    ok: List[RateLevel] = []
    for lv in ordered:
        if not _passes(lv, cfg):
            break
        ok.append(lv)
    return ok, ordered[len(ok) :]


def _pct(x: float) -> str:
    return f"{x:.1%}" if 0 < x < 0.1 else f"{x:.0%}"


def analyze(report: TuneReport) -> None:
    """Fill max_sustainable_rate, best_concurrency, bottleneck, findings, actions and checks."""
    cfg = report.config
    mem_flag, batch_flag, chunk_flag = TUNE_FLAGS.get(report.engine, TUNE_FLAGS["vllm"])
    sweep = sorted(report.sweep, key=lambda r: r.rate)
    passing, failing = split_sweep(sweep, cfg)
    target_pct = f"{cfg.attainment_target:.0%}"
    slo_txt = f"TTFT <= {cfg.slo_ttft:g}s and TPOT <= {cfg.slo_tpot * 1000:g}ms"

    if report.probe:
        ok_probe = [
            p for p in report.probe if p.errors == 0 and p.ttft_p50 <= cfg.slo_ttft and p.tpot_p50 <= cfg.slo_tpot
        ]
        if ok_probe:
            report.best_concurrency = max(ok_probe, key=lambda p: p.req_per_s).concurrency

    if passing:
        best = passing[-1]
        report.max_sustainable_rate = best.rate
        lo, hi = best.attainment_ci
        report.findings.append(
            f"Sustains {best.rate:.2f} req/s with {best.attainment:.0%} of requests meeting {slo_txt} "
            f"(95% CI {lo:.0%}-{hi:.0%}); goodput {best.goodput:.2f} req/s, "
            f"{best.output_tok_per_s:,.0f} output tok/s."
        )
        if best.gpu_watts:
            report.findings.append(
                f"Energy at that rate: {best.gpu_watts:,.0f} W, {best.output_tok_per_joule:.2f} output tokens per "
                f"joule ({best.gpu_watts / max(best.goodput, 1e-9):,.0f} J per SLO-meeting request)."
            )
        if 0 < report.peak_req_per_s and best.rate < 0.98 * report.peak_req_per_s:
            report.findings.append(
                f"That is {best.rate / report.peak_req_per_s:.0%} of the raw peak "
                f"({report.peak_req_per_s:.2f} req/s, closed loop): the rest is lost to latency, not to throughput."
            )
    elif sweep:
        report.findings.append(
            f"No tested rate reached {target_pct} SLO attainment ({slo_txt}); "
            f"even {sweep[0].rate:.2f} req/s got {sweep[0].attainment:.0%}."
        )

    if report.best_concurrency is not None:
        report.findings.append(
            f"Closed-loop clients (agents, batch jobs) should keep at most {report.best_concurrency} requests in flight."
        )

    # ---- attribution: look at the first failing rate (where the knee is)
    knee = failing[0] if failing else None
    if knee is None and sweep:
        report.bottleneck = "none"
        report.findings.append("Every tested rate met the target; rerun with higher --rates to find the limit.")
    elif knee is not None:
        s = knee.sched
        cap = max([p.sched.max_running for p in report.probe] + [lv.sched.max_running for lv in sweep] + [0])
        report.knee_sched, report.observed_batch_cap = s, cap
        ttft_fail = knee.ttft_ok < cfg.attainment_target
        prompt_heavy = report.mean_output_tokens > 0 and report.mean_prompt_tokens >= 8 * report.mean_output_tokens
        tpot_fail = knee.tpot_ok < cfg.attainment_target
        which = " and ".join(x for x, f in (("TTFT", ttft_fail), ("TPOT", tpot_fail)) if f) or "errors"
        if knee.attainment >= cfg.attainment_target and not knee.stable:
            head = (
                f"At {knee.rate:.2f} req/s the queue grows by {s.queue_growth:.0f} requests over the window "
                f"and TTFT rises {knee.ttft_trend:.1f}x from start to end (above capacity, not steady state)"
            )
        else:
            head = f"At {knee.rate:.2f} req/s attainment drops to {knee.attainment:.0%} ({which} misses)"
        if s.samples == 0:
            report.bottleneck = "unknown"
            report.findings.append(head + "; /metrics was unavailable, so the cause is unknown.")
        elif s.preemptions > 0:
            report.bottleneck = "kv_memory"
            report.findings.append(
                head + f": the scheduler preempted {s.preemptions:.0f} requests with KV at {_pct(s.max_kv)}. "
                "KV memory is the limit and preempted work is recomputed."
            )
            report.actions += [
                f"Give the KV cache more memory: raise {mem_flag}, lower --max-model-len, or use an fp8 KV cache.",
                f"Or cap the batch near {max(1, int(s.mean_running))} with {batch_flag} so requests queue instead of thrash.",
            ]
        elif s.frac_waiting >= 0.2 and s.mean_kv >= 0.8:
            report.bottleneck = "kv_memory"
            report.findings.append(
                head + f": requests waited {s.frac_waiting:.0%} of the time while KV was {_pct(s.mean_kv)} full. "
                "Admission is blocked by KV memory."
            )
            report.actions.append(
                f"Give the KV cache more memory: raise {mem_flag}, lower --max-model-len, or use fp8 KV."
            )
        elif s.frac_waiting >= 0.2 and prompt_heavy:
            # Long prompts, short outputs: running stays low because each new request needs many
            # prefill steps under the per-step token budget, not because of the sequence cap.
            report.bottleneck = "prefill_compute"
            report.findings.append(
                head + f": requests waited {s.frac_waiting:.0%} of the time with KV only {_pct(s.mean_kv)} full, "
                f"and each needs ~{report.mean_prompt_tokens:.0f} prompt tokens for "
                f"~{report.mean_output_tokens:.0f} output tokens. Prefill admission is the limit, not the batch cap."
            )
            report.actions.append(
                f"Raise {chunk_flag} so each step prefills more of the queue (TTFT improves, running requests' "
                "TPOT rises); enable prefix caching if prompts share a prefix."
            )
        elif s.frac_waiting >= 0.2 and cap and s.max_running >= cap:
            report.bottleneck = "batch_limit"
            report.findings.append(
                head + f": at most {s.max_running} requests ran while others waited "
                f"{s.frac_waiting:.0%} of the time and KV was only {_pct(s.mean_kv)} full. The batch cap is the limit."
            )
            if tpot_fail:
                report.actions.append(
                    f"Raising {batch_flag} admits more requests but TPOT already misses; expect a small gain at best."
                )
            else:
                report.actions.append(f"Raise {batch_flag} above {s.max_running}: KV has room and TPOT has headroom.")
        elif tpot_fail and not ttft_fail:
            report.bottleneck = "decode_compute"
            report.findings.append(
                head + f": no queueing, but {s.mean_running:.0f} concurrent sequences make each decode step too slow."
            )
            report.actions.append(
                "TPOT is set by how many sequences decode together. Capping "
                f"{batch_flag} lowers it only by making requests queue, which costs capacity. "
                "To serve more at this TPOT target, add GPUs (tensor / data parallel) or use a smaller or "
                f"quantized model; a smaller {chunk_flag} can help a little."
            )
        else:
            report.bottleneck = "prefill_compute"
            report.findings.append(
                head + ": requests are admitted without queueing, but prefill of new requests is too slow for TTFT."
            )
            report.actions.append(
                f"Tune {chunk_flag} (larger favours TTFT, smaller favours TPOT), enable prefix caching for shared "
                "prefixes, or add GPUs."
            )
        if knee.errors:
            report.findings.append(f"{knee.errors} request(s) failed at {knee.rate:.2f} req/s: {knee.first_error}")

    # ---- self-checks
    flukes = [lv for lv in failing[1:] if _passes(lv, cfg)]
    if flukes:
        report.checks.append(
            f"Non-monotonic: {failing[0].rate:.2f} req/s failed but "
            + ", ".join(f"{lv.rate:.2f}" for lv in flukes)
            + " passed. The server's latency is noisy or bimodal here; the max sustainable rate uses only "
            "rates below the first failure. Rerun with a longer --duration to firm it up."
        )
    for lv in sweep:
        if lv.dropped:
            report.checks.append(
                f"Client hit its in-flight cap at {lv.rate:.2f} req/s ({lv.dropped} dropped): results there are a lower bound."
            )
    for lv in passing[-1:] if passing else sweep[:1]:
        server_l = lv.sched.mean_running + lv.sched.mean_waiting
        if lv.sched.samples and lv.client_inflight > 0.5:
            ratio = server_l / lv.client_inflight
            verdict = (
                "consistent"
                if 0.67 <= ratio <= 1.5 or abs(server_l - lv.client_inflight) <= 1.5
                else "MISMATCH: requests held outside the scheduler (HTTP / tokenizer), other traffic, or metrics lag"
            )
            report.checks.append(
                f"Little's law at {lv.rate:.2f} req/s: client sees {lv.client_inflight:.1f} in flight, "
                f"server reports {server_l:.1f} running+waiting ({verdict})."
            )


# ----------------------------------------------------------------------------- driver


def _wait_idle(timeline: MetricsTimeline, timeout: float = 30.0) -> None:
    """Wait until the server reports nothing running or queued, so warm-up does not leak into level 1."""
    if timeline.scraper is None:
        return
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        last = timeline.samples[-1] if timeline.samples else None
        if last is not None and last[1] == 0 and last[2] == 0 and last[0] > time.perf_counter() - 1.0:
            return
        time.sleep(0.25)


def _raise_fd_limit(want: int = 65536) -> None:
    """Each in-flight request holds a socket; the common soft limit of 1024 caps the client."""
    try:
        import resource
    except ImportError:  # Windows
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ValueError, OSError):
        pass


def run_tune(
    url: str,
    workload: Workload,
    config: Optional[TuneConfig] = None,
    model: Optional[str] = None,
    rates: Optional[Sequence[float]] = None,
    progress: Optional[Callable[[str], None]] = None,
    send: Sender = stream_completion,
) -> TuneReport:
    cfg = config or TuneConfig()
    base = _base_url(url)
    _raise_fd_limit()
    model = model or fetch_model(base)
    say = progress or (lambda _msg: None)

    scraper: Optional[MetricsScraper]
    try:
        scraper = MetricsScraper(base)
        engine = scraper.scrape().engine
        if engine == "unknown":
            scraper = None
    except (ValueError, ConnectionError):
        scraper, engine = None, "unknown"
    report = TuneReport(
        target=base,
        model=model,
        engine=engine,
        server_version=fetch_server_version(base),
        workload=workload.describe(),
        config=cfg,
    )
    client = _Client(base, model, send, cfg.timeout)
    pool = RequestPool(base, model, send, cfg.timeout, cfg.client_procs) if cfg.client_procs > 1 else None
    try:
        _sweep(cfg, report, workload, client, pool, rates, say, scraper)
    finally:
        if pool is not None:
            pool.close()
    if client.n_ok:
        report.mean_prompt_tokens = client.prompt_tokens / client.n_ok
        report.mean_output_tokens = client.output_tokens / client.n_ok
    analyze(report)
    return report


def _sweep(cfg, report, workload, client, pool, rates, say, scraper) -> None:
    power = None
    if cfg.power_gpus is not None:
        from kvscope.power import PowerSampler

        power = PowerSampler(cfg.power_gpus or None)
        if power.available():
            power.start()
        else:
            say("--gpu-power: nvidia-smi is not available here; measuring without power")
            power = None
    try:
        _sweep_inner(cfg, report, workload, client, pool, rates, say, scraper, power)
    finally:
        if power is not None:
            power.stop()


def _sweep_inner(cfg, report, workload, client, pool, rates, say, scraper, power) -> None:
    with MetricsTimeline(scraper) as timeline:
        # warm-up so compilation / CUDA graph capture does not land in the first level
        # Warm-up: sequential requests, then a concurrent burst, so compilation and CUDA graph
        # capture for small and medium batch sizes do not land in the first measured levels.
        warm_rng = _fresh_rng("warmup", cfg.seed)
        for _ in range(2):
            client(*workload.sample(warm_rng))
        burst = [workload.sample(warm_rng) for _ in range(16)]
        with ThreadPoolExecutor(max_workers=16) as tp:
            list(tp.map(lambda job: client(job[0], job[1]), burst))
        _wait_idle(timeline)

        if rates is None:
            say("phase 1/2: capacity probe (closed loop)")
            best = 0.0
            flat = 0
            c = 1
            while c <= cfg.max_concurrency:
                n = cfg.probe_requests or max(8, 3 * c)
                lv = closed_loop_level(client, workload, c, n, timeline, cfg.seed)
                report.probe.append(lv)
                say(f"  concurrency {c:>4}: {lv.req_per_s:6.2f} req/s, {lv.output_tok_per_s:8,.0f} tok/s")
                if lv.errors > lv.requests // 2:
                    break
                flat = flat + 1 if lv.req_per_s < best * 1.05 else 0
                best = max(best, lv.req_per_s)
                if flat >= 2:
                    break
                c *= 2
            report.peak_req_per_s = best
            if best <= 0:
                analyze(report)
                return report
            rates = [round(best * f, 3) for f in cfg.rate_fractions]

        say("phase 2/2: goodput sweep (open loop, Poisson arrivals)")

        def measure(rate: float, min_duration: Optional[float] = None) -> RateLevel:
            ad = None
            if cfg.adaptive:  # blocks short enough that the minimum window holds the minimum count
                ad = Adaptive(
                    min_duration or cfg.min_duration,
                    max(cfg.max_duration, min_duration or 0.0),
                    check_every=min(1.0, cfg.min_duration / 5),
                    min_block=min(2.0, cfg.min_duration / 3),
                )
            t_start = time.time()
            lv = open_loop_level(
                client,
                workload,
                rate,
                cfg.duration,
                cfg.warmup,
                cfg.slo_ttft,
                cfg.slo_tpot,
                timeline,
                cfg.seed,
                adaptive=ad,
                target=cfg.attainment_target,
                pool=pool,
            )
            if power is not None:
                t_end = time.time()
                w = power.mean_watts(max(t_start, t_end - lv.duration_s), t_end)
                if w:
                    lv.gpu_watts = w
                    lv.output_tok_per_joule = lv.output_tok_per_s / w
            report.sweep.append(lv)
            how = {"pass": "passed", "fail": "failed", "limit": "undecided"}.get(lv.decided, "")
            how = f" ({how} after {lv.duration_s:.0f}s)" if how else ""
            say(f"  {rate:7.2f} req/s: attainment {lv.attainment:5.0%}, goodput {lv.goodput:6.2f} req/s{how}")
            return lv

        for rate in sorted(set(rates)):
            lv = measure(rate)
            if lv.attainment < 0.25 and lv.rate > (report.peak_req_per_s or 0) * 0.5:
                break  # far past the knee; higher rates only take longer

        # The probe can underestimate capacity (open-loop arrivals keep more requests in
        # flight than the probe tried). While the highest rate still passes, keep going.
        for _ in range(cfg.max_extensions):
            ok, rest = split_sweep(report.sweep, cfg)
            if rest or not ok:
                break
            measure(round(ok[-1].rate * 1.3, 3))

        for _ in range(cfg.bisect_steps):
            ok, rest = split_sweep(report.sweep, cfg)
            if not ok or not rest:
                break
            lo, hi = ok[-1].rate, rest[0].rate
            if hi - lo < 0.05 * hi:
                break
            measure(round((lo + hi) / 2, 3))

        # Near capacity a decode-bound server can be bistable: a lightly loaded state that
        # meets the SLO, and a congested one (more running -> slower steps -> more running)
        # that does not. A short window can land in the good state at a rate that will not
        # hold. Re-run the rate about to be reported with a long minimum window; if it fails,
        # the next lower passing rate becomes the candidate. A failed confirmation reopens the
        # gap between the candidate and the lowest failing rate (up to the whole grid step),
        # so narrow it again by bisection, now with long windows throughout.
        if cfg.adaptive:

            def long_window(lv: RateLevel) -> float:
                return confirm_window(lv.rate, lv.e2e_p50, cfg)

            confirms = rebisects = 0
            reopened = False  # a confirmation failed, so the gap above the candidate is unnarrowed
            while True:
                ok, rest = split_sweep(report.sweep, cfg)
                if not ok:
                    break
                cand = ok[-1]
                if not cand.confirmation and confirms < cfg.confirm:
                    confirms += 1
                    long_min = long_window(cand)
                    say(f"  confirming {cand.rate:.2f} req/s with a {long_min:.0f}s minimum window")
                    report.sweep.remove(cand)
                    lv = measure(cand.rate, long_min)
                    lv.confirmation = True
                    reopened = reopened or not _passes(lv, cfg)
                    continue
                if not reopened or not rest or rebisects >= cfg.bisect_steps:
                    break
                lo, hi = cand.rate, rest[0].rate
                if hi - lo < 0.05 * hi:
                    break
                rebisects += 1
                long_min = long_window(cand)
                say(f"  narrowing {lo:.2f}-{hi:.2f} req/s with a {long_min:.0f}s minimum window")
                measure(round((lo + hi) / 2, 3), long_min).confirmation = True


# ----------------------------------------------------------------------------- rendering

_RESET, _BOLD, _DIM = "\033[0m", "\033[1m", "\033[2m"
_GREEN, _YELLOW, _RED, _CYAN = "\033[32m", "\033[33m", "\033[31m", "\033[36m"

_BOTTLENECK_LABELS = {
    "kv_memory": "KV cache memory",
    "batch_limit": "engine batch-size cap",
    "decode_compute": "decode compute (TPOT)",
    "prefill_compute": "prefill compute (TTFT)",
    "none": "not reached",
    "unknown": "unknown",
}


def format_report(report: TuneReport, color: bool = True) -> str:
    def c(code: str, s: str) -> str:
        return f"{code}{s}{_RESET}" if color else s

    cfg = report.config
    ver = f" {report.server_version}" if report.server_version else ""
    out = [
        c(_BOLD, f"kvscope tune · {report.engine}{ver} · {report.model}"),
        c(
            _DIM,
            f"{report.target} · {report.workload} · SLO TTFT<={cfg.slo_ttft:g}s, TPOT<={cfg.slo_tpot * 1000:g}ms, "
            f"target {cfg.attainment_target:.0%}",
        ),
    ]
    if report.mean_prompt_tokens:
        out.append(
            c(
                _DIM,
                f"measured by the server: {report.mean_prompt_tokens:.0f} prompt / "
                f"{report.mean_output_tokens:.0f} output tokens per request on average",
            )
        )

    if report.probe:
        out += [
            "",
            c(_BOLD, "Capacity probe") + c(_DIM, " (closed loop: c requests always in flight; run/wait/KV are peaks)"),
        ]
        out.append(c(_DIM, "  conc    req/s   output tok/s            TTFT p50  TPOT p50   run wait   KV  preempt"))
        peak = max(p.output_tok_per_s for p in report.probe) or 1.0
        for p in report.probe:
            bar = "█" * int(round(16 * p.output_tok_per_s / peak))
            mark = c(_GREEN, "  ◀ best") if p.concurrency == report.best_concurrency else ""
            pre = c(_RED, f"{p.sched.preemptions:>7.0f}") if p.sched.preemptions else f"{p.sched.preemptions:>7.0f}"
            out.append(
                f"  {p.concurrency:>4}  {p.req_per_s:>7.2f}  {p.output_tok_per_s:>8,.0f} {c(_CYAN, bar.ljust(16))}"
                f"  {p.ttft_p50:>6.2f}s  {p.tpot_p50 * 1000:>6.1f}ms  {p.sched.max_running:>4} {p.sched.max_waiting:>4}"
                f"  {p.sched.max_kv:>4.0%} {pre}{mark}"
            )

    if report.sweep:
        out += [
            "",
            c(_BOLD, "Goodput sweep")
            + c(
                _DIM,
                " (open loop, Poisson arrivals; "
                + (
                    "each rate runs until its 99% interval clears the target"
                    if cfg.adaptive
                    else f"{cfg.duration:g}s per rate"
                )
                + "; run/wait/KV are peaks)",
            ),
        ]
        out.append(
            c(_DIM, "   req/s  window  attained  [95% CI]   goodput  TTFT p90  TPOT p90   run wait   KV  preempt")
        )
        for lv in sorted(report.sweep, key=lambda r: r.rate):
            ok = _passes(lv, cfg)
            att = c(_GREEN if ok else _RED, f"{lv.attainment:>7.0%}")
            lo, hi = lv.attainment_ci
            ttft = c(_GREEN if lv.ttft_p90 <= cfg.slo_ttft else _RED, f"{lv.ttft_p90:>6.2f}s")
            tpot = c(_GREEN if lv.tpot_p90 <= cfg.slo_tpot else _RED, f"{lv.tpot_p90 * 1000:>6.1f}ms")
            s = lv.sched
            pre = c(_RED, f"{s.preemptions:>7.0f}") if s.preemptions else f"{s.preemptions:>7.0f}"
            mark = c(_GREEN, "  ◀ max sustainable") if lv.rate == report.max_sustainable_rate else ""
            if not lv.stable:
                mark += c(_YELLOW, "  queue growing")
            if lv.decided == "limit":
                mark += c(_YELLOW, "  undecided at max window")
            if lv.client_late > 0.05:
                mark += c(_RED, f"  client fell behind ({lv.client_late:.0%} sent late)")
            if lv.confirmation:
                mark += c(_DIM, "  (long confirmation run)")
            out.append(
                f"  {lv.rate:>6.2f}  {lv.duration_s:>5.0f}s  {att}  [{lo:>3.0%}-{hi:>4.0%}]  {lv.goodput:>7.2f}  {ttft}  {tpot}"
                f"  {s.max_running:>4} {s.max_waiting:>4}  {s.max_kv:>4.0%} {pre}{mark}"
            )

    out += ["", c(_BOLD, f"Bottleneck: {_BOTTLENECK_LABELS.get(report.bottleneck, report.bottleneck)}")]
    out += [f"  • {f}" for f in report.findings]
    if report.actions:
        out += ["", c(_BOLD, "What to change")]
        out += [f"  → {a}" for a in report.actions]
    if report.checks:
        out += ["", c(_DIM, "Checks")]
        out += [c(_DIM, f"  {x}") for x in report.checks]
    return "\n".join(out) + "\n"
