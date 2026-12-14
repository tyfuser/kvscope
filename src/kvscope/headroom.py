"""`kvscope headroom`: how much more traffic a running server takes, from its own /metrics.

No load test. Over a window of live traffic it reads, from vLLM's counters and histograms:
- the arrival rate, and how bursty arrivals are;
- the mean prompt and output lengths, and how much they vary;
- the share of requests that met the TTFT and TPOT SLOs.
The twin, calibrated once on the same model and GPU, then predicts the rate this workload
sustains under the SLOs. Headroom = 1 - current rate / that capacity.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from kvscope.scraper import fetch_metrics_text, normalize_metrics_url, parse_prometheus_series

Buckets = List[Tuple[float, float]]  # (upper bound, cumulative count), sorted

_PROMPT = "vllm:request_prompt_tokens"
_GEN = "vllm:request_generation_tokens"
_TTFT = "vllm:time_to_first_token_seconds"
_TPOT = ("vllm:request_time_per_output_token_seconds", "vllm:time_per_output_token_seconds")


@dataclass
class Sample:
    t: float
    hist: Dict[str, Buckets]
    sums: Dict[str, float]  # histogram _sum and _count, counters
    in_system: float  # running + waiting


def read_sample(series, t: float) -> Sample:
    hist: Dict[str, Dict[float, float]] = {}
    sums: Dict[str, float] = {}
    in_system = 0.0
    for name, labels, val in series:
        if name.endswith("_bucket") and "le" in labels:
            le = math.inf if labels["le"] in ("+Inf", "Inf") else float(labels["le"])
            h = hist.setdefault(name[: -len("_bucket")], {})
            h[le] = h.get(le, 0.0) + val
        elif name.endswith(("_sum", "_count", "_total")):
            sums[name] = sums.get(name, 0.0) + val
        elif name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            in_system += val
    return Sample(t, {k: sorted(v.items()) for k, v in hist.items()}, sums, in_system)


def delta_buckets(a: Buckets, b: Buckets) -> Buckets:
    prev = dict(a)
    return [(le, max(0.0, c - prev.get(le, 0.0))) for le, c in b]


def fraction_below(b: Buckets, x: float) -> Optional[float]:
    """Share of observations <= x, interpolating linearly inside the bucket that holds x."""
    if not b or b[-1][1] <= 0:
        return None
    total, lo_le, lo_c = b[-1][1], 0.0, 0.0
    for le, c in b:
        if x <= le:
            if math.isinf(le):
                return lo_c / total
            w = (x - lo_le) / (le - lo_le) if le > lo_le else 1.0
            return (lo_c + w * (c - lo_c)) / total
        lo_le, lo_c = le, c
    return 1.0


def bucket_cv(b: Buckets, mean: float) -> Optional[float]:
    """Coefficient of variation from bucket midpoints (rough: the buckets are coarse)."""
    if not b or b[-1][1] <= 1 or mean <= 0:
        return None
    total, lo_le, lo_c, var = b[-1][1], 0.0, 0.0, 0.0
    for le, c in b:
        n = c - lo_c
        if n > 0:
            mid = 2 * lo_le if math.isinf(le) else (lo_le + le) / 2
            var += n * (mid - mean) ** 2
        lo_le, lo_c = (lo_le if math.isinf(le) else le), c
    return math.sqrt(var / total) / mean


def arrival_burstiness(samples: Sequence[Sample], succ: str = "vllm:request_success_total") -> Optional[float]:
    """Inter-arrival CV from per-interval arrivals: arrivals = change in (running + waiting) + completions.

    For a renewal process the count's variance-to-mean ratio over a window tends to CV^2;
    over 1 s windows at a few requests per second this is rough but separates Poisson (1)
    from bursty (2-4) traffic.
    """
    counts = []
    for a, b in zip(samples, samples[1:]):
        done = b.sums.get(succ, 0.0) - a.sums.get(succ, 0.0)
        counts.append(max(0.0, b.in_system - a.in_system + done))
    if len(counts) < 10 or statistics.mean(counts) <= 0:
        return None
    d = statistics.variance(counts) / statistics.mean(counts)
    return min(4.0, max(1.0, math.sqrt(d)))


@dataclass
class LiveWorkload:
    window_s: float
    rate: float  # requests/s, arrivals
    completed: int
    input_len: float
    output_len: float
    input_cv: Optional[float]
    output_cv: Optional[float]
    burstiness: Optional[float]
    ttft_ok: Optional[float]  # share of finished requests that met the TTFT SLO
    tpot_ok: Optional[float]

    @property
    def dist(self) -> str:
        cvs = [c for c in (self.input_cv, self.output_cv) if c is not None]
        return "lognormal" if cvs and max(cvs) > 0.25 else "fixed"


def infer_workload(samples: Sequence[Sample], slo_ttft: float, slo_tpot: float) -> Optional[LiveWorkload]:
    if len(samples) < 2:
        return None
    a, b = samples[0], samples[-1]
    dt = b.t - a.t

    def d(name: str) -> float:
        return b.sums.get(name, 0.0) - a.sums.get(name, 0.0)

    n_in, n_out = d(_PROMPT + "_count"), d(_GEN + "_count")
    if dt <= 0 or n_in < 1 or n_out < 1:
        return None
    mi, mo = d(_PROMPT + "_sum") / n_in, d(_GEN + "_sum") / n_out
    hb = {k: delta_buckets(a.hist.get(k, []), b.hist.get(k, [])) for k in b.hist}
    tpot = next((hb[k] for k in _TPOT if k in hb), [])
    arrivals = b.in_system - a.in_system + d("vllm:request_success_total")
    return LiveWorkload(
        window_s=dt,
        rate=max(0.0, arrivals) / dt,
        completed=int(n_in),
        input_len=mi,
        output_len=mo,
        input_cv=bucket_cv(hb.get(_PROMPT, []), mi),
        output_cv=bucket_cv(hb.get(_GEN, []), mo),
        burstiness=arrival_burstiness(samples),
        ttft_ok=fraction_below(hb.get(_TTFT, []), slo_ttft),
        tpot_ok=fraction_below(tpot, slo_tpot),
    )


@dataclass
class Headroom:
    workload: LiveWorkload
    capacity: Optional[float] = None  # req/s this workload sustains under the SLOs
    interval_80: Optional[Tuple[float, float]] = None
    headroom: Optional[float] = None  # 1 - rate / capacity
    verdict: str = ""  # ok | tight | over | idle | unknown
    notes: List[str] = field(default_factory=list)
    slo_ttft: float = 0.0
    slo_tpot: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["workload"]["dist"] = self.workload.dist
        return d


def assess(w: LiveWorkload, capacity: Optional[float], iv: Optional[Tuple[float, float]], slo_ttft: float,
           slo_tpot: float, tight: float = 0.2) -> Headroom:  # fmt: skip
    h = Headroom(w, capacity, iv, slo_ttft=slo_ttft, slo_tpot=slo_tpot)
    if w.rate < 0.05:
        h.verdict = "idle"
        h.notes.append("almost no traffic in the window: nothing to measure headroom against")
    elif capacity is None or capacity <= 0:
        h.verdict = "unknown"
    else:
        h.headroom = 1 - w.rate / capacity
        low = iv[0] if iv else capacity
        h.verdict = "over" if w.rate > capacity else "tight" if w.rate > (1 - tight) * low else "ok"
    met = [x for x in (w.ttft_ok, w.tpot_ok) if x is not None]
    if met and h.verdict == "ok" and min(met) < 0.9:
        h.notes.append(
            f"but only {min(met):.0%} of requests met an SLO in this window: the twin says the rate fits, the "
            "server says otherwise (a burst, long prompts, or a calibration from another setup)"
        )
    if w.input_len > 0 and w.burstiness is None:
        h.notes.append("too few intervals to estimate burstiness; assumed Poisson")
    return h


def watch(url: str, window_s: float, every: float = 1.0, now: Callable[[], float] = time.time,
          fetch: Callable[[str], str] = lambda e: fetch_metrics_text(e, timeout=3.0)) -> List[Sample]:  # fmt: skip
    endpoint = normalize_metrics_url(url)
    out: List[Sample] = []
    end = now() + window_s
    while True:
        t = now()
        out.append(read_sample(parse_prometheus_series(fetch(endpoint)), t))
        if t >= end:
            return out
        time.sleep(max(0.0, min(every, end - now())))


def format_headroom(h: Headroom) -> str:
    w = h.workload

    def pct(x: Optional[float]) -> str:
        return "n/a" if x is None else f"{x:.0%}"

    burst = "n/a" if w.burstiness is None else f"{w.burstiness:.1f}"
    lines = [
        f"kvscope headroom · last {w.window_s:.0f}s of live traffic",
        f"  traffic    {w.rate:.2f} req/s · {w.input_len:,.0f} in / {w.output_len:,.0f} out tokens ({w.dist}) · "
        f"arrival CV {burst}",
        f"  SLOs met   TTFT <= {h.slo_ttft:g}s: {pct(w.ttft_ok)} · TPOT <= {h.slo_tpot * 1000:g}ms: {pct(w.tpot_ok)}"
        f"  ({w.completed} requests)",
    ]
    if h.capacity:
        iv = f" (80% interval {h.interval_80[0]:.2f}-{h.interval_80[1]:.2f})" if h.interval_80 else ""
        lines.append(f"  capacity   {h.capacity:.2f} req/s for this traffic under the SLOs{iv}")
    if h.headroom is not None:
        more = h.capacity / w.rate if w.rate > 0 and h.capacity else 0
        lines.append(
            f"  headroom   {h.headroom:+.0%}"
            + (f": about {more:.1f}x today's traffic before the SLOs break" if h.headroom > 0 else "")
        )
    verdict = {
        "ok": "OK: room to grow.",
        "tight": "TIGHT: within 20% of capacity (or of the interval's low end). Add capacity before a peak.",
        "over": "OVER: more traffic than this server sustains under the SLOs. Add a replica or relax the SLOs.",
        "idle": "IDLE.",
        "unknown": "No capacity estimate (give --twin calibration files).",
    }[h.verdict]
    lines.append(verdict)
    lines += [f"  - {n}" for n in h.notes]
    return "\n".join(lines) + "\n"
