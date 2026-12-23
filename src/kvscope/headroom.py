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


def _lognorm_cdf(x: float, mu: float, sigma: float) -> float:
    return 0.0 if x <= 0 else 0.5 * (1 + math.erf((math.log(x) - mu) / (sigma * math.sqrt(2))))


def fit_lognormal(b: Buckets, mean: float) -> Optional[Tuple[float, float]]:
    """(mu, sigma) of a lognormal with this mean whose CDF best matches the bucket counts."""
    if not b or b[-1][1] <= 0 or mean <= 0:
        return None
    total = b[-1][1]
    edges = [(le, c / total) for le, c in b if not math.isinf(le)]
    best = None
    for i in range(1, 300):
        sigma = i / 100
        mu = math.log(mean) - sigma * sigma / 2
        err = sum((_lognorm_cdf(le, mu, sigma) - f) ** 2 for le, f in edges)
        if best is None or err < best[0]:
            best = (err, mu, sigma)
    return None if best is None else (best[1], best[2])


def fraction_below(b: Buckets, x: float, mean: Optional[float] = None) -> Optional[float]:
    """Share of observations <= x. Exact at bucket edges; inside the bucket that holds x, it
    follows a lognormal fitted to the buckets and the mean (from _sum/_count), else a straight line.

    Latency buckets are coarse (vLLM's TPOT buckets jump from 25 to 50 ms): with most requests
    at 27-32 ms a straight line puts 60% of them under 40 ms, the fitted shape nearly all.
    """
    if not b or b[-1][1] <= 0:
        return None
    total, lo_le, lo_c = b[-1][1], 0.0, 0.0
    fit = fit_lognormal(b, mean) if mean else None
    for le, c in b:
        if x <= le:
            if math.isinf(le):
                return lo_c / total
            w = (x - lo_le) / (le - lo_le) if le > lo_le else 1.0
            if fit is not None:
                f_lo, f_hi = _lognorm_cdf(lo_le, *fit), _lognorm_cdf(le, *fit)
                if f_hi - f_lo > 1e-9:
                    w = (_lognorm_cdf(x, *fit) - f_lo) / (f_hi - f_lo)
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
    ttft_mean: Optional[float] = None  # s, from the histograms' _sum / _count
    tpot_mean: Optional[float] = None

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
    tpot_name = next((k for k in _TPOT if k in hb), "")
    tpot = hb.get(tpot_name, [])

    def mean_of(name: str) -> Optional[float]:
        n = d(name + "_count")
        return d(name + "_sum") / n if n > 0 else None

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
        ttft_ok=fraction_below(hb.get(_TTFT, []), slo_ttft, mean_of(_TTFT)),
        tpot_ok=fraction_below(tpot, slo_tpot, mean_of(tpot_name) if tpot_name else None),
        ttft_mean=mean_of(_TTFT),
        tpot_mean=mean_of(tpot_name) if tpot_name else None,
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
    decode_correction: Optional[float] = None  # live / simulated mean TPOT, applied (--online)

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


class CapacityModel:
    """The twin's capacity for a live workload, cached by rounded workload (a prediction takes seconds)."""

    def __init__(self, models, spec, slo_ttft: float, slo_tpot: float, target: float = 0.9, factor: float = 1.0,
                 points=None, online: bool = False):  # fmt: skip
        from kvscope.validation import BUILTIN

        self.models, self.spec, self.factor = list(models), spec, factor
        self.slo_ttft, self.slo_tpot, self.target = slo_ttft, slo_tpot, target
        self.points = BUILTIN if points is None else points
        self._cache: Dict[tuple, float] = {}
        # Online correction: the calibration drifts (another GPU of the same type, a driver,
        # thermal state, a co-tenant). Each window compares the live mean TPOT with what the
        # twin simulates for the same traffic at the same rate, and scales decode by the
        # ratio, smoothed over windows and kept within [0.67, 1.5].
        self.online = online
        self.decode_corr: Optional[float] = None

    def _workload(self, w: LiveWorkload):
        from kvscope.tune import Workload

        b = round(w.burstiness or 1.0, 1)
        return Workload(max(8, int(w.input_len)), max(2, int(w.output_len)), w.dist, burstiness=b), b

    def _scaled(self, c: float):
        import dataclasses

        return [dataclasses.replace(m, decode_scale=m.decode_scale * c) for m in self.models]

    def observe(self, w: LiveWorkload, alpha: float = 0.5, min_requests: int = 30) -> Optional[float]:
        """Update the decode correction from one window; returns this window's raw ratio."""
        from kvscope.twin import simulate

        if not self.models or not w.tpot_mean or w.completed < min_requests or w.rate < 0.05:
            return None
        wl, _b = self._workload(w)
        sims = sorted(simulate(m, self.spec, wl, w.rate, self.slo_ttft, self.slo_tpot, 1500, 0).tpot_mean
                      for m in self.models)  # fmt: skip
        sim = sims[len(sims) // 2]
        if sim <= 0:
            return None
        r = min(1.5, max(0.67, w.tpot_mean / sim))
        self.decode_corr = r if self.decode_corr is None else (1 - alpha) * self.decode_corr + alpha * r
        return r

    def __call__(self, w: LiveWorkload) -> Optional[float]:
        from kvscope.twin import predict_capacities

        if not self.models or w.rate < 0.05:
            return None
        wl, b = self._workload(w)
        corr = round(self.decode_corr or 1.0, 2)
        key = (round(w.input_len, -1), round(w.output_len, -1), w.dist, b, corr)
        if key not in self._cache:
            models = self._scaled(corr) if corr != 1.0 else self.models
            caps = predict_capacities(models, self.spec, wl, self.slo_ttft, self.slo_tpot, target=self.target)
            self._cache[key] = caps[len(caps) // 2] * self.factor
        return self._cache[key]

    def assess(self, w: LiveWorkload) -> Headroom:
        from kvscope.validation import interval

        raw = self.observe(w) if self.online else None
        cap = self(w)
        h = assess(w, cap, interval(cap, self.points) if cap else None, self.slo_ttft, self.slo_tpot)
        if self.online and self.decode_corr is not None:
            h.decode_correction = self.decode_corr
            if abs(self.decode_corr - 1) >= 0.05:
                way = "slower" if self.decode_corr > 1 else "faster"
                now = f" (this window {raw:.2f}x)" if raw else ""
                h.notes.append(
                    f"online: live decode runs {abs(self.decode_corr - 1):.0%} {way} than the calibration{now}; "
                    "capacity corrected"
                )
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
