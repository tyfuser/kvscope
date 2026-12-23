"""Zero-dependency Prometheus /metrics scraper for vLLM, SGLang & paged-infer + demo generator."""

from __future__ import annotations

import math
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from kvscope import __version__
from kvscope import net as _net

_PROM_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+"
    r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?[Ii]nf|[Nn]a[Nn])"
    r"(?:\s+\d+)?$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

# Label keys that identify one engine replica (vLLM data-parallel engines, SGLang DP ranks).
_REPLICA_LABEL_KEYS: Tuple[str, ...] = ("engine", "dp_rank")

PromSeries = List[Tuple[str, Dict[str, str], float]]


@dataclass
class KVMetricsSnapshot:
    timestamp: float
    engine: str
    kv_cache_usage: float
    prefix_cache_hit_rate: Optional[float]
    requests_running: int
    requests_waiting: int
    preemptions_total: float
    preemptions_per_sec: float = 0.0
    status: str = "HEALTHY"
    phase_label: str = ""
    raw_metrics: Dict[str, float] = field(default_factory=dict)
    # One entry per engine replica when the server exposes more than one (e.g. vLLM DP).
    per_engine: List[Dict[str, object]] = field(default_factory=list)
    # KV offload tiers, PD-disaggregation transfer and block-lifetime stats, when exposed.
    kv_tiers: Dict[str, float] = field(default_factory=dict)
    # Plain-language findings with a next step (see diagnose()).
    hints: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "timestamp": round(self.timestamp, 3),
            "engine": self.engine,
            "kv_cache_usage": round(self.kv_cache_usage, 4),
            "prefix_cache_hit_rate": (
                round(self.prefix_cache_hit_rate, 4) if self.prefix_cache_hit_rate is not None else None
            ),
            "requests_running": self.requests_running,
            "requests_waiting": self.requests_waiting,
            "preemptions_total": round(self.preemptions_total, 2),
            "preemptions_per_sec": round(self.preemptions_per_sec, 3),
            "status": self.status,
            "phase_label": self.phase_label,
            "per_engine": self.per_engine,
            "kv_tiers": {k: round(v, 4) for k, v in self.kv_tiers.items()},
            "hints": self.hints,
        }


def parse_prometheus_series(text: str) -> PromSeries:
    """Parse Prometheus exposition text into (name, labels, value) series, one per sample line."""
    series: PromSeries = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        try:
            val = float(m.group("value"))
        except ValueError:
            continue
        if math.isnan(val) or math.isinf(val):
            continue
        labels = dict(_LABEL_RE.findall(m.group("labels") or ""))
        series.append((m.group("name"), labels, val))
    return series


def aggregate_series(series: PromSeries) -> Dict[str, float]:
    """Collapse label series into one value per metric name.

    Occupancy gauges (usage / perc / utilization) take the MAX across series, so one
    replica that is full is never averaged away by idle replicas. Ratios (rate / ratio)
    are averaged; counters, queues and histogram _sum/_count are summed.
    """
    sums: Dict[str, float] = {}
    maxes: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for name, _labels, val in series:
        sums[name] = sums.get(name, 0.0) + val
        maxes[name] = max(maxes.get(name, val), val)
        counts[name] = counts.get(name, 0) + 1

    result: Dict[str, float] = {}
    for name, total in sums.items():
        cnt = counts[name]
        if cnt > 1 and any(tok in name for tok in ("perc", "usage", "utilization")):
            result[name] = maxes[name]
        elif cnt > 1 and any(tok in name for tok in ("rate", "ratio")):
            result[name] = total / cnt
        else:
            result[name] = total
    return result


def parse_prometheus_text(text: str) -> Dict[str, float]:
    """Parse Prometheus exposition text into a metric_name -> float dictionary."""
    return aggregate_series(parse_prometheus_series(text))


# (usage metric, running metric, waiting metric) per engine family, for the per-replica view.
_REPLICA_METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting"),
    ("vllm:gpu_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting"),
    ("sglang:token_usage", "sglang:num_running_reqs", "sglang:num_queue_reqs"),
)


def extract_per_engine(series: Optional[PromSeries]) -> List[Dict[str, object]]:
    """Return per-replica KV usage / queue rows when the server exposes 2+ engine replicas."""
    if not series:
        return []
    for usage_name, running_name, waiting_name in _REPLICA_METRICS:
        rows: Dict[str, Dict[str, object]] = {}
        for name, labels, val in series:
            key = next((labels[k] for k in _REPLICA_LABEL_KEYS if k in labels), None)
            if key is None:
                continue
            row = rows.setdefault(key, {"engine": key, "kv_cache_usage": None, "running": 0, "waiting": 0})
            if name == usage_name:
                usage = _normalize_ratio(val) or 0.0
                prev = row["kv_cache_usage"]
                row["kv_cache_usage"] = usage if prev is None else max(float(prev), usage)  # type: ignore[arg-type]
            elif name == running_name:
                row["running"] = int(row["running"]) + int(round(val))  # type: ignore[call-overload]
            elif name == waiting_name:
                row["waiting"] = int(row["waiting"]) + int(round(val))  # type: ignore[call-overload]
        rows = {k: r for k, r in rows.items() if r["kv_cache_usage"] is not None}
        if len(rows) > 1:

            def _sort_key(k: str) -> Tuple[int, object]:
                return (0, int(k)) if k.isdigit() else (1, k)

            return [rows[k] for k in sorted(rows, key=_sort_key)]
    return []


def _windowed_ratio(
    metrics: Dict[str, float],
    prev: Optional[Dict[str, float]],
    num_key: str,
    den_key: str,
) -> Optional[float]:
    """num/den over the last scrape interval, falling back to the cumulative ratio."""
    if num_key not in metrics or den_key not in metrics:
        return None
    num, den = metrics[num_key], metrics[den_key]
    if prev is not None and num_key in prev and den_key in prev:
        d_num, d_den = num - prev[num_key], den - prev[den_key]
        if d_den > 0 and d_num >= 0:
            return d_num / d_den
    return num / den if den > 0 else None


def extract_kv_tiers(
    metrics: Dict[str, float],
    prev: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """KV offload-tier, PD-transfer and block-lifetime stats, only for metrics the server exposes.

    vLLM: external prefix cache (KV connectors such as LMCache / CPU offloading) and the
    block lifetime histograms enabled by ``--kv-cache-metrics``.
    SGLang: HiCache host tier occupancy and PD-disaggregation KV transfer histograms.
    """
    tiers: Dict[str, float] = {}

    def put(key: str, value: Optional[float]) -> None:
        if value is not None and not math.isnan(value):
            tiers[key] = value

    ext_hit = _windowed_ratio(
        metrics, prev, "vllm:external_prefix_cache_hits_total", "vllm:external_prefix_cache_queries_total"
    )
    put("external_prefix_hit_rate", None if ext_hit is None else max(0.0, min(1.0, ext_hit)))
    put(
        "block_lifetime_s",
        _windowed_ratio(metrics, prev, "vllm:kv_block_lifetime_seconds_sum", "vllm:kv_block_lifetime_seconds_count"),
    )
    put(
        "block_idle_before_evict_s",
        _windowed_ratio(
            metrics,
            prev,
            "vllm:kv_block_idle_before_evict_seconds_sum",
            "vllm:kv_block_idle_before_evict_seconds_count",
        ),
    )
    put(
        "block_reuse_gap_s",
        _windowed_ratio(metrics, prev, "vllm:kv_block_reuse_gap_seconds_sum", "vllm:kv_block_reuse_gap_seconds_count"),
    )

    # Speculative decoding (vLLM v1): share of draft tokens accepted, and tokens per verify step.
    acc = _windowed_ratio(
        metrics, prev, "vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_draft_tokens_total"
    )
    put("spec_acceptance", None if acc is None else max(0.0, min(1.0, acc)))
    per = _windowed_ratio(
        metrics, prev, "vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_drafts_total"
    )
    put("spec_tokens_per_step", None if per is None else 1.0 + per)

    used, total = metrics.get("sglang:hicache_host_used_tokens"), metrics.get("sglang:hicache_host_total_tokens")
    if used is not None and total:
        put("host_tier_usage", max(0.0, min(1.0, used / total)))
    put(
        "kv_transfer_gb_s",
        _windowed_ratio(metrics, prev, "sglang:kv_transfer_speed_gb_s_sum", "sglang:kv_transfer_speed_gb_s_count"),
    )
    put(
        "kv_transfer_latency_ms",
        _windowed_ratio(metrics, prev, "sglang:kv_transfer_latency_ms_sum", "sglang:kv_transfer_latency_ms_count"),
    )
    return tiers


def _normalize_ratio(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    if value > 1.0 and value <= 100.0:
        value = value / 100.0
    return max(0.0, min(1.0, value))


# Statuses, from calm to bad. A full KV cache is not an error in vLLM / SGLang: the pool is
# reserved up front and the scheduler preempts or queues requests when it runs out, so the
# status is driven by preemptions and queueing, not by KV usage alone.
STATUSES = ("IDLE", "HEALTHY", "QUEUEING", "PREEMPTING")

# Engine-specific knobs named in hints: (more KV memory, fewer concurrent requests).
_ENGINE_FLAGS = {
    "vllm": ("--gpu-memory-utilization", "--max-num-seqs"),
    "sglang": ("--mem-fraction-static", "--max-running-requests"),
}

RATE_WINDOW_S = 10.0


def _windowed_rate(
    value: float,
    ts: float,
    history: Optional[Sequence["KVMetricsSnapshot"]],
    attr: str = "preemptions_total",
    window_s: float = RATE_WINDOW_S,
) -> float:
    """Per-second increase of a counter over roughly the last `window_s` seconds."""
    if not history:
        return 0.0
    ref = history[-1]
    for snap in reversed(history):
        ref = snap
        if ts - snap.timestamp >= window_s:
            break
    dt = ts - ref.timestamp
    prev = float(getattr(ref, attr))
    if dt <= 1e-6 or value < prev:  # no time elapsed, or counter reset
        return 0.0
    return (value - prev) / dt


def classify_status(running: int, waiting: int, preemptions_per_sec: float) -> str:
    if preemptions_per_sec > 0.0:
        return "PREEMPTING"
    if waiting > 0:
        return "QUEUEING"
    if running == 0:
        return "IDLE"
    return "HEALTHY"


def diagnose(snap: "KVMetricsSnapshot") -> List[Dict[str, str]]:
    """Plain-language findings with a next step, most important first (at most three)."""
    hints: List[Dict[str, str]] = []
    more_mem, fewer_seqs = _ENGINE_FLAGS.get(snap.engine, ("more KV memory", "a lower concurrency limit"))

    if snap.preemptions_per_sec > 0.0:
        hints.append(
            {
                "level": "bad",
                "text": (
                    f"Preempting {snap.preemptions_per_sec:.1f} req/s: the KV cache cannot hold every running "
                    f"request, so some are evicted and recomputed. Give it more KV memory ({more_mem}, or more "
                    f"GPUs) or admit fewer requests at once ({fewer_seqs})."
                ),
            }
        )
    elif snap.requests_waiting > 0 and snap.kv_cache_usage >= 0.9:
        hints.append(
            {
                "level": "warn",
                "text": (
                    f"{snap.requests_waiting} requests wait because the KV cache is full. More KV memory "
                    f"({more_mem}) lets more of them run."
                ),
            }
        )
    elif snap.requests_waiting > 0 and snap.kv_cache_usage < 0.7:
        hints.append(
            {
                "level": "warn",
                "text": (
                    f"{snap.requests_waiting} requests wait while the KV cache still has room: the server hit its "
                    f"batch limit ({fewer_seqs}) or is compute-bound."
                ),
            }
        )

    if len(snap.per_engine) > 1:
        usages = [float(r["kv_cache_usage"]) for r in snap.per_engine]  # type: ignore[arg-type]
        if max(usages) - min(usages) >= 0.3:
            hints.append(
                {
                    "level": "warn",
                    "text": (
                        f"Engine replicas are unbalanced (KV {min(usages) * 100:.0f}% to {max(usages) * 100:.0f}%). "
                        "Check how requests are routed across data-parallel engines."
                    ),
                }
            )

    acc = snap.kv_tiers.get("spec_acceptance")
    if acc is not None and acc < 0.5 and snap.requests_running >= 32:
        hints.append(
            {
                "level": "warn",
                "text": (
                    f"Speculative decoding accepts only {acc * 100:.0f}% of draft tokens with {snap.requests_running} "
                    "running. At large batches decode is compute-bound, so rejected drafts cost real time and "
                    "speculation can be slower than none. Measure with it off: `kvscope tune --baseline` on both."
                ),
            }
        )

    hit = snap.prefix_cache_hit_rate
    if hit is not None and hit < 0.3 and snap.requests_running > 0:
        hints.append(
            {
                "level": "info",
                "text": (
                    f"Prefix cache hit rate is {hit * 100:.0f}%. If your requests share a system prompt, something "
                    "early in it changes per request: find it with `kvscope prefix-xray` or `kvscope proxy`."
                ),
            }
        )
    return hints[:3]


_VLLM_PREFIX_COUNTER_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries"),
    ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
    ("vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_queries_total"),
)


def _extract_vllm_prefix_counters(
    metrics: Dict[str, float],
) -> Optional[Tuple[str, float, float]]:
    """Return (pair_key, hits, queries) if any vLLM prefix-cache counter pair is present."""
    for hits_key, queries_key in _VLLM_PREFIX_COUNTER_PAIRS:
        if hits_key in metrics and queries_key in metrics:
            return (hits_key, metrics[hits_key], metrics[queries_key])
    return None


def extract_kv_snapshot(
    metrics: Dict[str, float],
    timestamp: Optional[float] = None,
    history: Optional[Sequence[KVMetricsSnapshot]] = None,
    series: Optional[PromSeries] = None,
) -> KVMetricsSnapshot:
    """Auto-detect engine (vLLM / SGLang / paged-infer) and extract a KVMetricsSnapshot.

    Pass the raw label ``series`` to also get the per-replica breakdown.
    """
    ts = timestamp if timestamp is not None else time.time()

    has_vllm = any(k.startswith("vllm:") for k in metrics)
    has_sglang = any(k.startswith("sglang:") for k in metrics)
    has_paged = any(k.startswith("paged_infer_") for k in metrics)

    kv_usage = 0.0
    prefix_hit: Optional[float] = None
    running = 0
    waiting = 0
    preemptions = 0.0
    engine = "unknown"

    if has_vllm:
        engine = "vllm"
        raw_usage = metrics.get(
            "vllm:gpu_cache_usage_perc",
            metrics.get("vllm:kv_cache_usage_perc", 0.0),
        )
        kv_usage = _normalize_ratio(raw_usage) or 0.0
        running = int(round(metrics.get("vllm:num_requests_running", 0.0)))
        waiting = int(round(metrics.get("vllm:num_requests_waiting", 0.0)))
        preemptions = float(metrics.get("vllm:num_preemptions_total", 0.0))

        counter_pair = _extract_vllm_prefix_counters(metrics)
        if counter_pair is not None:
            pair_key, hits, queries = counter_pair
            prev_pair = _extract_vllm_prefix_counters(history[-1].raw_metrics) if history else None
            if prev_pair is not None and prev_pair[0] == pair_key:
                d_hits = hits - prev_pair[1]
                d_queries = queries - prev_pair[2]
                if d_queries > 0 and d_hits >= 0:
                    prefix_hit = _normalize_ratio(d_hits / d_queries)
                elif d_queries == 0 and d_hits == 0:
                    prefix_hit = (
                        history[-1].prefix_cache_hit_rate
                        if history[-1].prefix_cache_hit_rate is not None
                        else (_normalize_ratio(hits / queries) if queries > 0 else None)
                    )
                elif queries > 0:
                    # Counter reset: fall back to cumulative ratio for this sample.
                    prefix_hit = _normalize_ratio(hits / queries)
            elif queries > 0:
                # First scrape: fall back to cumulative ratio.
                prefix_hit = _normalize_ratio(hits / queries)
        elif "vllm:gpu_prefix_cache_hit_rate" in metrics:
            prefix_hit = _normalize_ratio(metrics["vllm:gpu_prefix_cache_hit_rate"])
        elif "vllm:prefix_cache_hit_rate" in metrics:
            prefix_hit = _normalize_ratio(metrics["vllm:prefix_cache_hit_rate"])

    elif has_sglang:
        engine = "sglang"
        kv_usage = _normalize_ratio(metrics.get("sglang:token_usage", 0.0)) or 0.0
        prefix_hit = _normalize_ratio(metrics.get("sglang:cache_hit_rate"))
        waiting = int(round(metrics.get("sglang:num_queue_reqs", 0.0)))
        running = int(round(metrics.get("sglang:num_running_reqs", 0.0)))
        # SGLang calls preemption "retraction". Newer releases export a counter; v0.5.x
        # exports a per-request histogram whose _sum is the total number of retractions.
        preemptions = 0.0
        for key in (
            "sglang:num_retracted_requests_total",
            "sglang:num_retractions_sum",
            "sglang:num_preemptions_total",
        ):
            if key in metrics:
                preemptions = float(metrics[key])
                break

    elif has_paged:
        engine = "paged-infer"
        kv_usage = _normalize_ratio(metrics.get("paged_infer_kv_cache_utilization", 0.0)) or 0.0
        prefix_hit = _normalize_ratio(metrics.get("paged_infer_prefix_cache_hit_ratio"))
        running = int(round(metrics.get("paged_infer_requests_running", 0.0)))
        waiting = int(round(metrics.get("paged_infer_requests_waiting", 0.0)))
        preemptions = float(metrics.get("paged_infer_preemptions_total", 0.0))

    preemptions_per_sec = _windowed_rate(preemptions, ts, history)
    status = classify_status(running, waiting, preemptions_per_sec)

    snap = KVMetricsSnapshot(
        timestamp=ts,
        engine=engine,
        kv_cache_usage=kv_usage,
        prefix_cache_hit_rate=prefix_hit,
        requests_running=running,
        requests_waiting=waiting,
        preemptions_total=preemptions,
        preemptions_per_sec=preemptions_per_sec,
        status=status,
        raw_metrics=metrics,
        per_engine=extract_per_engine(series),
        kv_tiers=extract_kv_tiers(metrics, history[-1].raw_metrics if history else None),
    )
    snap.hints = diagnose(snap)
    trap = detect_trap(snap, history or [])
    if trap:
        snap.hints = [trap] + snap.hints[:2]
    return snap


def detect_trap(
    snap: KVMetricsSnapshot,
    history: Sequence[KVMetricsSnapshot],
    lookback: float = 300.0,
    hold: float = 30.0,
) -> Optional[Dict[str, str]]:
    """The signature of a prefix-cache trap (see kvscope.agent): the hit rate fell well below
    its recent level and stayed there for `hold` seconds, while the KV cache is full and
    requests queue. Thrashing sessions recompute their whole context, which keeps the cache
    full, so it does not end by itself even when load falls back."""
    pts = [h for h in history if snap.timestamp - h.timestamp <= lookback] + [snap]
    hit = [(h.timestamp, h.prefix_cache_hit_rate) for h in pts if h.prefix_cache_hit_rate is not None]
    if len(hit) < 10:
        return None
    # Peak of a 5-sample moving median, so one lucky scrape is not the reference.
    med = [statistics.median(v for _t, v in hit[i : i + 5]) for i in range(len(hit) - 4)]
    peak = max(med)
    recent = [h for h in pts if snap.timestamp - h.timestamp <= hold]
    if peak < 0.5 or len(recent) < 3 or snap.timestamp - pts[0].timestamp < hold * 2:
        return None
    r_hit = [h.prefix_cache_hit_rate for h in recent if h.prefix_cache_hit_rate is not None]
    low = bool(r_hit) and max(r_hit) < 0.5 * peak
    full = min(h.kv_cache_usage for h in recent) >= 0.9
    queued = min(h.requests_waiting for h in recent) > 0
    if not (low and full and queued):
        return None
    now = statistics.mean(r_hit)
    return {
        "level": "bad",
        "text": (
            f"Possible prefix-cache trap: hit rate fell from {peak * 100:.0f}% to {now * 100:.0f}% and stayed down "
            f"for {hold:.0f}s while the KV cache is full and requests wait. Evicted sessions recompute their whole "
            "context, which keeps the cache full, so this can outlast the load that caused it. Briefly admit fewer "
            "new sessions, or add KV memory / CPU offload; reproduce it with `kvscope agent`."
        ),
    }


_ALLOWED_SCHEMES = ("http", "https")


def validate_http_url(url: str) -> str:
    """Validate that a URL uses http or https (rejecting file://, ftp://, etc.)."""
    raw = url.strip()
    if not raw:
        raise ValueError("URL must not be empty.")
    if "://" in raw:
        parsed = urllib.parse.urlparse(raw)
        if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
            raise ValueError(f"Unsupported URL scheme {parsed.scheme!r}: only http and https are allowed.")
        if not parsed.netloc:
            raise ValueError(f"Invalid URL (missing host): {raw!r}")
        return raw
    # Reject scheme-like prefixes without '://' such as 'file:/etc/passwd' or 'javascript:...'
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:(?!\d+(?:/|$))", raw):
        scheme = raw.split(":", 1)[0]
        raise ValueError(f"Unsupported URL scheme {scheme!r}: only http and https are allowed.")
    candidate = "http://" + raw
    parsed = urllib.parse.urlparse(candidate)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ValueError(f"Invalid HTTP(S) URL: {raw!r}")
    return candidate


def normalize_metrics_url(url: str) -> str:
    url = validate_http_url(url)
    if not url.rstrip("/").endswith("/metrics"):
        url = url.rstrip("/") + "/metrics"
    return url


def scrape_url(
    url: str,
    timeout: float = 3.0,
    history: Optional[Sequence[KVMetricsSnapshot]] = None,
) -> KVMetricsSnapshot:
    """Fetch and parse live Prometheus /metrics from a vLLM, SGLang, or paged-infer server."""
    endpoint = normalize_metrics_url(url)
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ValueError(f"Unsupported URL scheme {parsed.scheme!r}: only http and https are allowed.")
    body = fetch_metrics_text(endpoint, timeout=timeout)
    series = parse_prometheus_series(body)
    return extract_kv_snapshot(aggregate_series(series), history=history, series=series)


def _explain_fetch_error(endpoint: str, exc: Exception) -> str:
    """One-line reason plus the likely fix, for errors talking to /metrics."""
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code == 404:
            return (
                f"{endpoint} returned 404. SGLang serves /metrics only when started with --enable-metrics; "
                "otherwise check the port."
            )
        if exc.code in (401, 403):
            return f"{endpoint} returned {exc.code}: the server or a gateway in front of it requires auth."
        return f"{endpoint} returned HTTP {exc.code}."
    reason = getattr(exc, "reason", exc)
    if isinstance(reason, ConnectionRefusedError) or "refused" in str(reason).lower():
        return f"Nothing is listening at {endpoint} (connection refused). Is the server up, and is the port right?"
    if isinstance(reason, (TimeoutError, OSError)) and "timed out" in str(reason).lower():
        return f"{endpoint} timed out. The host may be unreachable from here (firewall, VPN, wrong IP)."
    return f"Could not reach {endpoint}: {reason}"


def fetch_metrics_text(endpoint: str, timeout: float = 3.0) -> str:
    req = urllib.request.Request(endpoint, headers={"User-Agent": f"kvscope/{__version__}"})
    try:
        with _net.urlopen(req, timeout=timeout) as resp:  # nosec B310
            return resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError) as exc:
        raise ConnectionError(_explain_fetch_error(endpoint, exc)) from exc


_ENGINE_PREFIXES = ("vllm:", "sglang:", "paged_infer_")
DEFAULT_CANDIDATES = ("http://localhost:8000", "http://localhost:30000")


def looks_like_engine_metrics(body: str) -> bool:
    return any(f"\n{p}" in "\n" + body for p in _ENGINE_PREFIXES)


def discover_server(candidates: Sequence[str] = DEFAULT_CANDIDATES, timeout: float = 0.8) -> Optional[str]:
    """Return the first candidate URL whose /metrics belongs to vLLM, SGLang or paged-infer."""
    for base in candidates:
        try:
            body = fetch_metrics_text(normalize_metrics_url(base), timeout=timeout)
        except ConnectionError:
            continue
        if looks_like_engine_metrics(body):
            return base
    return None


class MetricsScraper:
    """Stateful Prometheus /metrics scraper tracking windowed delta rates across scrapes."""

    def __init__(self, url: str = "http://localhost:8000", timeout: float = 3.0) -> None:
        self.url = normalize_metrics_url(url)
        self.timeout = timeout
        self.history: List[KVMetricsSnapshot] = []

    def parse_snapshot(
        self,
        prometheus_text: str,
        timestamp: Optional[float] = None,
    ) -> KVMetricsSnapshot:
        """Parse Prometheus exposition text using stateful history for windowed delta rates."""
        series = parse_prometheus_series(prometheus_text)
        snap = extract_kv_snapshot(aggregate_series(series), timestamp=timestamp, history=self.history, series=series)
        self.history.append(snap)
        return snap

    def scrape(self) -> KVMetricsSnapshot:
        """Fetch live /metrics from self.url and update stateful history."""
        snap = scrape_url(self.url, timeout=self.timeout, history=self.history)
        self.history.append(snap)
        return snap


class DemoWorkloadGenerator:
    """Scripted replay for `kvscope --demo` (no GPU needed).

    Each tick renders a Prometheus page in the format a real server uses and feeds it through
    the same parser as live mode, so the demo exercises every panel and hint. The script is
    modelled on a real vLLM run: two data-parallel engines, a timestamp creeping into the
    system prompt, the KV cache filling up, preemptions, and recovery once it is removed.
    """

    # (phase, kv usage per engine, prefix hit rate, running per engine, waiting per engine,
    #  new preemptions per engine, external-tier hit rate)
    _SCRIPT: List[Tuple[str, Tuple[float, float], float, Tuple[int, int], Tuple[int, int], Tuple[int, int], float]] = [
        ("Shared system prompt, prefix cache warm", (0.34, 0.31), 0.91, (9, 8), (0, 0), (0, 0), 0.30),
        ("Shared system prompt, prefix cache warm", (0.41, 0.38), 0.90, (10, 10), (0, 0), (0, 0), 0.32),
        ("A per-request timestamp lands in the system prompt", (0.58, 0.52), 0.44, (13, 12), (1, 1), (0, 0), 0.12),
        ("Prefix hits collapse, every prompt is prefilled again", (0.77, 0.66), 0.14, (15, 13), (4, 3), (0, 0), 0.04),
        ("KV cache full: requests queue", (0.93, 0.81), 0.11, (16, 14), (8, 6), (0, 0), 0.03),
        ("KV cache full: preemptions start", (0.99, 0.90), 0.09, (15, 15), (11, 9), (9, 4), 0.03),
        ("KV cache full: preemptions start", (0.99, 0.97), 0.08, (14, 15), (13, 12), (14, 11), 0.02),
        ("Timestamp moved to the last user turn, hits recover", (0.84, 0.80), 0.62, (15, 15), (5, 4), (2, 1), 0.18),
        ("Healthy again", (0.56, 0.52), 0.89, (12, 11), (0, 0), (0, 0), 0.29),
        ("Healthy again", (0.47, 0.45), 0.90, (11, 10), (0, 0), (0, 0), 0.31),
        ("Healthy again", (0.45, 0.43), 0.91, (10, 10), (0, 0), (0, 0), 0.31),
        ("Healthy again", (0.44, 0.42), 0.91, (10, 9), (0, 0), (0, 0), 0.30),
        ("Healthy again", (0.42, 0.40), 0.91, (10, 9), (0, 0), (0, 0), 0.30),
        ("Healthy again", (0.40, 0.38), 0.91, (9, 9), (0, 0), (0, 0), 0.30),
    ]

    def __init__(self, engine: str = "vllm", start_time: float = 1764734400.0) -> None:
        self.engine = engine
        self._tick = 0
        self._start_time = start_time
        self._scraper = MetricsScraper("http://demo")
        self.history = self._scraper.history
        n = 2
        self._preempt = [0.0] * n
        self._hits = [0.0] * n
        self._queries = [0.0] * n
        self._ext_hits = [0.0] * n
        self._ext_queries = [0.0] * n
        self._idle_sum = [0.0] * n
        self._idle_n = [0.0] * n
        self._life_sum = [0.0] * n
        self._life_n = [0.0] * n

    def _page(self, usage, hit, running, waiting, preempt, ext_hit) -> str:  # type: ignore[no-untyped-def]
        lines: List[str] = []
        for i in range(2):
            q = 9000.0 + 1500.0 * running[i]
            self._queries[i] += q
            self._hits[i] += q * hit
            miss = q * (1.0 - hit)
            self._ext_queries[i] += miss
            self._ext_hits[i] += miss * ext_hit
            self._preempt[i] += preempt[i]
            evictions = 40.0 + 30.0 * usage[i] * running[i]
            idle = 6.0 * (1.0 - usage[i]) + 0.4  # blocks are evicted sooner when the pool is full
            self._idle_sum[i] += evictions * idle
            self._idle_n[i] += evictions
            self._life_sum[i] += evictions * (idle + 0.6)
            self._life_n[i] += evictions
            e = f'engine="{i}",model_name="demo"'
            if self.engine == "sglang":
                e = f'dp_rank="{i}",model_name="demo"'
                lines += [
                    f"sglang:token_usage{{{e}}} {usage[i]}",
                    f"sglang:cache_hit_rate{{{e}}} {hit}",
                    f"sglang:num_running_reqs{{{e}}} {running[i]}",
                    f"sglang:num_queue_reqs{{{e}}} {waiting[i]}",
                    f"sglang:num_retracted_requests_total{{{e}}} {self._preempt[i]}",
                ]
                continue
            lines += [
                f"vllm:kv_cache_usage_perc{{{e}}} {usage[i]}",
                f"vllm:num_requests_running{{{e}}} {running[i]}",
                f"vllm:num_requests_waiting{{{e}}} {waiting[i]}",
                f"vllm:num_preemptions_total{{{e}}} {self._preempt[i]}",
                f"vllm:prefix_cache_queries_total{{{e}}} {self._queries[i]}",
                f"vllm:prefix_cache_hits_total{{{e}}} {self._hits[i]}",
                f"vllm:external_prefix_cache_queries_total{{{e}}} {self._ext_queries[i]}",
                f"vllm:external_prefix_cache_hits_total{{{e}}} {self._ext_hits[i]}",
                f"vllm:kv_block_idle_before_evict_seconds_sum{{{e}}} {self._idle_sum[i]}",
                f"vllm:kv_block_idle_before_evict_seconds_count{{{e}}} {self._idle_n[i]}",
                f"vllm:kv_block_lifetime_seconds_sum{{{e}}} {self._life_sum[i]}",
                f"vllm:kv_block_lifetime_seconds_count{{{e}}} {self._life_n[i]}",
            ]
        return "\n".join(lines) + "\n"

    def next_snapshot(self) -> KVMetricsSnapshot:
        phase, usage, hit, running, waiting, preempt, ext_hit = self._SCRIPT[self._tick % len(self._SCRIPT)]
        ts = self._start_time + self._tick * 2.0
        self._tick += 1
        snap = self._scraper.parse_snapshot(self._page(usage, hit, running, waiting, preempt, ext_hit), timestamp=ts)
        snap.phase_label = phase
        return snap
