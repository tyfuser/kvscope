"""Zero-dependency Prometheus /metrics scraper for vLLM, SGLang & paged-infer + demo generator."""

from __future__ import annotations

import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

_PROM_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+"
    r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?[Ii]nf|[Nn]a[Nn])"
    r"(?:\s+\d+)?$"
)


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
    oom_eta_seconds: Optional[float] = None
    status: str = "HEALTHY"
    phase_label: str = ""
    raw_metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "timestamp": round(self.timestamp, 3),
            "engine": self.engine,
            "kv_cache_usage": round(self.kv_cache_usage, 4),
            "prefix_cache_hit_rate": (
                round(self.prefix_cache_hit_rate, 4)
                if self.prefix_cache_hit_rate is not None
                else None
            ),
            "requests_running": self.requests_running,
            "requests_waiting": self.requests_waiting,
            "preemptions_total": round(self.preemptions_total, 2),
            "preemptions_per_sec": round(self.preemptions_per_sec, 3),
            "oom_eta_seconds": (
                round(self.oom_eta_seconds, 1)
                if self.oom_eta_seconds is not None
                else None
            ),
            "status": self.status,
            "phase_label": self.phase_label,
        }


def parse_prometheus_text(text: str) -> Dict[str, float]:
    """Parse Prometheus exposition text into a metric_name -> float dictionary.

    Multiple label series for the same gauge/counter are aggregated:
    rates/ratios/percentages are averaged, while counters/queues are summed.
    """
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        try:
            val = float(m.group("value"))
        except ValueError:
            continue
        if math.isnan(val) or math.isinf(val):
            continue
        sums[name] = sums.get(name, 0.0) + val
        counts[name] = counts.get(name, 0) + 1

    result: Dict[str, float] = {}
    for name, total in sums.items():
        cnt = counts[name]
        if cnt > 1 and any(
            tok in name for tok in ("perc", "usage", "rate", "ratio", "utilization")
        ):
            result[name] = total / cnt
        else:
            result[name] = total
    return result


def _normalize_ratio(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    if value > 1.0 and value <= 100.0:
        value = value / 100.0
    return max(0.0, min(1.0, value))


def estimate_oom_eta(
    samples: Sequence[Tuple[float, float]],
    threshold: float = 0.98,
) -> Optional[float]:
    """Estimate seconds until KV-cache utilization hits `threshold` using linear regression.

    Returns:
        0.0 if latest utilization is already >= threshold,
        None if fewer than 2 samples or utilization is flat/decreasing,
        positive float seconds otherwise.
    """
    if not samples:
        return None
    latest_t, latest_u = samples[-1]
    if latest_u >= threshold:
        return 0.0
    if len(samples) < 2:
        return None

    # Use recent window (up to last 10 points) for responsive slope estimation.
    window = samples[-10:]
    t0 = window[0][0]
    xs = [t - t0 for t, _ in window]
    ys = [u for _, u in window]
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 1e-9:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    if slope <= 1e-5:
        return None
    eta = (threshold - latest_u) / slope
    return max(0.0, eta)


def _classify_status(
    kv_usage: float,
    preemptions_per_sec: float,
    oom_eta: Optional[float],
    waiting: int,
) -> str:
    if kv_usage >= 0.95 or (oom_eta is not None and oom_eta <= 15.0):
        return "OOM_IMMINENT"
    if preemptions_per_sec >= 0.2 or (kv_usage >= 0.88 and waiting > 0):
        return "PREEMPTION_STORM"
    if kv_usage >= 0.75:
        return "ELEVATED"
    return "HEALTHY"


def extract_kv_snapshot(
    metrics: Dict[str, float],
    timestamp: Optional[float] = None,
    history: Optional[Sequence[KVMetricsSnapshot]] = None,
) -> KVMetricsSnapshot:
    """Auto-detect engine (vLLM / SGLang / paged-infer) and extract a KVMetricsSnapshot."""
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

        if "vllm:gpu_prefix_cache_hit_rate" in metrics:
            prefix_hit = _normalize_ratio(metrics["vllm:gpu_prefix_cache_hit_rate"])
        elif "vllm:prefix_cache_hit_rate" in metrics:
            prefix_hit = _normalize_ratio(metrics["vllm:prefix_cache_hit_rate"])
        elif (
            "vllm:gpu_prefix_cache_hits_total" in metrics
            and metrics.get("vllm:gpu_prefix_cache_queries_total", 0.0) > 0
        ):
            prefix_hit = _normalize_ratio(
                metrics["vllm:gpu_prefix_cache_hits_total"]
                / metrics["vllm:gpu_prefix_cache_queries_total"]
            )

    elif has_sglang:
        engine = "sglang"
        kv_usage = _normalize_ratio(metrics.get("sglang:token_usage", 0.0)) or 0.0
        prefix_hit = _normalize_ratio(metrics.get("sglang:cache_hit_rate"))
        waiting = int(round(metrics.get("sglang:num_queue_reqs", 0.0)))
        running = int(round(metrics.get("sglang:num_running_reqs", 0.0)))
        preemptions = float(metrics.get("sglang:num_preemptions_total", 0.0))

    elif has_paged:
        engine = "paged-infer"
        kv_usage = (
            _normalize_ratio(metrics.get("paged_infer_kv_cache_utilization", 0.0))
            or 0.0
        )
        prefix_hit = _normalize_ratio(
            metrics.get("paged_infer_prefix_cache_hit_ratio")
        )
        running = int(round(metrics.get("paged_infer_requests_running", 0.0)))
        waiting = int(round(metrics.get("paged_infer_requests_waiting", 0.0)))
        preemptions = float(metrics.get("paged_infer_preemptions_total", 0.0))

    preemptions_per_sec = 0.0
    samples: List[Tuple[float, float]] = []
    if history:
        prev = history[-1]
        dt = ts - prev.timestamp
        if dt > 1e-6 and preemptions >= prev.preemptions_total:
            preemptions_per_sec = (preemptions - prev.preemptions_total) / dt
        for h in history:
            samples.append((h.timestamp, h.kv_cache_usage))
    samples.append((ts, kv_usage))

    oom_eta = estimate_oom_eta(samples)
    status = _classify_status(kv_usage, preemptions_per_sec, oom_eta, waiting)

    return KVMetricsSnapshot(
        timestamp=ts,
        engine=engine,
        kv_cache_usage=kv_usage,
        prefix_cache_hit_rate=prefix_hit,
        requests_running=running,
        requests_waiting=waiting,
        preemptions_total=preemptions,
        preemptions_per_sec=preemptions_per_sec,
        oom_eta_seconds=oom_eta,
        status=status,
        raw_metrics=metrics,
    )


def normalize_metrics_url(url: str) -> str:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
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
    req = urllib.request.Request(endpoint, headers={"User-Agent": "kvtop/0.1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Failed to scrape {endpoint}: {exc}") from exc

    metrics = parse_prometheus_text(body)
    return extract_kv_snapshot(metrics, history=history)


class DemoWorkloadGenerator:
    """Deterministic bursty-workload replay generator for `kvtop --demo` (zero GPU needed)."""

    # (phase_label, kv_usage, prefix_hit, running, waiting, preemption_delta)
    _SCRIPT: List[Tuple[str, float, float, int, int, int]] = [
        ("Shared-Prefix Steady State", 0.36, 0.91, 14, 0, 0),
        ("Shared-Prefix Steady State", 0.41, 0.90, 16, 0, 0),
        ("1-Token Timestamp Jitter Injected", 0.56, 0.42, 22, 1, 0),
        ("Silent Prefix-Cache Miss Cascade", 0.72, 0.14, 28, 4, 1),
        ("KV Fragmentation & Queue Buildup", 0.84, 0.11, 31, 9, 3),
        ("PREEMPTION STORM (Swap/Recompute)", 0.93, 0.08, 32, 18, 7),
        ("OOM IMMINENT — Blocks Exhausted", 0.97, 0.06, 32, 26, 11),
        ("APC / Prefix Stabilized — Draining", 0.79, 0.68, 24, 6, 1),
        ("APC / Prefix Stabilized — Healthy", 0.52, 0.89, 18, 0, 0),
    ]

    DEMO_CULPRITS: List[Dict[str, object]] = [
        {
            "culprit": "timestamp_jitter",
            "offset_tok": 18,
            "hit_drop": "-79%",
            "detail": 'System prompt embeds `Current time: 2026-12-03T04:12:09Z` at token 18',
        },
        {
            "culprit": "reordered_json_tools",
            "offset_tok": 142,
            "hit_drop": "-64%",
            "detail": "Tool schema keys serialized with non-deterministic dict order",
        },
        {
            "culprit": "request_id_or_uuid",
            "offset_tok": 31,
            "hit_drop": "-82%",
            "detail": "`request_id=req_9f4a...` injected before shared RAG context",
        },
    ]

    def __init__(self, engine: str = "vllm", start_time: float = 1764734400.0) -> None:
        self.engine = engine
        self._tick = 0
        self._start_time = start_time
        self._preemptions = 0.0
        self.history: List[KVMetricsSnapshot] = []

    def next_snapshot(self) -> KVMetricsSnapshot:
        phase, usage, hit, running, waiting, p_delta = self._SCRIPT[
            self._tick % len(self._SCRIPT)
        ]
        self._preemptions += p_delta
        ts = self._start_time + self._tick * 2.0
        self._tick += 1

        if self.engine == "sglang":
            raw = {
                "sglang:token_usage": usage,
                "sglang:cache_hit_rate": hit,
                "sglang:num_running_reqs": float(running),
                "sglang:num_queue_reqs": float(waiting),
                "sglang:num_preemptions_total": self._preemptions,
            }
        elif self.engine == "paged-infer":
            raw = {
                "paged_infer_kv_cache_utilization": usage,
                "paged_infer_prefix_cache_hit_ratio": hit,
                "paged_infer_requests_running": float(running),
                "paged_infer_requests_waiting": float(waiting),
                "paged_infer_preemptions_total": self._preemptions,
            }
        else:
            raw = {
                "vllm:gpu_cache_usage_perc": usage,
                "vllm:gpu_prefix_cache_hit_rate": hit,
                "vllm:num_requests_running": float(running),
                "vllm:num_requests_waiting": float(waiting),
                "vllm:num_preemptions_total": self._preemptions,
            }

        snap = extract_kv_snapshot(raw, timestamp=ts, history=self.history)
        snap.phase_label = phase
        self.history.append(snap)
        return snap
