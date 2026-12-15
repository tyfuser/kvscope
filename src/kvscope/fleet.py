"""Headroom of a fleet of vLLM replicas, read from a Prometheus server.

On Kubernetes (llm-d, the vLLM production stack, KServe, a plain Deployment) nobody curls
each pod's /metrics: Prometheus scrapes them. This reads the same counters `headroom` reads,
for every replica at once, with one range query, and answers what an operator asks:
- how much more traffic the fleet takes before the SLOs break;
- how many replicas today's traffic needs, with the headroom you want to keep;
- whether one replica is overloaded while the fleet is fine (the router, not capacity).
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from kvscope import __version__
from kvscope import net as _net
from kvscope.headroom import Headroom, LiveWorkload, Sample, infer_workload, read_sample

_NAMES = (
    "vllm:(request_prompt_tokens|request_generation_tokens|time_to_first_token_seconds"
    "|request_time_per_output_token_seconds|time_per_output_token_seconds)_(bucket|sum|count)"
    "|vllm:request_success_total|vllm:num_requests_running|vllm:num_requests_waiting"
)

Series = Tuple[Dict[str, str], List[Tuple[float, float]]]  # labels (with __name__), [(t, value)]


def promql_selector(selector: str) -> str:
    """The series kvscope reads, narrowed by the user's label matchers (`model_name="x",namespace="llm"`)."""
    sel = selector.strip().strip("{}").strip()
    return "{__name__=~" + json.dumps(_NAMES) + ("," + sel if sel else "") + "}"


def fetch_json(url: str, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": f"kvscope/{__version__}"})
    with _net.urlopen(req, timeout=timeout) as resp:  # nosec B310
        return json.loads(resp.read().decode("utf-8"))


def query_range(prom: str, query: str, start: float, end: float, step: float,
                fetch: Callable[[str], dict] = fetch_json) -> List[Series]:  # fmt: skip
    qs = urllib.parse.urlencode({"query": query, "start": f"{start:.3f}", "end": f"{end:.3f}", "step": f"{step:g}"})
    body = fetch(prom.rstrip("/") + "/api/v1/query_range?" + qs)
    if body.get("status") != "success":
        raise ValueError(f"Prometheus: {body.get('error') or body.get('status')}")
    out: List[Series] = []
    for r in body.get("data", {}).get("result", []):
        pts = [(float(t), float(v)) for t, v in r.get("values", []) if v not in ("NaN", "+Inf", "-Inf")]
        out.append((dict(r.get("metric", {})), pts))
    return out


def replica_samples(series: Sequence[Series], by: str) -> Dict[str, List[Sample]]:
    """One list of Samples per replica (value of label `by`), one Sample per query step.

    Counters reset when a pod restarts; `infer_workload` clamps the negative deltas, and a
    restarted replica then reads as having less traffic in the window, never more.
    """
    rows: Dict[str, Dict[float, List[Tuple[str, Dict[str, str], float]]]] = {}
    for labels, pts in series:
        name = labels.get("__name__", "")
        rep = labels.get(by)
        if not name or rep is None:
            continue
        for t, v in pts:
            rows.setdefault(rep, {}).setdefault(t, []).append((name, labels, v))
    return {rep: [read_sample(ts[t], t) for t in sorted(ts)] for rep, ts in sorted(rows.items())}


@dataclass
class FleetHeadroom:
    replicas: Dict[str, Headroom]
    rate: float
    capacity: Optional[float] = None  # sum of each replica's capacity for its own traffic
    interval_80: Optional[Tuple[float, float]] = None
    headroom: Optional[float] = None
    verdict: str = ""
    needed: Optional[int] = None  # replicas this traffic needs, keeping `keep` spare
    needed_high: Optional[int] = None  # same, if capacity is at the interval's low end
    keep: float = 0.2
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "rate": self.rate, "capacity": self.capacity, "interval_80": self.interval_80,
            "headroom": self.headroom, "verdict": self.verdict, "replicas": len(self.replicas),
            "replicas_needed": self.needed, "replicas_needed_high": self.needed_high, "keep": self.keep,
            "notes": self.notes, "per_replica": {k: h.to_dict() for k, h in self.replicas.items()},
        }  # fmt: skip


def assess_fleet(per: Dict[str, Headroom], keep: float = 0.2, tight: float = 0.2) -> FleetHeadroom:
    rate = sum(h.workload.rate for h in per.values())
    f = FleetHeadroom(per, rate, keep=keep)
    caps = [h.capacity for h in per.values() if h.capacity]
    if not per:
        f.verdict = "unknown"
        return f
    if rate < 0.05:
        f.verdict = "idle"
        return f
    if len(caps) < len(per):
        # A replica with no traffic gets no estimate; it can still take the mean of the others.
        if not caps:
            f.verdict = "unknown"
            return f
    mean_cap = sum(caps) / len(caps)
    f.capacity = mean_cap * len(per)
    ivs = [h.interval_80 for h in per.values() if h.interval_80]
    if len(ivs) == len(caps):
        lo, hi = sum(i[0] for i in ivs) / len(ivs), sum(i[1] for i in ivs) / len(ivs)
        f.interval_80 = (lo * len(per), hi * len(per))  # one calibration: replica errors move together
    f.headroom = 1 - rate / f.capacity
    low = f.interval_80[0] if f.interval_80 else f.capacity
    f.verdict = "over" if rate > f.capacity else "tight" if rate > (1 - tight) * low else "ok"
    f.needed = max(1, math.ceil(rate / (mean_cap * (1 - keep))))
    if f.interval_80:
        f.needed_high = max(1, math.ceil(rate / (f.interval_80[0] / len(per) * (1 - keep))))
    hot = sorted(k for k, h in per.items() if h.verdict in ("over", "tight"))
    if hot and f.verdict == "ok":
        f.notes.append(
            f"{', '.join(hot)} {'is' if len(hot) == 1 else 'are'} near capacity while the fleet is not: "
            "the load is unevenly spread (router, session affinity, or one slow replica)"
        )
    rates = [h.workload.rate for h in per.values()]
    if len(rates) > 1 and max(rates) > 0 and min(rates) < 0.5 * max(rates) and not hot:
        f.notes.append(f"traffic is uneven: {min(rates):.2f} to {max(rates):.2f} req/s per replica")
    return f


def fleet_headroom(prom: str, selector: str, by: str, window_s: float, step: float, capacity, slo_ttft: float,
                   slo_tpot: float, keep: float = 0.2, now: Optional[float] = None,
                   fetch: Optional[Callable[[str], dict]] = None) -> FleetHeadroom:  # fmt: skip
    import time

    end = time.time() if now is None else now
    series = query_range(prom, promql_selector(selector), end - window_s, end, step, fetch or fetch_json)
    per: Dict[str, Headroom] = {}
    for rep, samples in replica_samples(series, by).items():
        w: Optional[LiveWorkload] = infer_workload(samples, slo_ttft, slo_tpot)
        if w is None:  # no finished request in the window: an idle replica, still capacity
            idle = LiveWorkload(window_s, 0.0, 0, 0.0, 0.0, None, None, None, None, None)
            per[rep] = Headroom(idle, verdict="idle", slo_ttft=slo_ttft, slo_tpot=slo_tpot)
        else:
            per[rep] = capacity.assess(w)
    if not series:
        raise ValueError(f"no vLLM series match {promql_selector(selector)} in the last {window_s:.0f}s")
    return assess_fleet(per, keep)


def format_fleet(f: FleetHeadroom) -> str:
    lines = [f"kvscope headroom · fleet of {len(f.replicas)} replicas"]
    for k, h in f.replicas.items():
        w = h.workload
        cap = f"{h.capacity:7.2f}" if h.capacity else "    n/a"
        hr = f"{h.headroom:+5.0%}" if h.headroom is not None else "  n/a"
        lines.append(f"  {k[:28]:<28} {w.rate:6.2f} req/s  capacity {cap}  headroom {hr}  {h.verdict.upper()}")
    if f.capacity:
        iv = f" (80% interval {f.interval_80[0]:.1f}-{f.interval_80[1]:.1f})" if f.interval_80 else ""
        lines.append(f"  fleet      {f.rate:.2f} req/s of {f.capacity:.1f} sustainable{iv}")
    if f.headroom is not None:
        lines.append(f"  headroom   {f.headroom:+.0%}")
    if f.needed is not None:
        rng = (
            f" ({f.needed_high} if capacity is at the interval's low end)"
            if f.needed_high not in (None, f.needed)
            else ""
        )
        lines.append(
            f"  replicas   {f.needed} needed for this traffic with {f.keep:.0%} spare{rng}; running {len(f.replicas)}"
        )
    lines.append({
        "ok": "OK: room to grow.",
        "tight": "TIGHT: within 20% of capacity. Add a replica before the next peak.",
        "over": "OVER: more traffic than the fleet sustains under the SLOs.",
        "idle": "IDLE.",
        "unknown": "No capacity estimate (give --twin calibration files).",
    }[f.verdict])  # fmt: skip
    lines += [f"  - {n}" for n in f.notes]
    return "\n".join(lines) + "\n"


def _esc(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render_fleet(f: Optional[FleetHeadroom], up: bool) -> str:
    lines = ["# HELP kvscope_up 1 if the last Prometheus query succeeded.", "# TYPE kvscope_up gauge",
             f"kvscope_up {1 if up else 0}"]  # fmt: skip

    def g(name: str, value: Optional[float], help_: str, per: Optional[Dict[str, Optional[float]]] = None) -> None:
        if per is not None:
            vals = [(k, v) for k, v in per.items() if v is not None]
            if vals:
                lines.extend([f"# HELP {name} {help_}", f"# TYPE {name} gauge"])
                lines.extend(f'{name}{{replica="{_esc(k)}"}} {v:.6g}' for k, v in vals)
            return
        if value is not None:
            lines.extend([f"# HELP {name} {help_}", f"# TYPE {name} gauge", f"{name} {value:.6g}"])

    if f is not None:
        g("kvscope_fleet_replicas", float(len(f.replicas)), "Replicas with vLLM series in the window.")
        g("kvscope_fleet_request_rate", f.rate, "Arrivals per second, all replicas.")
        g("kvscope_fleet_capacity_req_per_s", f.capacity, "Twin: req/s the fleet sustains under the SLOs.")
        if f.interval_80:
            g("kvscope_fleet_capacity_low_req_per_s", f.interval_80[0], "Low end of the capacity's 80% interval.")
        g("kvscope_fleet_headroom", f.headroom, "1 - fleet rate / fleet capacity. Alert below 0.2.")
        g("kvscope_fleet_replicas_needed", None if f.needed is None else float(f.needed),
          "Replicas this traffic needs, keeping the configured spare share. Scale on this (KEDA threshold 1).")  # fmt: skip
        g("kvscope_fleet_replicas_needed_high", None if f.needed_high is None else float(f.needed_high),
          "Replicas needed if capacity is at its interval's low end.")  # fmt: skip
        g("kvscope_replica_request_rate", None, "Arrivals per second, per replica.",
          {k: h.workload.rate for k, h in f.replicas.items()})  # fmt: skip
        g("kvscope_replica_headroom", None, "1 - rate / capacity, per replica.",
          {k: h.headroom for k, h in f.replicas.items()})  # fmt: skip
    return "\n".join(lines) + "\n"


class FleetExporter:
    """`kvscope exporter --prometheus`: one process for the whole fleet, no sidecars."""

    page = False  # the live page shows one engine; this serves /metrics and /api/state

    def __init__(self, prom: str, selector: str, by: str, capacity, window: float = 300.0, step: float = 15.0,
                 interval: float = 30.0, keep: float = 0.2):  # fmt: skip
        import threading

        self.prom, self.selector, self.by, self.capacity = prom, selector, by, capacity
        self.window, self.step, self.interval, self.keep = window, step, interval, keep
        self.fleet: Optional[FleetHeadroom] = None
        self.up = False
        self.error = ""
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def poll_once(self, fetch: Optional[Callable[[str], dict]] = None) -> None:
        try:
            f = fleet_headroom(self.prom, self.selector, self.by, self.window, self.step, self.capacity,
                               self.capacity.slo_ttft, self.capacity.slo_tpot, keep=self.keep, fetch=fetch)  # fmt: skip
            with self.lock:
                self.fleet, self.up, self.error = f, True, ""
        except Exception as exc:  # keep serving; kvscope_up says the query failed
            with self.lock:
                self.up, self.error = False, str(exc)

    def run(self) -> None:
        while not self.stop.is_set():
            self.poll_once()
            self.stop.wait(self.interval)

    def text(self) -> str:
        with self.lock:
            return render_fleet(self.fleet, self.up)

    def state(self) -> dict:
        with self.lock:
            return {"prometheus": self.prom, "up": self.up, "error": self.error,
                    "fleet": self.fleet.to_dict() if self.fleet is not None else None}  # fmt: skip
