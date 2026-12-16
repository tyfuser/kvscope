"""`kvscope twin check`: score the twin against `vllm bench serve` runs you already have.

Most teams have a folder of `vllm bench serve --save-result --save-detailed` JSON files. Each
holds every request's arrival time, prompt and output length, TTFT and inter-token latencies.
For each file this replays exactly those requests in the twin (same arrival gaps, same
lengths) and compares, against your SLOs:
- the share of requests that met both SLOs, measured and simulated;
- p50 and p90 TTFT and TPOT, measured and simulated.
A file saved without --save-detailed has only summary statistics. It is still checked, on
median and mean TTFT and TPOT: the twin runs the same number of requests at the same rate and
burstiness, with every prompt and output at the run's mean length.
With runs at several rates it also brackets the measured capacity (the highest rate that met
the target and the lowest that missed it) and puts the twin's capacity next to it.
No GPU time: it reuses runs you already paid for.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from kvscope.tune import TraceRow, Workload


@dataclass
class BenchRun:
    path: str
    rate: float  # offered request rate (req/s)
    rows: List[TraceRow]  # successful and failed requests, in arrival order
    ttft: List[Optional[float]]  # s; None for a failed request
    tpot: List[Optional[float]]  # s; mean inter-token gap per request
    model: str = ""
    max_concurrency: Optional[int] = None
    summary: Optional[Dict[str, float]] = None  # set when the file has no per-request data
    input_len: int = 0  # summary runs: mean lengths, request count, burstiness
    output_len: int = 0
    n_requests: int = 0
    burstiness: float = 1.0

    @property
    def n(self) -> int:
        return len(self.rows) if self.summary is None else self.n_requests


def _pct(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))] if s else float("nan")


def load_bench(path: str) -> BenchRun:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if "ttfts" not in d or "start_times" not in d:
        return _summary_run(path, d)
    n = len(d["ttfts"])
    errs = d.get("errors") or [""] * n
    outs = d.get("output_lens") or [0] * n
    itls = d.get("itls") or [[] for _ in range(n)]
    t0 = min(d["start_times"])
    rows, ttft, tpot = [], [], []
    order = sorted(range(n), key=lambda i: d["start_times"][i])
    for i in order:
        ok = not errs[i] and d["ttfts"][i] is not None and d["ttfts"][i] > 0
        rows.append(TraceRow(d["start_times"][i] - t0, max(1, int(d["input_lens"][i])), max(1, int(outs[i] or 1))))
        ttft.append(float(d["ttfts"][i]) if ok else None)
        gaps = itls[i] or []
        tpot.append(sum(gaps) / len(gaps) if ok and gaps else (0.0 if ok else None))
    rate = d.get("request_rate")
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = math.inf
    if not math.isfinite(rate) or rate <= 0:
        span = rows[-1].t - rows[0].t
        rate = (len(rows) - 1) / span if span > 0 else 0.0
    return BenchRun(path, rate, rows, ttft, tpot, str(d.get("model_id", "")), d.get("max_concurrency"))


def _rate(d: dict) -> float:
    try:
        return float(d.get("request_rate"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.inf


def _summary_run(path: str, d: dict) -> BenchRun:
    need = ("completed", "total_input_tokens", "total_output_tokens", "median_ttft_ms", "median_tpot_ms")
    if any(d.get(k) is None for k in need):
        raise ValueError(f"{path}: not a `vllm bench serve --save-result` file (no per-request data, no summary)")
    done = int(d["completed"])
    rate = _rate(d)
    if done < 2:
        raise ValueError(f"{path}: fewer than 2 completed requests")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(
            f"{path}: sent every request at once (--request-rate inf) and kept no per-request data, so "
            "its arrivals are unknown; rerun with a --request-rate, or with --save-detailed"
        )
    summary = {
        "ttft_p50": d["median_ttft_ms"] / 1000, "ttft_mean": (d.get("mean_ttft_ms") or math.nan) / 1000,
        "tpot_p50": d["median_tpot_ms"] / 1000, "tpot_mean": (d.get("mean_tpot_ms") or math.nan) / 1000,
        "attainment": math.nan, "failed": float(d.get("failed") or 0),
    }  # fmt: skip
    return BenchRun(
        path, rate, [], [], [], str(d.get("model_id", "")), d.get("max_concurrency"), summary,
        input_len=max(1, round(d["total_input_tokens"] / done)), output_len=max(1, round(d["total_output_tokens"] / done)),
        n_requests=done + int(d.get("failed") or 0), burstiness=float(d.get("burstiness") or 1.0),
    )  # fmt: skip


def bench_workload(run: BenchRun) -> Workload:
    """A Workload that replays this run's arrivals and lengths (summary runs: its mean lengths)."""
    if run.summary is not None:
        return Workload(run.input_len, run.output_len, "fixed", burstiness=run.burstiness)
    w = Workload()
    w.trace = list(run.rows)
    span = run.rows[-1].t - run.rows[0].t
    w.trace_rate = (len(run.rows) - 1) / span if span > 0 else run.rate
    w.trace_name = Path(run.path).name
    w.input_len = int(statistics.mean(r.n_in for r in run.rows))
    w.output_len = int(statistics.mean(r.n_out for r in run.rows))
    return w


@dataclass
class RunCheck:
    path: str
    rate: float
    n: int
    measured: Dict[str, float]  # attainment, ttft_p50, ttft_p90, tpot_p50, tpot_p90
    twin: Dict[str, float]
    notes: List[str] = field(default_factory=list)

    @property
    def summary_only(self) -> bool:
        return math.isnan(self.measured["attainment"])

    @property
    def agree(self) -> Optional[bool]:
        if not self.twin or self.summary_only:
            return None
        return (self.measured["attainment"] >= self.target) == (self.twin["attainment"] >= self.target)

    target: float = 0.9


def measured_stats(run: BenchRun, slo_ttft: float, slo_tpot: float) -> Dict[str, float]:
    good = [i for i, t in enumerate(run.ttft) if t is not None]
    met = sum(1 for i in good if run.ttft[i] <= slo_ttft and (run.tpot[i] or 0.0) <= slo_tpot)  # type: ignore[operator]
    tt = [run.ttft[i] for i in good]
    tp = [run.tpot[i] for i in good if run.rows[i].n_out > 1]
    return {
        "attainment": met / len(run.rows) if run.rows else 0.0,
        "ttft_p50": _pct(tt, 0.5), "ttft_p90": _pct(tt, 0.9),  # type: ignore[arg-type]
        "tpot_p50": _pct(tp, 0.5), "tpot_p90": _pct(tp, 0.9),  # type: ignore[arg-type]
        "failed": float(len(run.rows) - len(good)),
    }  # fmt: skip


def check_runs(models, spec, runs: Sequence[BenchRun], slo_ttft: float, slo_tpot: float, target: float = 0.9,
               seeds: Sequence[int] = (0, 1, 2)) -> Tuple[List[RunCheck], Optional[Tuple[float, float]], List[float]]:  # fmt: skip
    """Per-run comparison; the measured capacity bracket (or None); the twin's capacity per model."""
    from kvscope.twin import predict_capacity, simulate

    out: List[RunCheck] = []
    for run in sorted(runs, key=lambda r: r.rate):
        m = dict(run.summary) if run.summary is not None else measured_stats(run, slo_ttft, slo_tpot)
        c = RunCheck(run.path, run.rate, run.n, m, {}, target=target)
        if run.max_concurrency:
            c.notes.append(f"closed loop (--max-concurrency {run.max_concurrency}): the twin replays it open loop")
        if models:
            w = bench_workload(run)
            rate = run.rate if run.summary is not None else w.trace_rate
            sims = [simulate(md, spec, w, rate, slo_ttft, slo_tpot, run.n, s) for md in models for s in seeds]
            c.twin = {
                "attainment": statistics.mean(r.attainment for r in sims),
                "ttft_p50": statistics.median(r.ttft_p50 for r in sims),
                "ttft_p90": statistics.median(r.ttft_p90 for r in sims),
                "tpot_p50": statistics.median(r.tpot_p50 for r in sims),
                "tpot_p90": statistics.median(r.tpot_p90 for r in sims),
                "ttft_mean": statistics.median(r.ttft_mean for r in sims),
                "tpot_mean": statistics.median(r.tpot_mean for r in sims),
            }
        out.append(c)
    passed = [c.rate for c in out if c.measured["attainment"] >= target]
    failed = [c.rate for c in out if c.measured["attainment"] < target and c.rate > max(passed, default=0.0)]
    bracket = (max(passed), min(failed)) if passed and failed else None
    caps: List[float] = []
    if models and runs:
        base = bench_workload(min(runs, key=lambda r: r.rate))
        caps = sorted(predict_capacity(md, spec, base, slo_ttft, slo_tpot, target=target) for md in models)
    return out, bracket, caps


def format_checks(checks: Sequence[RunCheck], bracket, caps: Sequence[float], slo_ttft: float, slo_tpot: float) -> str:
    def ms(x: float) -> str:
        return "   n/a" if x is None or math.isnan(x) else f"{x * 1000:6.0f}"

    lines = [f"kvscope twin check · SLO TTFT <= {slo_ttft:g}s, TPOT <= {slo_tpot * 1000:g}ms · measured / twin"]
    full = [c for c in checks if not c.summary_only]
    if full:
        lines.append("   req/s     n   SLOs met          TTFT p90 ms     TPOT p90 ms   file")
    for c in full:
        m, t = c.measured, c.twin
        tw = f"{t['attainment']:4.0%}" if t else " n/a"
        lines.append(
            f"  {c.rate:6.2f} {c.n:5d}   {m['attainment']:4.0%} / {tw}     {ms(m['ttft_p90'])} / {ms(t.get('ttft_p90'))}"
            f"   {ms(m['tpot_p90'])} / {ms(t.get('tpot_p90'))}   {Path(c.path).name}"
            + ("" if c.agree is not False else "   <- twin disagrees on pass/fail")
        )
        lines += [f"           - {n}" for n in c.notes]
    summ = [c for c in checks if c.summary_only]
    if summ:
        lines.append("  saved without --save-detailed: medians, measured / twin")
        lines.append("   req/s     n   TTFT p50 ms     TPOT p50 ms   file")
        for c in summ:
            m, t = c.measured, c.twin
            lines.append(f"  {c.rate:6.2f} {c.n:5d}   {ms(m['ttft_p50'])} / {ms(t.get('ttft_p50'))}"
                         f"   {ms(m['tpot_p50'])} / {ms(t.get('tpot_p50'))}   {Path(c.path).name}")  # fmt: skip
            lines += [f"           - {n}" for n in c.notes]
        lines.append("  (the twin ran each at its rate with every request at the mean lengths; save with "
                     "--save-detailed to compare SLO attainment and p90s)")  # fmt: skip
    if bracket:
        mid = (bracket[0] + bracket[1]) / 2
        lines.append(f"  measured capacity: between {bracket[0]:.2f} and {bracket[1]:.2f} req/s (midpoint {mid:.2f})")
        if caps:
            cap = caps[len(caps) // 2]
            rng = f" (range {caps[0]:.2f}-{caps[-1]:.2f})" if len(caps) > 1 else ""
            lines.append(f"  twin capacity:     {cap:.2f} req/s{rng}, {cap / mid - 1:+.0%} against the midpoint")
    elif caps:
        lines.append(f"  twin capacity at these SLOs: {caps[len(caps) // 2]:.2f} req/s. To check it, add runs "
                     "with --save-detailed just below and just above that rate.")  # fmt: skip
    agree = [c.agree for c in checks if c.agree is not None]
    if agree:
        lines.append(f"  pass/fail agreement: {sum(agree)} of {len(agree)} runs")
    return "\n".join(lines) + "\n"
