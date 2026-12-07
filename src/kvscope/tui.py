"""Zero-dependency ANSI terminal dashboard for kvscope."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from kvscope.scraper import KVMetricsSnapshot

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def _bar(ratio: float, width: int = 32, color_code: str = "", reset: str = "") -> str:
    clamped = max(0.0, min(1.0, ratio))
    filled = int(round(clamped * width))
    empty = width - filled
    return f"{color_code}{'█' * filled}{reset}{'░' * empty}"


def _sparkline(values: Sequence[float], width: int = 28) -> str:
    if not values:
        return " " * width
    tail = list(values[-width:])
    chars: List[str] = []
    for v in tail:
        idx = int(round(max(0.0, min(1.0, v)) * (len(_SPARK_CHARS) - 1)))
        chars.append(_SPARK_CHARS[idx])
    return "".join(chars)


def _fmt_seconds(value: float) -> str:
    if value < 1.0:
        return f"{value * 1000.0:.0f} ms"
    if value < 120.0:
        return f"{value:.1f} s"
    return f"{value / 60.0:.1f} min"


# (kv_tiers key, label, formatter) in display order.
_TIER_ROWS = (
    ("external_prefix_hit_rate", "External KV hit (connector)", lambda v: f"{v * 100.0:5.1f}%"),
    ("host_tier_usage", "Host-memory tier usage", lambda v: f"{v * 100.0:5.1f}%"),
    ("kv_transfer_gb_s", "PD KV transfer speed", lambda v: f"{v:.2f} GB/s"),
    ("kv_transfer_latency_ms", "PD KV transfer latency", lambda v: f"{v:.1f} ms"),
    ("block_lifetime_s", "Avg block lifetime", _fmt_seconds),
    ("block_idle_before_evict_s", "Avg idle before evict", _fmt_seconds),
    ("block_reuse_gap_s", "Avg block reuse gap", _fmt_seconds),
)


def _format_eta(oom_eta: Optional[float]) -> str:
    if oom_eta is None:
        return "stable (∞)"
    if oom_eta <= 0.5:
        return "NOW (<1s!)"
    if oom_eta < 60:
        return f"{oom_eta:.1f}s"
    return f"{oom_eta / 60.0:.1f}m"


def render_dashboard(
    snapshot: KVMetricsSnapshot,
    history: Sequence[KVMetricsSnapshot],
    target: str = "demo",
    culprits: Optional[Sequence[Dict[str, object]]] = None,
    color: bool = True,
) -> str:
    """Render a full-frame ANSI terminal dashboard for kvscope."""
    RST = "\033[0m" if color else ""
    BOLD = "\033[1m" if color else ""
    DIM = "\033[2m" if color else ""
    CYAN = "\033[36m" if color else ""
    GREEN = "\033[32m" if color else ""
    YELLOW = "\033[33m" if color else ""
    RED = "\033[31m" if color else ""

    status_color = {
        "HEALTHY": GREEN,
        "ELEVATED": YELLOW,
        "PREEMPTION_STORM": RED,
        "OOM_IMMINENT": RED,
    }.get(snapshot.status, CYAN)

    kv_color = GREEN if snapshot.kv_cache_usage < 0.75 else (YELLOW if snapshot.kv_cache_usage < 0.90 else RED)
    hit_val = snapshot.prefix_cache_hit_rate
    hit_color = (
        GREEN
        if (hit_val is not None and hit_val >= 0.70)
        else (YELLOW if (hit_val is not None and hit_val >= 0.35) else RED)
    )

    kv_pct = snapshot.kv_cache_usage * 100.0
    hit_str = f"{hit_val * 100.0:5.1f}%" if hit_val is not None else "  N/A "
    hit_bar = _bar(hit_val or 0.0, width=28, color_code=hit_color, reset=RST)
    kv_bar = _bar(snapshot.kv_cache_usage, width=28, color_code=kv_color, reset=RST)
    spark = _sparkline([h.kv_cache_usage for h in history] + [snapshot.kv_cache_usage], width=24)
    eta_str = _format_eta(snapshot.oom_eta_seconds)
    eta_color = RED if (snapshot.oom_eta_seconds is not None and snapshot.oom_eta_seconds <= 30) else GREEN
    usage_label = "KV-Cache Usage  " if not snapshot.per_engine else "KV Usage (max)  "

    lines: List[str] = [
        f"{BOLD}{CYAN}kvscope{RST} — nvtop for LLM KV-Cache & Prefix Stability  "
        f"{DIM}[engine: {snapshot.engine} | target: {target}]{RST}",
        f"{DIM}{'=' * 78}{RST}",
        f"  Status : {status_color}{BOLD}[{snapshot.status}]{RST}"
        + (f"  {DIM}{snapshot.phase_label}{RST}" if snapshot.phase_label else ""),
        "",
        f"  {usage_label}: [{kv_bar}] {kv_color}{BOLD}{kv_pct:5.1f}%{RST}   Trend: {CYAN}{spark}{RST}",
        f"  Prefix Hit Rate : [{hit_bar}] {hit_color}{BOLD}{hit_str}{RST}",
        "",
        f"  Requests Running: {BOLD}{snapshot.requests_running:<6}{RST}"
        f"Waiting Queue: {YELLOW if snapshot.requests_waiting else GREEN}{BOLD}{snapshot.requests_waiting:<6}{RST}"
        f"Preemptions: {RED if snapshot.preemptions_per_sec > 0 else GREEN}{BOLD}{int(snapshot.preemptions_total)} ({snapshot.preemptions_per_sec:.2f}/s){RST}",
        f"  OOM ETA         : {eta_color}{BOLD}{eta_str}{RST}",
    ]

    if snapshot.per_engine:
        lines.append("")
        lines.append(f"  {BOLD}Per engine replica{RST} {DIM}({len(snapshot.per_engine)} replicas){RST}")
        for row in snapshot.per_engine:
            usage = float(row["kv_cache_usage"])  # type: ignore[arg-type]
            c = GREEN if usage < 0.75 else (YELLOW if usage < 0.90 else RED)
            lines.append(
                f"    {str(row['engine']):>4} [{_bar(usage, width=20, color_code=c, reset=RST)}] "
                f"{c}{usage * 100.0:5.1f}%{RST}  run {int(row['running']):<4} "  # type: ignore[call-overload]
                f"wait {int(row['waiting'])}"  # type: ignore[call-overload]
            )

    tier_rows = [(label, fmt(snapshot.kv_tiers[key])) for key, label, fmt in _TIER_ROWS if key in snapshot.kv_tiers]
    if tier_rows:
        lines.append("")
        lines.append(f"  {BOLD}KV lifecycle, tiers & transfer{RST}")
        for label, value in tier_rows:
            lines.append(f"    {label:<28}: {BOLD}{value}{RST}")

    if culprits:
        lines.append("")
        lines.append(
            f"  {BOLD}Example prefix-busting culprits (demo data; run `kvscope prefix-xray` on your prompts):{RST}"
        )
        for c in culprits[:3]:
            lines.append(
                f"    {RED}•{RST} {BOLD}{c['culprit']}{RST} "
                f"(tok #{c['offset_tok']}, {RED}{c['hit_drop']} hit rate{RST}): {c['detail']}"
            )

    lines.append(f"{DIM}{'=' * 78}{RST}")
    return "\n".join(lines) + "\n"
