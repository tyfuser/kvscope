"""Zero-dependency ANSI terminal dashboard for kvtop."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from kvtop.scraper import KVMetricsSnapshot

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


def _block_heatmap(kv_usage: float, prefix_hit: Optional[float], total_blocks: int = 64) -> str:
    """Render a 64-block ASCII KV-cache page table heatmap."""
    used = int(round(max(0.0, min(1.0, kv_usage)) * total_blocks))
    hit_ratio = prefix_hit if prefix_hit is not None else 0.0
    shared = int(round(used * hit_ratio * 0.7))
    fragmented = max(0, int(round(used * (1.0 - hit_ratio) * 0.25))) if kv_usage > 0.6 else 0
    active = max(0, used - shared - fragmented)
    free = max(0, total_blocks - shared - active - fragmented)
    # Interleave lightly for realistic page-table feel
    return ("█" * shared) + ("▓" * active) + ("▒" * fragmented) + ("░" * free)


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
    """Render a full-frame ANSI terminal dashboard for kvtop."""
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
        GREEN if (hit_val is not None and hit_val >= 0.70)
        else (YELLOW if (hit_val is not None and hit_val >= 0.35) else RED)
    )

    kv_pct = snapshot.kv_cache_usage * 100.0
    hit_str = f"{hit_val * 100.0:5.1f}%" if hit_val is not None else "  N/A "
    hit_bar = _bar(hit_val or 0.0, width=28, color_code=hit_color, reset=RST)
    kv_bar = _bar(snapshot.kv_cache_usage, width=28, color_code=kv_color, reset=RST)
    spark = _sparkline([h.kv_cache_usage for h in history] + [snapshot.kv_cache_usage], width=24)
    heatmap = _block_heatmap(snapshot.kv_cache_usage, hit_val, total_blocks=64)
    eta_str = _format_eta(snapshot.oom_eta_seconds)
    eta_color = RED if (snapshot.oom_eta_seconds is not None and snapshot.oom_eta_seconds <= 30) else GREEN

    has_block_telemetry = any(
        k.endswith("_blocks_shared") or k.endswith("_blocks_active")
        for k in snapshot.raw_metrics
    )
    heatmap_label = (
        "Physical KV Block Map (64-block sample)"
        if has_block_telemetry
        else "KV Block Map (64-block view, estimated from utilization)"
    )

    lines: List[str] = [
        f"{BOLD}{CYAN}kvtop{RST} — nvtop for LLM KV-Cache & Prefix Stability  "
        f"{DIM}[engine: {snapshot.engine} | target: {target}]{RST}",
        f"{DIM}{'=' * 78}{RST}",
        f"  Status : {status_color}{BOLD}[{snapshot.status}]{RST}"
        + (f"  {DIM}{snapshot.phase_label}{RST}" if snapshot.phase_label else ""),
        "",
        f"  KV-Cache Usage  : [{kv_bar}] {kv_color}{BOLD}{kv_pct:5.1f}%{RST}   Trend: {CYAN}{spark}{RST}",
        f"  Prefix Hit Rate : [{hit_bar}] {hit_color}{BOLD}{hit_str}{RST}",
        "",
        f"  Requests Running: {BOLD}{snapshot.requests_running:<6}{RST}"
        f"Waiting Queue: {YELLOW if snapshot.requests_waiting else GREEN}{BOLD}{snapshot.requests_waiting:<6}{RST}"
        f"Preemptions: {RED if snapshot.preemptions_per_sec > 0 else GREEN}{BOLD}{int(snapshot.preemptions_total)} ({snapshot.preemptions_per_sec:.2f}/s){RST}",
        f"  OOM ETA         : {eta_color}{BOLD}{eta_str}{RST}",
        "",
        f"  {BOLD}{heatmap_label}{RST} "
        f"{DIM}[█ shared  ▓ active  ▒ frag  ░ free]{RST}",
        f"  {kv_color}{heatmap[:32]}{RST}",
        f"  {kv_color}{heatmap[32:]}{RST}",
    ]

    if culprits:
        lines.append("")
        lines.append(f"  {BOLD}Top Silent Prefix-Busting Culprits (prefix-xray):{RST}")
        for c in culprits[:3]:
            lines.append(
                f"    {RED}•{RST} {BOLD}{c['culprit']}{RST} "
                f"(tok #{c['offset_tok']}, {RED}{c['hit_drop']} hit rate{RST}): {c['detail']}"
            )

    lines.append(f"{DIM}{'=' * 78}{RST}")
    return "\n".join(lines) + "\n"
