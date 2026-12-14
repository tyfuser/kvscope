"""Zero-dependency ANSI terminal dashboard for kvscope."""

from __future__ import annotations

import textwrap
from typing import Dict, List, Optional, Sequence

from kvscope.scraper import RATE_WINDOW_S, KVMetricsSnapshot

_SPARK_CHARS = "▁▂▃▄▅▆▇█"
MIN_WIDTH, MAX_WIDTH = 60, 110


def _bar(ratio: float, width: int, color_code: str = "", reset: str = "") -> str:
    clamped = max(0.0, min(1.0, ratio))
    filled = int(round(clamped * width))
    return f"{color_code}{'█' * filled}{reset}{'░' * (width - filled)}"


def _sparkline(values: Sequence[float], width: int) -> str:
    tail = list(values[-width:])
    return "".join(_SPARK_CHARS[int(round(max(0.0, min(1.0, v)) * (len(_SPARK_CHARS) - 1)))] for v in tail)


def _fmt_seconds(value: float) -> str:
    if value < 1.0:
        return f"{value * 1000.0:.0f} ms"
    if value < 120.0:
        return f"{value:.1f} s"
    return f"{value / 60.0:.1f} min"


# (kv_tiers key, label, formatter) in display order.
_TIER_ROWS = (
    ("external_prefix_hit_rate", "External KV tier hit rate", lambda v: f"{v * 100.0:.1f}%"),
    ("host_tier_usage", "Host-memory tier usage", lambda v: f"{v * 100.0:.1f}%"),
    ("kv_transfer_gb_s", "PD KV transfer speed", lambda v: f"{v:.2f} GB/s"),
    ("kv_transfer_latency_ms", "PD KV transfer latency", lambda v: f"{v:.1f} ms"),
    ("block_lifetime_s", "Avg block lifetime", _fmt_seconds),
    ("block_idle_before_evict_s", "Avg idle before eviction", _fmt_seconds),
    ("block_reuse_gap_s", "Avg block reuse gap", _fmt_seconds),
    ("spec_acceptance", "Spec decode acceptance", lambda v: f"{v * 100.0:.1f}%"),
    ("spec_tokens_per_step", "Spec decode tokens/step", lambda v: f"{v:.2f}"),
)

STATUS_TEXT = {
    "IDLE": "IDLE",
    "HEALTHY": "HEALTHY",
    "QUEUEING": "QUEUEING",
    "PREEMPTING": "PREEMPTING",
}


def render_dashboard(
    snapshot: KVMetricsSnapshot,
    history: Sequence[KVMetricsSnapshot],
    target: str = "demo",
    color: bool = True,
    width: int = 80,
    footer: Optional[str] = None,
    banner: Optional[str] = None,
) -> str:
    """Render one dashboard frame, `width` columns wide."""
    width = max(MIN_WIDTH, min(MAX_WIDTH, width))
    RST = "\033[0m" if color else ""
    BOLD = "\033[1m" if color else ""
    DIM = "\033[2m" if color else ""
    CYAN = "\033[36m" if color else ""
    GREEN = "\033[32m" if color else ""
    YELLOW = "\033[33m" if color else ""
    RED = "\033[31m" if color else ""
    REV = "\033[7m" if color else ""

    def usage_color(u: float) -> str:
        return GREEN if u < 0.75 else (YELLOW if u < 0.90 else RED)

    status_color = {"IDLE": DIM, "HEALTHY": GREEN, "QUEUEING": YELLOW, "PREEMPTING": RED}.get(snapshot.status, CYAN)
    label_w = 12
    bar_w = max(10, width - label_w - 22)

    # Header: name, engine and target on the left, status badge on the right.
    left = f"{BOLD}{CYAN}kvscope{RST} {DIM}{snapshot.engine} · {target}{RST}"
    left_plain = f"kvscope {snapshot.engine} · {target}"
    badge = f" {STATUS_TEXT.get(snapshot.status, snapshot.status)} "
    pad = max(1, width - len(left_plain) - len(badge))
    lines: List[str] = [f"{left}{' ' * pad}{status_color}{REV}{BOLD}{badge}{RST}"]
    if banner:
        lines.append(f"{YELLOW}{banner}{RST}")
    if snapshot.phase_label:
        lines.append(f"{DIM}demo: {snapshot.phase_label}{RST}")
    lines.append(f"{DIM}{'─' * width}{RST}")

    kv = snapshot.kv_cache_usage
    kv_label = "KV cache" if not snapshot.per_engine else "KV (max)"
    spark_w = max(6, min(16, width - label_w - bar_w - 10))
    spark = _sparkline([h.kv_cache_usage for h in history] + [kv], spark_w)
    lines.append(
        f"{kv_label:<{label_w}}{_bar(kv, bar_w, usage_color(kv), RST)} {usage_color(kv)}{BOLD}{kv * 100:5.1f}%{RST} "
        f"{DIM}{spark}{RST}"
    )

    hit = snapshot.prefix_cache_hit_rate
    if hit is None:
        lines.append(f"{'Prefix hit':<{label_w}}{DIM}{'░' * bar_w}   n/a{RST}")
    else:
        hc = GREEN if hit >= 0.7 else (YELLOW if hit >= 0.35 else RED)
        lines.append(f"{'Prefix hit':<{label_w}}{_bar(hit, bar_w, hc, RST)} {hc}{BOLD}{hit * 100:5.1f}%{RST}")

    pc = RED if snapshot.preemptions_per_sec > 0 else GREEN
    wc = YELLOW if snapshot.requests_waiting else GREEN
    lines.append(
        f"{'Requests':<{label_w}}running {BOLD}{snapshot.requests_running}{RST}  "
        f"waiting {wc}{BOLD}{snapshot.requests_waiting}{RST}  "
        f"preempted {pc}{BOLD}{int(snapshot.preemptions_total)}{RST} "
        f"{DIM}({snapshot.preemptions_per_sec:.1f}/s over {RATE_WINDOW_S:.0f}s){RST}"
    )

    if snapshot.per_engine:
        lines.append("")
        lines.append(f"{BOLD}Engines{RST} {DIM}({len(snapshot.per_engine)} replicas){RST}")
        ebar = max(10, bar_w - 4)
        for row in snapshot.per_engine:
            u = float(row["kv_cache_usage"])  # type: ignore[arg-type]
            lines.append(
                f"  {str(row['engine']):<{label_w - 2}}{_bar(u, ebar, usage_color(u), RST)} "
                f"{usage_color(u)}{u * 100:5.1f}%{RST}  {DIM}run{RST} {int(row['running']):<3} "  # type: ignore[call-overload]
                f"{DIM}wait{RST} {int(row['waiting'])}"  # type: ignore[call-overload]
            )

    tier_rows = [(label, fmt(snapshot.kv_tiers[key])) for key, label, fmt in _TIER_ROWS if key in snapshot.kv_tiers]
    if tier_rows:
        lines.append("")
        lines.append(f"{BOLD}KV lifecycle, tiers & transfer{RST}")
        for label, value in tier_rows:
            lines.append(f"  {label:<28}{BOLD}{value}{RST}")

    hints: Sequence[Dict[str, str]] = snapshot.hints
    lines.append("")
    lines.append(f"{BOLD}Diagnosis{RST}")
    if not hints:
        calm = "Nothing to fix: no preemptions, no queue." if snapshot.status != "IDLE" else "Server is idle."
        lines.append(f"  {GREEN}●{RST} {calm}")
    for h in hints:
        dot = {"bad": RED, "warn": YELLOW}.get(h.get("level", ""), CYAN)
        wrapped = textwrap.wrap(h["text"], width=width - 4) or [""]
        lines.append(f"  {dot}●{RST} {wrapped[0]}")
        lines.extend(f"    {w}" for w in wrapped[1:])

    if footer:
        lines.append(f"{DIM}{'─' * width}{RST}")
        lines.append(f"{DIM}{footer}{RST}")
    return "\n".join(lines) + "\n"
