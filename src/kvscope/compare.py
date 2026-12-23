"""Performance regression gate: compare two `kvscope tune --out` reports.

    kvscope compare before.json after.json          # exit 3 if capacity fell more than 15%
    kvscope tune URL --baseline before.json ...     # measure, then the same check

Max sustainable rate is the gated number. The two reports must describe the same test
(workload, SLOs, target); otherwise the comparison says so and exits 2, since a
difference in capacity would mean nothing. Run-to-run spread of one `tune` is several
percent, sometimes more: in docs/validation/abcheck, 3 of 28 same-config pairs differed by
over 10% (up to 18%) and 1 by over 15%, so the default tolerance is 15%.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

REGRESSION_EXIT = 3
_SAME = ("workload",)
_SAME_CFG = ("slo_ttft", "slo_tpot", "attainment_target")


@dataclass
class Comparison:
    before: Dict[str, object]
    after: Dict[str, object]
    tolerance: float
    mismatches: List[str] = field(default_factory=list)

    @staticmethod
    def _rate(d: Dict[str, object]) -> float:
        return float(d.get("max_sustainable_rate") or 0.0)  # type: ignore[arg-type]

    @staticmethod
    def _goodput(d: Dict[str, object]) -> float:
        return max((float(lv.get("goodput", 0.0)) for lv in d.get("sweep", [])), default=0.0)  # type: ignore[union-attr]

    @property
    def change(self) -> Optional[float]:
        b = self._rate(self.before)
        return None if b <= 0 else self._rate(self.after) / b - 1

    @property
    def comparable(self) -> bool:
        return not self.mismatches

    @property
    def regressed(self) -> bool:
        ch = self.change
        return ch is not None and ch < -self.tolerance


def compare(before: Dict[str, object], after: Dict[str, object], tolerance: float = 0.15) -> Comparison:
    c = Comparison(before, after, tolerance)
    for k in _SAME:
        if before.get(k) != after.get(k):
            c.mismatches.append(f"{k}: {before.get(k)!r} vs {after.get(k)!r}")
    bc, ac = before.get("config") or {}, after.get("config") or {}
    for k in _SAME_CFG:
        if bc.get(k) != ac.get(k):  # type: ignore[union-attr]
            c.mismatches.append(f"{k}: {bc.get(k)!r} vs {ac.get(k)!r}")  # type: ignore[union-attr]
    return c


def load(path: str) -> Dict[str, object]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if "max_sustainable_rate" not in d:
        raise ValueError(f"{path} is not a `kvscope tune --out` report")
    return d


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:+.1%}"


def format_comparison(c: Comparison) -> str:
    b, a = c.before, c.after

    def row(name: str, x: float, y: float, unit: str) -> str:
        ch = None if x <= 0 else y / x - 1
        return f"  {name:24s} {x:10.2f} {y:10.2f} {unit:6s} {_pct(ch):>8s}"

    lines = [
        f"kvscope compare · {b.get('model')} · {b.get('workload')}",
        f"  {'':24s} {'before':>10s} {'after':>10s} {'':6s} {'change':>8s}",
        row("max sustainable rate", c._rate(b), c._rate(a), "req/s"),
        row("best goodput", c._goodput(b), c._goodput(a), "req/s"),
        row(
            "raw peak (closed loop)", float(b.get("peak_req_per_s") or 0), float(a.get("peak_req_per_s") or 0), "req/s"
        ),  # type: ignore[arg-type]
    ]
    if b.get("bottleneck") != a.get("bottleneck"):
        lines.append(f"  bottleneck moved: {b.get('bottleneck')} -> {a.get('bottleneck')}")
    if b.get("server_version") != a.get("server_version"):
        lines.append(f"  server version: {b.get('server_version')} -> {a.get('server_version')}")
    if not c.comparable:
        lines.append("NOT COMPARABLE: the two runs tested different things:")
        lines += [f"  {m}" for m in c.mismatches]
    elif c.regressed:
        lines.append(f"REGRESSION: capacity fell {_pct(c.change)}, more than the {c.tolerance:.0%} tolerance")
    else:
        lines.append(f"OK: capacity changed {_pct(c.change)} (tolerance -{c.tolerance:.0%})")
    return "\n".join(lines) + "\n"


def exit_code(c: Comparison) -> int:
    if not c.comparable:
        return 2
    return REGRESSION_EXIT if c.regressed else 0
