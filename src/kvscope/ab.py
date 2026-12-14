"""`kvscope ab`: is server B better than server A? Start each, measure each, say whether the difference is real.

For a vLLM upgrade, a quantized model, a flag, a GPU. Each side is started from its own
command and measured with `tune` (same workload, SLOs and seeds). Sides alternate A B B A
on one GPU, so a slow drift (thermals, a neighbour) does not favour one side, or run at
the same time on separate GPUs with --parallel. A difference is called only when it is
larger than the run-to-run spread seen in the repeats (and at least the noise floor).
"""

from __future__ import annotations

import dataclasses
import statistics
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from kvscope.autotune import LaunchError, ServerProcess, detect_engine, prepare_command
from kvscope.tune import TuneConfig, TuneReport, Workload, run_tune

Measure = Callable[[str, int], TuneReport]  # (url, repeat index) -> report

NOISE_FLOOR = 0.05  # below this two runs of one server differ anyway (7B, A800: 3-10% across seeds)
ONE_RUN_SPREAD = 0.10  # assumed spread when a side has a single run


@dataclass
class Side:
    name: str
    command: List[str]
    reports: List[Dict[str, object]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def rates(self) -> List[float]:
        return [float(r.get("max_sustainable_rate") or 0.0) for r in self.reports]  # type: ignore[arg-type]

    def metric(self, key: str) -> Optional[float]:
        vals = [float(r[key]) for r in self.reports if r.get(key)]  # type: ignore[arg-type]
        return statistics.mean(vals) if vals else None


@dataclass
class AbResult:
    a: Side
    b: Side
    change: Optional[float] = None  # mean B / mean A - 1
    threshold: float = NOISE_FLOOR
    verdict: str = ""  # b_better | a_better | no_difference | failed
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return dataclasses.asdict(self)


def spread(xs: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or statistics.mean(xs) <= 0:
        return None
    return (max(xs) - min(xs)) / statistics.mean(xs)


def decide(a: Sequence[float], b: Sequence[float], floor: float = NOISE_FLOOR) -> AbResult:
    res = AbResult(Side("A", []), Side("B", []))
    if not a or not b or statistics.mean(a) <= 0:
        res.verdict = "failed"
        res.reasons.append("a side has no measurement")
        return res
    ma, mb = statistics.mean(a), statistics.mean(b)
    res.change = mb / ma - 1
    sp = [s for s in (spread(a), spread(b)) if s is not None]
    res.threshold = max([floor] + (sp if sp else [ONE_RUN_SPREAD]))
    if not sp:
        res.reasons.append(f"one run per side: assumed a run-to-run spread of {ONE_RUN_SPREAD:.0%}; use --repeats 2")
    separated_up, separated_down = min(b) > max(a), max(b) < min(a)
    if res.change > res.threshold and separated_up:
        res.verdict = "b_better"
    elif res.change < -res.threshold and separated_down:
        res.verdict = "a_better"
    else:
        res.verdict = "no_difference"
        if abs(res.change) > res.threshold:
            res.reasons.append("the means differ, but the runs of the two sides overlap")
    return res


def run_ab(cmd_a: Sequence[str], cmd_b: Sequence[str], workload: Workload, config: TuneConfig, repeats: int = 2,
           parallel: bool = False, log_dir: Path = Path("kvscope-ab"), ready_timeout: float = 900.0,
           progress: Optional[Callable[[str], None]] = None, measure: Optional[Measure] = None) -> AbResult:  # fmt: skip
    say = progress or (lambda _m: None)
    sides = {"A": Side("A", list(cmd_a)), "B": Side("B", list(cmd_b))}
    lock = threading.Lock()

    def default_measure(url: str, i: int) -> TuneReport:
        cfg = dataclasses.replace(config, seed=config.seed + i)
        return run_tune(url, workload, cfg, progress=lambda m: say("    " + m))

    measure_fn = measure or default_measure

    def one(name: str, i: int) -> None:
        side = sides[name]
        engine = detect_engine(side.command) or "vllm"
        cmd, port = prepare_command(side.command, engine)
        say(f"{name} run {i + 1}: starting the server")
        server = ServerProcess(cmd, port, log_dir / f"{name}{i + 1}.log", ready_timeout)
        try:
            server.start()
            ready = server.wait_ready()
            say(f"{name} run {i + 1}: ready in {ready:.0f}s, measuring")
            rep = measure_fn(server.url, i).to_dict()
            with lock:
                side.reports.append(rep)
            say(f"{name} run {i + 1}: {float(rep.get('max_sustainable_rate') or 0):.2f} req/s")  # type: ignore[arg-type]
        except (LaunchError, ConnectionError, OSError) as exc:
            with lock:
                side.errors.append(f"run {i + 1}: {str(exc).splitlines()[0]}")
            say(f"{name} run {i + 1} failed: {str(exc).splitlines()[0]}")
        finally:
            server.stop()

    for i in range(repeats):
        if parallel:
            ts = [threading.Thread(target=one, args=(n, i)) for n in ("A", "B")]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        else:
            for n in ("A", "B") if i % 2 == 0 else ("B", "A"):  # A B B A ...
                one(n, i)
    res = decide(sides["A"].rates, sides["B"].rates)
    res.a, res.b = sides["A"], sides["B"]
    for s in (res.a, res.b):
        res.reasons += [f"{s.name} {e}" for e in s.errors]
    return res


def format_ab(res: AbResult) -> str:
    def fmt(xs: Sequence[float]) -> str:
        return " / ".join(f"{x:.2f}" for x in xs) or "-"

    def peak(s: Side) -> str:
        v = s.metric("peak_req_per_s")
        return "-" if v is None else f"{v:.2f}"

    def bn(s: Side) -> str:
        names = {str(r.get("bottleneck") or "") for r in s.reports} - {""}
        return ", ".join(sorted(names)) or "-"

    lines = [
        "kvscope ab · same workload, SLOs and seeds on both sides",
        f"  A  {' '.join(res.a.command)}",
        f"  B  {' '.join(res.b.command)}",
        f"  {'':4s}{'sustainable req/s (each run)':>30s} {'mean':>7s} {'raw peak':>11s}  bottleneck",
    ]
    for s in (res.a, res.b):
        m = statistics.mean(s.rates) if s.rates else 0.0
        lines.append(f"  {s.name:4s}{fmt(s.rates):>30s} {m:7.2f} {peak(s):>11s}  {bn(s)}")
    if res.verdict == "failed":
        lines.append("FAILED: " + "; ".join(res.reasons))
        return "\n".join(lines) + "\n"
    ch = res.change or 0.0
    lines.append(
        {
            "b_better": f"B IS BETTER: {ch:+.0%} sustainable rate, more than the run-to-run spread (±{res.threshold:.0%}).",
            "a_better": f"B IS WORSE: {ch:+.0%} sustainable rate, more than the run-to-run spread (±{res.threshold:.0%}).",
            "no_difference": f"NO CLEAR DIFFERENCE: {ch:+.0%}, within the run-to-run spread (±{res.threshold:.0%}).",
        }[res.verdict]
    )
    lines += [f"  - {r}" for r in res.reasons]
    return "\n".join(lines) + "\n"
