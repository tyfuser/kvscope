"""Agent sessions and the surge-recovery test: does the server come back after a burst?

Agent traffic is sessions, not independent requests. A session sends a turn, waits for the
answer, idles (a tool runs), then sends the next turn: the whole context so far plus a new
tool result. With prefix caching each turn re-uses the previous turn's KV, so a turn costs
only its new tokens, as long as the session's blocks are still cached.

That makes agent serving metastable (Lu et al., "When Cache Pressure Becomes a Trap",
arXiv 2611.02543; "Bursts That Outlast Themselves", arXiv 2611.13412): a short surge
evicts sessions' prefixes, every evicted session's next turn recomputes its whole context,
which keeps the cache full, which evicts more. The server can stay degraded after load
returns to a rate it handled fine before the surge. A Poisson load test never shows this.

`run_surge_test` runs three phases at session arrival rates base -> base x surge -> base and
compares the end of the last phase with the first. Verdict:

- recovered: SLO attainment and prefix cache hit rate came back (and when);
- trapped:   at the same load as before the surge, attainment or hit rate stayed down.

Prompts are synthetic words: one system prompt shared by all sessions, then per session a
unique id and its turns. Each answer is replaced in the context by synthetic text of the
same length (the reused prefix is the previous prompt, as with a harness that rewrites
assistant turns).
"""

from __future__ import annotations

import math
import random
import statistics
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from kvscope.scraper import _extract_vllm_prefix_counters, fetch_metrics_text, parse_prometheus_text
from kvscope.tune import _WORDS, RequestResult, _Client, fetch_model, percentile, stream_completion


@dataclass
class SessionSpec:
    system_len: int = 2000  # tokens shared by every session (system prompt, tool definitions)
    turn_len: int = 400  # new tokens a turn adds (user message or tool result)
    output_len: int = 200  # tokens the model writes per turn
    turns: float = 8.0  # mean turns per session (geometric)
    think: float = 2.0  # mean seconds between an answer and the next turn (tool time; exponential)
    max_context: int = 32000  # a session ends once its context would pass this

    def describe(self) -> str:
        return (f"sessions of ~{self.turns:g} turns: {self.system_len}-token shared prefix, +{self.turn_len} "
                f"tokens/turn, {self.output_len} out, {self.think:g}s between turns")  # fmt: skip


@dataclass
class Phase:
    name: str
    session_rate: float  # new sessions per second
    duration: float


@dataclass
class Turn:
    t: float  # send time, seconds from the start of the test
    phase: str
    session: int
    index: int
    context: int  # prompt tokens
    ok: bool
    ttft: float
    tpot: float


@dataclass
class Sample:
    t: float
    hits: Optional[float]
    queries: Optional[float]
    kv: Optional[float]
    running: Optional[float]
    waiting: Optional[float]


@dataclass
class Window:
    """Stats of the turns sent in [t0, t1) and of the server over that span."""

    t0: float
    t1: float
    turns: int
    turns_per_s: float
    attainment: Optional[float]
    ttft_p50: Optional[float]
    ttft_p90: Optional[float]
    hit_rate: Optional[float]
    kv_usage: Optional[float]
    waiting: Optional[float]


@dataclass
class SurgeReport:
    target: str
    model: str
    spec: Dict[str, object]
    phases: List[Dict[str, object]]
    slo_ttft: float
    slo_tpot: float
    before: Optional[Window] = None
    surge: Optional[Window] = None
    after: Optional[Window] = None  # last half of the recovery phase
    timeline: List[Window] = field(default_factory=list)  # 10 s windows over the whole test
    verdict: str = ""  # recovered | trapped | inconclusive
    recovered_after: Optional[float] = None  # seconds after the surge ended
    reasons: List[str] = field(default_factory=list)
    control: Optional["SurgeReport"] = None  # the same schedule without the surge

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        return d


def judge_with_control(report: SurgeReport, control: SurgeReport) -> None:
    """A trap is a degradation the surge caused: the control, same schedule without the surge, must hold up.

    Without a control a slow overload looks like a trap: sessions pile up in the cache for
    minutes before the steady rate's real cost shows, so a rate that passes the first two
    minutes can fail later whether or not a surge came (seen on vLLM; agent-trap-results.md).
    """
    report.control = control
    if control.verdict == "inconclusive" or report.verdict == "inconclusive":
        if report.verdict != "inconclusive":
            report.verdict = "inconclusive"
            report.reasons = ["control run: " + "; ".join(control.reasons)]
        return
    if control.verdict == "trapped":
        report.verdict = "overloaded"
        report.reasons = [
            "the control run without a surge degraded too: " + "; ".join(control.reasons[:-1]),
            "this session rate is more than the server sustains once sessions build up; lower --session-rate",
        ]


def _ctr(metrics: Dict[str, float], *names: str) -> Optional[float]:
    for n in names:
        if n in metrics:
            return metrics[n]
    return None


def _sample(base_url: str, t: float) -> Sample:
    try:
        m = parse_prometheus_text(fetch_metrics_text(base_url.rstrip("/") + "/metrics", timeout=2.0))
    except Exception:  # a missed scrape is a gap, not a failure
        return Sample(t, None, None, None, None, None)
    pc = _extract_vllm_prefix_counters(m)
    if pc is None:
        hits = _ctr(m, "sglang:cache_hit_rate")
        queries = None
    else:
        hits, queries = pc[1], pc[2]
    kv = _ctr(m, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage")
    return Sample(t, hits, queries, kv, _ctr(m, "vllm:num_requests_running", "sglang:num_running_reqs"),
                  _ctr(m, "vllm:num_requests_waiting", "sglang:num_queue_reqs"))  # fmt: skip


def window(turns: Sequence[Turn], samples: Sequence[Sample], t0: float, t1: float, slo_ttft: float,
           slo_tpot: float) -> Window:  # fmt: skip
    ts = [x for x in turns if t0 <= x.t < t1]
    ok = [x for x in ts if x.ok]
    meets = [x.ok and x.ttft <= slo_ttft and x.tpot <= slo_tpot for x in ts]
    ss = [s for s in samples if t0 <= s.t <= t1]
    hit = None
    cnt = [s for s in ss if s.hits is not None and s.queries is not None]
    if len(cnt) >= 2 and cnt[-1].queries - cnt[0].queries > 0:  # type: ignore[operator]
        hit = (cnt[-1].hits - cnt[0].hits) / (cnt[-1].queries - cnt[0].queries)  # type: ignore[operator]

    def mean(xs: List[Optional[float]]) -> Optional[float]:
        v = [x for x in xs if x is not None]
        return statistics.mean(v) if v else None

    ttfts = [x.ttft for x in ok]
    return Window(
        t0, t1, len(ts), len(ts) / max(1e-9, t1 - t0),
        sum(meets) / len(meets) if meets else None,
        percentile(ttfts, 0.5) if ttfts else None,
        percentile(ttfts, 0.9) if ttfts else None,
        hit, mean([s.kv for s in ss]), mean([s.waiting for s in ss]),
    )  # fmt: skip


def judge(report: SurgeReport, surge_end: float, slack: float = 0.15) -> None:
    """Fill in the verdict: the end of the recovery phase against the steady state before."""
    b, a = report.before, report.after
    if b is None or a is None or b.attainment is None or a.attainment is None or b.turns < 10 or a.turns < 10:
        report.verdict = "inconclusive"
        report.reasons.append("too few turns in the steady windows to compare")
        return
    if b.attainment < 0.8:
        report.verdict = "inconclusive"
        report.reasons.append(
            f"the server already missed the SLOs before the surge ({b.attainment:.0%}); lower --session-rate"
        )
        return
    down = []
    if a.attainment < b.attainment - slack:
        down.append(f"SLO attainment {b.attainment:.0%} before the surge, {a.attainment:.0%} after it")
    if b.hit_rate is not None and a.hit_rate is not None and a.hit_rate < b.hit_rate - slack:
        down.append(f"prefix cache hit rate {b.hit_rate:.0%} before, {a.hit_rate:.0%} after")
    if b.ttft_p90 and a.ttft_p90 and a.ttft_p90 > 2 * b.ttft_p90 and a.ttft_p90 > report.slo_ttft / 2:
        down.append(f"p90 TTFT {b.ttft_p90:.2f}s before, {a.ttft_p90:.2f}s after")
    if down:
        report.verdict = "trapped"
        report.reasons = down + ["same session rate as before the surge: the degradation outlasted the load"]
        return
    report.verdict = "recovered"
    for w in report.timeline:
        if w.t0 >= surge_end and w.attainment is not None and w.attainment >= b.attainment - slack:
            report.recovered_after = w.t0 - surge_end
            break


def run_surge_test(
    base_url: str,
    spec: SessionSpec,
    session_rate: float,
    surge: float = 3.0,
    durations: Sequence[float] = (120.0, 60.0, 180.0),
    slo_ttft: float = 2.0,
    slo_tpot: float = 0.1,
    model: Optional[str] = None,
    seed: int = 0,
    progress: Optional[Callable[[str], None]] = None,
    send=stream_completion,
    timeout: float = 600.0,
    window_s: float = 10.0,
) -> SurgeReport:
    say = progress or (lambda _m: None)
    model = model or fetch_model(base_url)
    client = _Client(base_url, model, send, timeout)
    phases = [
        Phase("before", session_rate, durations[0]),
        Phase("surge", session_rate * surge, durations[1]),
        Phase("after", session_rate, durations[2]),
    ]
    rng = random.Random(seed)
    system = " ".join(random.Random(12345).choice(_WORDS) for _ in range(spec.system_len))
    turns: List[Turn] = []
    samples: List[Sample] = []
    lock = threading.Lock()
    threads: List[threading.Thread] = []
    stop = threading.Event()
    start = time.perf_counter()
    now = lambda: time.perf_counter() - start  # noqa: E731
    phase_of = [phases[0].name]
    end_all = sum(p.duration for p in phases)

    def words(n: int, r: random.Random) -> str:
        return " ".join(r.choice(_WORDS) for _ in range(max(1, n)))

    def session(sid: int, n_turns: int, r: random.Random) -> None:
        ctx = f"{system} session {sid} {r.randint(0, 10**9)}"
        n_ctx = spec.system_len + 3
        for k in range(n_turns):
            if stop.is_set() or now() >= end_all:
                return
            ctx += " " + words(spec.turn_len, r)
            n_ctx += spec.turn_len
            t = now()
            res: RequestResult = client(ctx, spec.output_len)
            with lock:
                turns.append(Turn(t, phase_of[0], sid, k, n_ctx, res.ok, res.ttft, res.tpot))
            ctx += " " + words(spec.output_len, r)
            n_ctx += spec.output_len
            if n_ctx + spec.turn_len + spec.output_len > spec.max_context:
                return
            stop.wait(r.expovariate(1.0 / spec.think) if spec.think > 0 else 0.0)

    def sampler() -> None:
        while not stop.is_set():
            s = _sample(base_url, now())
            with lock:
                samples.append(s)
            stop.wait(1.0)

    threading.Thread(target=sampler, daemon=True).start()
    say(f"{spec.describe()}; {session_rate:g} sessions/s, x{surge:g} for {durations[1]:g}s")
    sid = 0
    t_phase = 0.0
    p_geo = 1.0 / max(1.0, spec.turns)
    for ph in phases:
        phase_of[0] = ph.name
        say(f"phase {ph.name}: {ph.session_rate:g} new sessions/s for {ph.duration:g}s")
        t_next = t_phase + rng.expovariate(ph.session_rate)
        while t_next < t_phase + ph.duration:
            delay = t_next - now()
            if delay > 0:
                time.sleep(delay)
            n_turns = 1
            while rng.random() > p_geo:
                n_turns += 1
            th = threading.Thread(target=session, args=(sid, n_turns, random.Random(rng.random())), daemon=True)
            th.start()
            threads.append(th)
            sid += 1
            t_next += rng.expovariate(ph.session_rate)
        t_phase += ph.duration
        while now() < t_phase:
            time.sleep(min(0.2, t_phase - now()))
        with lock:
            w = window(turns, samples, t_phase - ph.duration, t_phase, slo_ttft, slo_tpot)
        hr = "n/a" if w.hit_rate is None else f"{w.hit_rate:.0%}"
        att = "n/a" if w.attainment is None else f"{w.attainment:.0%}"
        say(f"  {w.turns} turns, attainment {att}, prefix hits {hr}")
    stop.set()
    for th in threads:
        th.join(timeout=5.0)

    rep = SurgeReport(base_url, model, asdict(spec), [asdict(p) for p in phases], slo_ttft, slo_tpot)
    b0, b1 = phases[0].duration / 3, phases[0].duration  # skip the ramp-up third
    s1 = b1 + phases[1].duration
    rep.before = window(turns, samples, b0, b1, slo_ttft, slo_tpot)
    rep.surge = window(turns, samples, b1, s1, slo_ttft, slo_tpot)
    rep.after = window(turns, samples, s1 + phases[2].duration / 2, end_all, slo_ttft, slo_tpot)
    rep.timeline = [window(turns, samples, t, t + window_s, slo_ttft, slo_tpot)
                    for t in [i * window_s for i in range(int(math.ceil(end_all / window_s)))]]  # fmt: skip
    judge(rep, s1)
    return rep


def format_surge(rep: SurgeReport) -> str:
    def row(name: str, w: Optional[Window]) -> str:
        if w is None:
            return f"  {name:22s} -"

        def f(x: Optional[float], fmt: str) -> str:
            return "n/a" if x is None else format(x, fmt)

        return (f"  {name:22s} {w.turns:6d} {f(w.attainment, '8.0%')} {f(w.ttft_p90, '9.2f')}s "
                f"{f(w.hit_rate, '8.0%')} {f(w.kv_usage, '7.0%')} {f(w.waiting, '8.1f')}")  # fmt: skip

    ph = rep.phases
    lines = [
        f"kvscope agent · surge-recovery test · {rep.model}",
        f"  SLO TTFT <= {rep.slo_ttft:g}s, TPOT <= {rep.slo_tpot * 1000:g}ms; "
        f"{ph[0]['session_rate']:g} sessions/s, x{float(ph[1]['session_rate']) / float(ph[0]['session_rate']):g} "
        f"for {ph[1]['duration']:g}s",
        f"  {'':22s} {'turns':>6s} {'SLO met':>8s} {'p90 TTFT':>10s} {'prefix':>8s} {'KV':>7s} {'waiting':>8s}",
        row("before (steady)", rep.before),
        row("surge", rep.surge),
        row("after (last half)", rep.after),
    ]
    if rep.control is not None:
        lines.insert(-3, row("control: before", rep.control.before))
        lines.append(row("control: after", rep.control.after))
        lines.append("  (control: the same schedule without the surge)")
    if rep.verdict == "trapped":
        lines.append("TRAPPED: the server did not recover after the surge.")
        lines += [f"  - {r}" for r in rep.reasons]
        lines.append(
            "  More KV memory, CPU KV offload, or admitting fewer sessions at once raise the load it recovers from;"
        )
        lines.append("  a cap on resident sessions (admission control) prevents the trap.")
    elif rep.verdict == "overloaded":
        lines.append("OVERLOADED, not trapped: the steady rate alone degrades the server.")
        lines += [f"  - {r}" for r in rep.reasons]
    elif rep.verdict == "recovered":
        when = "" if rep.recovered_after is None else f" within {rep.recovered_after:.0f}s of the surge's end"
        lines.append(f"RECOVERED{when}: the surge did not outlast itself at this load.")
    else:
        lines.append("INCONCLUSIVE: " + "; ".join(rep.reasons))
    return "\n".join(lines) + "\n"
