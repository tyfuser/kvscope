"""`kvscope profile`: where one engine step's time goes, at several batch sizes.

kvscope's other tools see a step only as a whole: how long it takes. This uses vLLM's own
torch profiler (POST /start_profile, /stop_profile) to split it:
- GPU time by kind of kernel: GEMM (weights), attention (KV cache), communication, sampling,
  everything else (norms, activations, rotary, copies);
- GPU idle time inside the step, which is the CPU's share: scheduling, input preparation,
  sampling bookkeeping, kernel launch gaps.
A step that is mostly GEMM at a small batch is reading weights: weight quantization helps.
Mostly attention: it is reading the KV cache, and fp8 KV or shorter contexts help.
Mostly idle: the CPU sets the pace, not the GPU, which is why small models scale worse than
their FLOPs suggest.

The server must run with the profiler on and write traces where kvscope can read them:
    vllm serve M --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/traces",
        "torch_profiler_with_stack": false, "ignore_frontend": true}'
(with /traces on a volume shared with kvscope). Profiling slows the steps it records; the
breakdown is the point here, not the absolute step time.
"""

from __future__ import annotations

import bisect
import gzip
import json
import os
import random
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from kvscope import net as _net

CATEGORIES = ("gemm", "attention", "comm", "sampling", "other")

_RULES: Sequence[Tuple[str, "re.Pattern[str]"]] = (
    ("comm", re.compile(r"nccl|all_?reduce|all_?gather|reduce_?scatter|custom_ar|cross_device|allreduce", re.I)),
    ("attention", re.compile(r"flash|fmha|attn|attention|paged|reshape_and_cache|flashinfer|mla_|merge_attn", re.I)),
    ("gemm", re.compile(r"gemm|gemv|cutlass|cublas|xmma|matmul|splitk|wgmma|_tn_|_nt_|_nn_|scaled_mm|marlin", re.I)),
    ("sampling", re.compile(r"sampl|top_?k|top_?p|argmax|gumbel|sort|cumsum|multinomial|penalt|logprob", re.I)),
)
# vLLM 0.32 marks each engine step with a CPU annotation named after the step's work:
# execute_context_<n>(<tokens>)_generation_<n>(<tokens>). Older builds: gpu_model_runner phases.
_STEP_MARK = re.compile(r"^execute_context_|gpu_model_runner: preprocess|^execute_model", re.I)
_STEP_GEN = re.compile(r"^execute_context_(\d+)\(\d+\)_generation_(\d+)\(")
_PHASE = re.compile(r"^gpu_model_runner: (\w+)")


def classify(kernel: str) -> str:
    for cat, rx in _RULES:
        if rx.search(kernel):
            return cat
    return "other"


def load_trace(path: str) -> List[dict]:
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    d = json.loads(raw.decode("utf-8", errors="replace"))
    return d.get("traceEvents", d) if isinstance(d, dict) else d


@dataclass
class Breakdown:
    steps: int
    step_ms: float  # wall time per step, from one step's start to the next
    gpu_busy_ms: float  # union of kernel time per step
    gpu_idle_ms: float  # step_ms - gpu_busy_ms: the CPU's share
    by_cat_ms: Dict[str, float]  # kernel time per step by category (kernels can overlap: may sum past busy)
    cpu_phase_ms: Dict[str, float] = field(default_factory=dict)  # vLLM's own CPU annotations per step
    top_kernels: List[Tuple[str, float]] = field(default_factory=list)  # (name, ms per step)
    batch_seen: float = 0.0  # median decoding requests per step, from vLLM's step annotations

    @property
    def idle_share(self) -> float:
        return self.gpu_idle_ms / self.step_ms if self.step_ms > 0 else 0.0

    def share(self, cat: str) -> float:
        return self.by_cat_ms.get(cat, 0.0) / self.step_ms if self.step_ms > 0 else 0.0


def _union(intervals: List[Tuple[float, float]]) -> float:
    total, end = 0.0, -1e30
    for s, e in sorted(intervals):
        if e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total


def _decode_windows(events: Sequence[dict]) -> List[Tuple[float, float]]:
    """GPU-timeline windows of the pure-decode steps, from vLLM's per-step GPU annotations.

    Under continuous load some steps also prefill new requests; their cost belongs to prefill,
    not to the decode step being profiled. Each window runs from one step's GPU start to the
    next one's, so it includes the idle gap the CPU leaves between them.
    """
    steps = sorted(
        (float(e["ts"]), int(m.group(1)))
        for e in events
        if e.get("ph") == "X" and e.get("cat") == "gpu_user_annotation"
        for m in [_STEP_GEN.match(str(e.get("name", "")))]
        if m
    )
    gaps = [b[0] - a[0] for a, b in zip(steps, steps[1:])]
    if len(gaps) < 3:
        return []
    cap = 5 * statistics.median(gaps)  # a pause (no work queued), not a step
    return [(a[0], b[0]) for (a, b), g in zip(zip(steps, steps[1:]), gaps) if a[1] == 0 and g <= cap]


def analyze(events: Sequence[dict]) -> Optional[Breakdown]:
    """Per-step breakdown of decode: pure-decode steps when vLLM annotates them, else the span
    between the first and last step marker."""
    steps_ev = [e for e in events if e.get("ph") == "X" and e.get("cat") != "gpu_user_annotation"
                and _STEP_MARK.search(str(e.get("name", "")))]  # fmt: skip
    marks = sorted(float(e["ts"]) for e in steps_ev)
    gens = [int(m.group(2)) for m in (_STEP_GEN.match(str(e["name"])) for e in steps_ev) if m]
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not kernels:
        return None
    windows = _decode_windows(events)
    if windows:
        n = len(windows)
    elif len(marks) >= 3:
        windows, n = [(marks[0], marks[-1])], len(marks) - 1
    else:  # no annotations: one window over all kernels, steps unknown
        lo = min(float(k["ts"]) for k in kernels)
        hi = max(float(k["ts"]) + float(k.get("dur", 0)) for k in kernels)
        windows, n = [(lo, hi)], 1
    span = sum(b - a for a, b in windows)
    if span <= 0:
        return None
    ks = sorted((float(k["ts"]), float(k["ts"]) + float(k.get("dur", 0)), str(k.get("name", ""))) for k in kernels)
    starts = [k[0] for k in ks]
    longest = max((e - s for s, e, _ in ks), default=0.0)
    inside, by_cat, by_name = [], {c: 0.0 for c in CATEGORIES}, {}  # type: ignore[var-annotated]
    for lo, hi in windows:
        i = bisect.bisect_left(starts, lo - longest)
        while i < len(ks) and ks[i][0] < hi:
            s, e, name = ks[i]
            i += 1
            s, e = max(s, lo), min(e, hi)
            if e <= s:
                continue
            inside.append((s, e))
            by_cat[classify(name)] += e - s
            by_name[name] = by_name.get(name, 0.0) + e - s
    busy = _union(inside)
    lo_all, hi_all = windows[0][0], windows[-1][1]
    phases: Dict[str, List[float]] = {}
    for e in events:
        m = _PHASE.match(str(e.get("name", ""))) if e.get("ph") == "X" else None
        if m and lo_all <= float(e["ts"]) < hi_all:
            phases.setdefault(m.group(1), []).append(float(e.get("dur", 0)))
    n_all = max(1, len(marks) - 1) if len(marks) >= 3 else 1
    per = 1000.0 * n  # us per run -> ms per step
    top = sorted(by_name.items(), key=lambda kv: -kv[1])[:8]
    return Breakdown(
        steps=n if (windows and (len(marks) >= 3 or n > 1)) else 0,
        step_ms=span / per,
        gpu_busy_ms=busy / per,
        gpu_idle_ms=max(0.0, span - busy) / per,
        by_cat_ms={c: v / per for c, v in by_cat.items()},
        cpu_phase_ms={k: sum(v) / (1000.0 * n_all) for k, v in sorted(phases.items())},
        top_kernels=[(k[:90], v / per) for k, v in top],
        batch_seen=float(statistics.median(gens)) if gens else 0.0,
    )


# ----------------------------------------------------------------------------- capture


def _post(url: str, body: Optional[dict] = None, timeout: float = 120.0) -> int:
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    try:
        with _net.urlopen(req, timeout=timeout) as resp:  # nosec B310
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


NOT_ENABLED = (
    "the server has no profiler endpoint (404). Start vLLM with\n"
    '  --profiler-config \'{"profiler": "torch", "torch_profiler_dir": "/traces", '
    '"torch_profiler_with_stack": false, "ignore_frontend": true}\'\n'
    "and put /traces on a volume kvscope can read (pass it as --trace-dir)."
)


def _newest(trace_dir: str, prefix: str, since: float) -> Optional[str]:
    best = None
    for root, _dirs, files in os.walk(trace_dir):
        for f in files:
            if prefix in f and ("trace" in f or f.endswith((".json", ".json.gz"))):
                p = os.path.join(root, f)
                m = os.path.getmtime(p)
                if m >= since - 1 and (best is None or m > best[0]):
                    best = (m, p)
    return best[1] if best else None


def wait_for_trace(trace_dir: str, prefix: str, since: float, timeout: float = 180.0,
                   sleep: Callable[[float], None] = time.sleep) -> Optional[str]:  # fmt: skip
    """The trace file once its size stops changing (the worker writes it after /stop_profile)."""
    end, last = time.time() + timeout, (None, -1)
    while time.time() < end:
        p = _newest(trace_dir, prefix, since)
        if p:
            size = os.path.getsize(p)
            if (p, size) == last and size > 0:
                return p
            last = (p, size)
        sleep(1.0)
    return None


def capture(base: str, model: str, trace_dir: str, batch: int, prompt_len: int = 512, seconds: float = 1.5,
            rng: Optional[random.Random] = None, log: Callable[[str], None] = lambda m: None) -> str:  # fmt: skip
    """Hold `batch` requests in steady decode, profile `seconds` of it, return the trace path."""
    from kvscope.tune import stream_completion
    from kvscope.twin import _prompt

    rng = rng or random.Random(batch)
    stop = threading.Event()
    threads = []

    def loop() -> None:  # one slot of the batch: a new request as soon as the last one ends
        r = random.Random(rng.random())
        while not stop.is_set():
            try:
                stream_completion(base, model, _prompt(prompt_len, r), 256, timeout=600)
            except Exception:  # noqa: BLE001  # keep the slot filled; errors show up as a smaller batch
                time.sleep(0.2)

    for _ in range(batch):
        th = threading.Thread(target=loop, daemon=True)
        th.start()
        threads.append(th)
    time.sleep(3.0 + prompt_len * batch / 20000)  # every slot prefilled, the batch in steady decode
    prefix = f"kvscope-b{batch}-{int(time.time())}"
    t0 = time.time()
    code = _post(base + "/start_profile", {"profile_prefix": prefix})
    if code == 404:
        raise ConnectionError(NOT_ENABLED)
    if code >= 400:
        raise ConnectionError(f"/start_profile returned HTTP {code}")
    time.sleep(seconds)
    _post(base + "/stop_profile")
    log(f"  batch {batch}: profiled {seconds:g}s, waiting for the trace file")
    path = wait_for_trace(trace_dir, prefix, t0)
    if path is None:
        stop.set()
    stop.set()
    for th in threads:  # finish this batch before the next one starts
        th.join(timeout=300)
    if path is None:
        raise ConnectionError(f"no trace named {prefix}* appeared under {trace_dir}; is it the server's "
                              "torch_profiler_dir, mounted here?")  # fmt: skip
    return path


@dataclass
class ProfileReport:
    model: str
    prompt_len: int
    points: Dict[int, Breakdown]
    traces: Dict[int, str]

    def to_dict(self) -> dict:
        return {
            "model": self.model, "prompt_len": self.prompt_len, "traces": self.traces,
            "points": {str(b): {**asdict(p), "idle_share": p.idle_share} for b, p in self.points.items()},
        }  # fmt: skip


def advice(points: Dict[int, Breakdown]) -> List[str]:
    if not points:
        return []
    out = []
    small, big = points[min(points)], points[max(points)]
    if big.idle_share > 0.2:
        out.append(
            f"At batch {max(points)} the GPU is idle {big.idle_share:.0%} of each step: the CPU sets the pace. "
            "Larger batches stop paying off before the GPU is full; vLLM's async scheduling or a bigger "
            "model per GPU uses it better."
        )
    if small.share("gemm") > 0.5:
        out.append(
            f"At batch {min(points)}, {small.share('gemm'):.0%} of the step is GEMM: decode reads the weights "
            "every step. Weight quantization (fp8, int4) shortens it; more batch amortises it."
        )
    if big.share("attention") > 0.3:
        out.append(
            f"At batch {max(points)}, attention is {big.share('attention'):.0%} of the step: it reads the KV "
            "cache. An fp8 KV cache or shorter contexts help."
        )
    if big.share("comm") > 0.15:
        out.append(f"Communication is {big.share('comm'):.0%} of the step: tensor parallelism costs here.")
    return out


def format_report(r: ProfileReport, split=None) -> str:
    cols = "  ".join(f"{c:>9}" for c in CATEGORIES)
    lines = [
        f"kvscope profile · {r.model} · decode at {r.prompt_len}-token prompts · ms per step",
        f"   batch  (ran)    step   GPU busy   GPU idle  {cols}",
    ]
    for b, p in sorted(r.points.items()):
        cats = "  ".join(f"{p.by_cat_ms.get(c, 0.0):9.2f}" for c in CATEGORIES)
        ran = f"{p.batch_seen:5.0f}" if p.batch_seen else "    ?"
        lines.append(
            f"  {b:6d}  {ran}  {p.step_ms:6.2f}   {p.gpu_busy_ms:8.2f}   {p.gpu_idle_ms:5.2f} {p.idle_share:3.0%} {cats}"
        )
    short = [b for b, p in r.points.items() if p.batch_seen and r.prompt_len and p.batch_seen < 0.8 * b]
    if short:
        lines.append(f"  batch {', '.join(map(str, sorted(short)))}: fewer requests were decoding than asked for; "
                     "the server could not hold the batch (KV cache or max-num-seqs)")  # fmt: skip
    biggest = r.points[max(r.points)] if r.points else None
    if biggest and biggest.cpu_phase_ms:
        ph = ", ".join(f"{k} {v:.2f}" for k, v in biggest.cpu_phase_ms.items())
        lines.append(f"  CPU phases at batch {max(r.points)} (ms per step, vLLM annotations): {ph}")
    if biggest and biggest.top_kernels:
        lines.append(f"  top kernels at batch {max(r.points)}:")
        lines += [f"    {v:6.2f} ms  {classify(k):<9} {k}" for k, v in biggest.top_kernels[:5]]
    if split:
        lines += ["", *format_twin_check(split)]
    lines += ["", *advice(r.points)]
    lines.append("Profiling slows the recorded steps; compare shares, not absolute times, with kvscope tune.")
    return "\n".join(lines) + "\n"


OUT_TOKENS = 256  # each profiling request generates this many; the mean context adds half


def twin_check(points: Dict[int, Breakdown], model, prompt_len: int) -> List[Tuple[int, float, float, float]]:
    """(batch, profiled engine ms, twin engine ms, twin API-server ms) per profiled batch.

    The twin's engine step for the same batch and mean context (prompt + half the output), as
    simulate() computes it, against the profiler's. The API-server stage runs beside the
    engine; when it is as long as the engine step, the host CPU paces decoding.
    """
    ctx = prompt_len + OUT_TOKENS / 2
    out = []
    for b, p in sorted(points.items()):
        cc = model.ctx_cost_at(b) if model.ctx_cost_table else model.ctx_cost
        eng = model.decode_scale * (model.decode(b) + cc * b * ctx)
        eng = max(eng, model.cpu_step_per_seq * b)
        api = model.fe_step + model.fe_gen * b
        out.append((b, p.step_ms, 1000.0 * eng, 1000.0 * api))
    return out


def format_twin_check(rows: List[Tuple[int, float, float, float]]) -> List[str]:
    lines = ["  the twin's step vs the profiler's (ms per step; the API server runs beside the engine):"]
    for b, prof, eng, api in rows:
        flag = "  <- API server as slow as the engine" if api >= 0.9 * eng else ""
        lines.append(
            f"  {b:6d}  profiled {prof:6.2f}  twin {eng:6.2f} ({eng / prof - 1:+.0%})  API server {api:5.2f}{flag}"
        )
    off = [r for r in rows if abs(r[2] / r[1] - 1) > 0.15]
    if off:
        lines.append(
            "Where the twin's step is >15% off the profiler's, its capacity there is suspect; recalibrate "
            "(profiled steps run a little slow, so small batches read a few % high)."
        )
    return lines


def run_profile(base: str, trace_dir: str, batches: Sequence[int], prompt_len: int = 512, seconds: float = 1.5,
                log: Callable[[str], None] = lambda m: None) -> ProfileReport:  # fmt: skip
    from kvscope.tune import fetch_model

    model = fetch_model(base)
    points: Dict[int, Breakdown] = {}
    traces: Dict[int, str] = {}
    for b in batches:
        log(f"profiling batch {b} ...")
        path = capture(base, model, trace_dir, b, prompt_len, seconds, log=log)
        bd = analyze(load_trace(path))
        if bd is not None:
            points[b], traces[b] = bd, path
    return ProfileReport(model, prompt_len, points, traces)


def median_breakdown(xs: Sequence[Breakdown]) -> Breakdown:  # for repeated captures
    def med(f):
        return statistics.median(f(x) for x in xs)

    return Breakdown(
        steps=int(med(lambda x: x.steps)),
        step_ms=med(lambda x: x.step_ms),
        gpu_busy_ms=med(lambda x: x.gpu_busy_ms),
        gpu_idle_ms=med(lambda x: x.gpu_idle_ms),
        by_cat_ms={c: med(lambda x, c=c: x.by_cat_ms.get(c, 0.0)) for c in CATEGORIES},
    )
