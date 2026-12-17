"""`kvscope autotune -- <serve command>`: find the server flags that maximise goodput under your SLOs.

The loop is diagnosis-guided rather than a grid search:

    run the user's command  ->  kvscope tune  ->  bottleneck  ->  the one flag that moves it
            ^                                                              |
            +------------------ keep it if goodput improved ---------------+

Each trial launches the server with the current best flags plus one change, measures it with
`kvscope tune`, and keeps the change only if the max sustainable rate improves by at least
`min_gain`. A rejected change is not retried; the next candidate for the same bottleneck is.
The search stops when the bottleneck has no untried moves left (often compute: no flag fixes
that) or after `max_trials`.

Only flags that trade nothing away are changed by default. Lossy changes (an fp8 KV cache)
need an explicit opt-in.

With a twin (`--twin`), each candidate is first simulated offline from a calibration of the
baseline server. A change the twin predicts no gain for is skipped: no restart, no
measurement. Only changes the twin models (vLLM's batch cap and per-step token budget) are
ever skipped; everything else is measured as before.
"""

from __future__ import annotations

import math
import os
import re
import shlex
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from kvscope import __version__
from kvscope import net as _net
from kvscope.tune import TUNE_FLAGS, TuneConfig, TuneReport, Workload, run_tune

DEFAULT_PORTS = {"vllm": 8000, "sglang": 30000}
# Engine defaults used when the value is neither on the command line nor in the server log.
_DEFAULTS = {
    "vllm": {"--gpu-memory-utilization": 0.9, "--max-num-batched-tokens": 8192},
    "sglang": {"--mem-fraction-static": 0.85, "--chunked-prefill-size": 8192},
}
_FP8_KV = {"vllm": "fp8", "sglang": "fp8_e5m2"}
# How each flag appears in server logs (vLLM / SGLang print their resolved settings).
_LOG_KEYS = {
    "--max-num-seqs": "max_num_seqs",
    "--max-running-requests": "max_running_requests",
    "--max-num-batched-tokens": "max_num_batched_tokens",
    "--chunked-prefill-size": "chunked_prefill_size",
    "--gpu-memory-utilization": "gpu_memory_utilization",
    "--mem-fraction-static": "mem_fraction_static",
}

Overrides = Dict[str, str]


# ----------------------------------------------------------------------------- command editing


def detect_engine(cmd: Sequence[str]) -> Optional[str]:
    text = " ".join(cmd).lower()
    if "sglang" in text:
        return "sglang"
    if "vllm" in text:
        return "vllm"
    return None


def get_flag(cmd: Sequence[str], flag: str) -> Optional[str]:
    for i, tok in enumerate(cmd):
        if tok == flag and i + 1 < len(cmd):
            return cmd[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def set_flags(cmd: Sequence[str], overrides: Overrides) -> List[str]:
    """Replace each flag's value where it already appears, append it otherwise."""
    out = list(cmd)
    for flag, value in overrides.items():
        for i, tok in enumerate(out):
            if tok == flag and i + 1 < len(out):
                out[i + 1] = value
                break
            if tok.startswith(flag + "="):
                out[i] = f"{flag}={value}"
                break
        else:
            out += [flag, value] if value != "" else [flag]
    return out


def prepare_command(cmd: Sequence[str], engine: str) -> Tuple[List[str], int]:
    """Make sure the command has a port we know and exposes metrics. Returns (command, port)."""
    out = list(cmd)
    port_s = get_flag(out, "--port")
    if port_s is None:
        port = DEFAULT_PORTS[engine]
        out += ["--port", str(port)]
    else:
        port = int(port_s)
    if engine == "sglang" and "--enable-metrics" not in out:
        out.append("--enable-metrics")
    return out, port


def format_command(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(t) for t in cmd)


# ----------------------------------------------------------------------------- server process


class LaunchError(RuntimeError):
    pass


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _log_tail(path: Path, lines: int = 15) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    picked = [ln for ln in text if re.search(r"error|exception|out of memory|oom|invalid|must be", ln, re.I)]
    return "\n".join((picked or text)[-lines:])


class ServerProcess:
    """Runs one server command in its own process group and tears the whole group down."""

    def __init__(self, cmd: Sequence[str], port: int, log_path: Path, ready_timeout: float = 900.0):
        self.cmd = list(cmd)
        self.port = port
        self.log_path = log_path
        self.ready_timeout = ready_timeout
        self.proc: Optional[subprocess.Popen] = None
        self._log = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        if port_in_use(self.port):
            raise LaunchError(
                f"port {self.port} is already in use. Stop that server first: autotune must start "
                "and stop the server itself, or it would measure the wrong one."
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._log.write(f"$ {format_command(self.cmd)}\n")
        self._log.flush()
        self.proc = subprocess.Popen(
            self.cmd, stdout=self._log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True
        )

    def wait_ready(self) -> float:
        start = time.monotonic()
        while time.monotonic() - start < self.ready_timeout:
            if self.proc is not None and self.proc.poll() is not None:
                raise LaunchError(f"server exited with code {self.proc.returncode}:\n{_log_tail(self.log_path)}")
            try:
                with _net.urlopen(self.url + "/v1/models", timeout=2) as resp:
                    if resp.status == 200:
                        return time.monotonic() - start
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(2)
        raise LaunchError(f"server not ready after {self.ready_timeout:.0f}s:\n{_log_tail(self.log_path)}")

    def stop(self, grace: float = 60.0) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                self.proc.wait(timeout=30)
        if self._log is not None:
            self._log.close()
            self._log = None
        # GPU memory is released asynchronously after exit; wait for the port to free up too.
        deadline = time.monotonic() + 30
        while port_in_use(self.port) and time.monotonic() < deadline:
            time.sleep(1)

    def __enter__(self) -> "ServerProcess":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def read_resolved_settings(log_path: Path) -> Dict[str, float]:
    """Flag values the server printed at startup (e.g. SGLang's chunked_prefill_size=8192)."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    found: Dict[str, float] = {}
    for flag, key in _LOG_KEYS.items():
        matches = re.findall(rf"['\"]?{key}['\"]?\s*[=:]\s*([0-9.]+)", text)
        if matches:
            try:
                found[flag] = float(matches[-1])
            except ValueError:
                pass
    return found


# ----------------------------------------------------------------------------- search policy


def _round_to(x: float, step: int) -> int:
    return max(step, int(round(x / step)) * step)


def _pow2_at_least(x: float) -> int:
    return 1 << max(0, math.ceil(math.log2(max(1.0, x))))


@dataclass
class Move:
    overrides: Overrides
    reason: str


def propose_moves(
    engine: str,
    report: TuneReport,
    current: Dict[str, float],
    allow_lossy: bool = False,
) -> List[Move]:
    """Candidate flag changes for the bottleneck in `report`, most promising first."""
    mem_flag, batch_flag, chunk_flag = TUNE_FLAGS[engine]
    s = report.knee_sched
    cap = report.observed_batch_cap
    running = s.mean_running if s and s.mean_running else float(cap)
    moves: List[Move] = []

    configured_cap = current.get(batch_flag)
    # Running is sampled, so at a small cap one fewer than the cap can be read: a plateau must
    # be at least two sequences below it.
    plateau = bool(cap and configured_cap and cap < 0.9 * configured_cap and configured_cap - cap >= 2)
    if report.bottleneck == "batch_limit" and plateau:
        # Running plateaued well below the configured cap: the per-step token budget is what
        # admits requests, so a bigger cap would change nothing.
        chunk = current.get(chunk_flag, _DEFAULTS[engine][chunk_flag])
        moves.append(
            Move(
                {chunk_flag: str(int(chunk * 2))},
                f"running plateaued at {cap}, below the configured {configured_cap:.0f}; raise the per-step token budget",
            )
        )
    elif report.bottleneck == "batch_limit" and cap:
        moves.append(Move({batch_flag: str(_pow2_at_least(2 * cap))}, f"batch cap ({cap} running) was the limit"))
    elif report.bottleneck == "kv_memory":
        mem = current.get(mem_flag, _DEFAULTS[engine][mem_flag])
        if mem < 0.95:
            new = min(0.95, round(mem + 0.05, 2))
            moves.append(
                Move({mem_flag: f"{new:g}"}, f"KV memory was the limit; give the cache more ({mem:g} -> {new:g})")
            )
        if allow_lossy:
            moves.append(Move({"--kv-cache-dtype": _FP8_KV[engine]}, "KV memory was the limit; fp8 KV halves its size"))
        if running >= 8:
            moves.append(
                Move(
                    {batch_flag: str(_round_to(0.8 * running, 8))},
                    f"preemptions waste work; cap the batch below the {running:.0f} that thrashed",
                )
            )
    elif report.bottleneck == "decode_compute":
        # A lower batch cap is not tried: it lowers TPOT only by making requests queue, which
        # costs more capacity than it saves (on Qwen2.5-7B, capping at 48 and 40 lost ~10%).
        chunk = current.get(chunk_flag, _DEFAULTS[engine][chunk_flag])
        if chunk >= 1024:
            moves.append(Move({chunk_flag: str(int(chunk // 2))}, "smaller prefill chunks interrupt decode steps less"))
    elif report.bottleneck == "prefill_compute":
        chunk = current.get(chunk_flag, _DEFAULTS[engine][chunk_flag])
        moves.append(Move({chunk_flag: str(int(chunk * 2))}, "TTFT missed without queueing; larger prefill chunks"))
        moves.append(
            Move({chunk_flag: str(int(chunk * 4))}, "TTFT missed without queueing; much larger prefill chunks")
        )
    return moves


# ----------------------------------------------------------------------------- driver


@dataclass
class Trial:
    index: int
    overrides: Overrides
    change: Overrides  # what this trial changed relative to the best config at that time
    reason: str
    command: List[str]
    status: str = "pending"  # ok | failed
    error: str = ""
    startup_s: float = 0.0
    report: Optional[TuneReport] = None
    decision: str = ""
    settings: Dict[str, float] = field(default_factory=dict)  # resolved values from the server log
    repeats: List[float] = field(default_factory=list)  # max sustainable rate of each re-measurement
    predicted: Optional[float] = None  # the twin's capacity for this configuration, if it models it
    repeat_reports: List[TuneReport] = field(default_factory=list)

    @property
    def bottlenecks(self) -> List[str]:
        """Diagnosis of every measurement, first run first."""
        return [r.bottleneck for r in ([self.report] if self.report else []) + self.repeat_reports]

    @property
    def rates(self) -> List[float]:
        """Max sustainable rate of every measurement of this configuration (first run first)."""
        if self.report is None:
            return []
        return [self.report.max_sustainable_rate or 0.0] + self.repeats

    @property
    def rate(self) -> float:
        r = self.rates
        return sum(r) / len(r) if r else 0.0

    @property
    def score(self) -> Tuple[float, float]:
        if self.report is None:
            return (-1.0, -1.0)
        best_goodput = max((lv.goodput for lv in self.report.sweep), default=0.0)
        return (self.rate, best_goodput)

    def to_dict(self) -> Dict[str, object]:
        return {
            "index": self.index,
            "overrides": self.overrides,
            "change": self.change,
            "reason": self.reason,
            "command": format_command(self.command),
            "status": self.status,
            "error": self.error,
            "startup_s": round(self.startup_s, 1),
            "max_sustainable_rate": None if self.report is None else self.report.max_sustainable_rate,
            "max_sustainable_rate_runs": self.rates,
            "bottleneck": None if self.report is None else self.report.bottleneck,
            "bottleneck_runs": self.bottlenecks,
            "decision": self.decision,
            "twin_prediction": None if self.predicted is None else round(self.predicted, 4),
            "tune": None if self.report is None else self.report.to_dict(),
        }


@dataclass
class AutotuneResult:
    engine: str
    base_command: List[str]
    trials: List[Trial] = field(default_factory=list)
    best: Optional[Trial] = None
    stop_reason: str = ""

    @property
    def launched(self) -> List[Trial]:
        """Trials that started a server (not the ones the twin skipped)."""
        return [t for t in self.trials if t.status != "skipped"]

    @property
    def baseline(self) -> Optional[Trial]:
        return self.trials[0] if self.trials else None

    @property
    def speedup(self) -> Optional[float]:
        base, best = self.baseline, self.best
        if base is None or best is None or not base.score[0]:
            return None
        return best.score[0] / base.score[0]

    def to_dict(self) -> Dict[str, object]:
        return {
            "kvscope_version": __version__,
            "engine": self.engine,
            "base_command": format_command(self.base_command),
            "best_command": format_command(self.best.command) if self.best else None,
            "best_overrides": self.best.overrides if self.best else None,
            "speedup_vs_base": None if self.speedup is None else round(self.speedup, 3),
            "stop_reason": self.stop_reason,
            "trials": [t.to_dict() for t in self.trials],
        }


Measure = Callable[[str], TuneReport]

# What the twin can predict a change of (vLLM only), and vLLM's values when not set.
TWIN_FLAGS = {"--max-num-seqs": 1024.0, "--max-num-batched-tokens": 8192.0}


class TwinGuide:
    """Predicts a vLLM configuration's capacity offline, from calibrations of the baseline server.

    With no calibration files it calibrates the baseline server itself (four to eight minutes,
    before that server is measured)."""

    def __init__(self, workload: Workload, config: TuneConfig, calibrations: Sequence[object] = ()):
        from kvscope.twin import TwinModel

        self.workload = workload
        self.config = config
        self.models = [TwinModel.fit(c) for c in calibrations]  # type: ignore[arg-type]
        self.calibrations = list(calibrations)
        self._cache: Dict[Tuple[float, float], float] = {}

    def ready(self) -> bool:
        return bool(self.models)

    def calibrate(self, url: str, say: Callable[[str], None]) -> None:
        from kvscope.twin import TwinModel, calibrate

        cal = calibrate(url, progress=lambda m: say("    " + m))
        self.calibrations.append(cal)
        self.models.append(TwinModel.fit(cal))

    def predict(self, settings: Dict[str, float]) -> float:
        from kvscope.twin import EngineSpec, predict_capacities

        seqs = settings.get("--max-num-seqs", TWIN_FLAGS["--max-num-seqs"])
        mbt = settings.get("--max-num-batched-tokens", TWIN_FLAGS["--max-num-batched-tokens"])
        key = (seqs, mbt)
        if key not in self._cache:
            cfg = self.config
            # the settings the held-out validations used (docs/validation)
            caps = predict_capacities(self.models, EngineSpec(int(seqs), int(mbt)), self.workload, cfg.slo_ttft,
                                      cfg.slo_tpot, target=cfg.attainment_target, seeds=(0, 1), n_requests=1500,
                                      token_offset=31)  # fmt: skip
            self._cache[key] = caps[len(caps) // 2]
        return self._cache[key]


def _settings(trial: Trial) -> Dict[str, float]:
    """The trial's flag values: from its server log, then its overrides and command line."""
    current = dict(trial.settings)
    for flag, val in trial.overrides.items():
        try:
            current[flag] = float(val)
        except ValueError:
            pass
    for flag in _LOG_KEYS:
        cmd_val = get_flag(trial.command, flag)
        if cmd_val is not None:
            try:
                current[flag] = float(cmd_val)
            except ValueError:
                pass
    return current


def autotune(
    base_cmd: Sequence[str],
    workload: Workload,
    config: TuneConfig,
    engine: Optional[str] = None,
    max_trials: int = 6,
    min_gain: float = 0.03,
    confirm_below: float = 0.25,
    allow_lossy: bool = False,
    log_dir: Path = Path("kvscope-autotune"),
    ready_timeout: float = 900.0,
    progress: Optional[Callable[[str], None]] = None,
    measure: Optional[Measure] = None,
    twin: Optional[TwinGuide] = None,
    twin_skip_below: float = 0.01,
    twin_propose_above: float = 0.10,
) -> AutotuneResult:
    engine = engine or detect_engine(base_cmd)
    if engine not in TUNE_FLAGS:
        raise ValueError("cannot tell whether this is a vLLM or SGLang command; pass --engine")
    say = progress or (lambda _m: None)
    cmd0, port = prepare_command(base_cmd, engine)
    result = AutotuneResult(engine=engine, base_command=list(base_cmd))
    if twin is not None and engine != "vllm":
        say("the twin models vLLM only; measuring every change")
        twin = None

    def default_measure(url: str) -> TuneReport:
        return run_tune(url, workload, config, progress=lambda m: say("    " + m))

    measure_fn = measure or default_measure
    tried: List[Overrides] = []

    def run_trial(overrides: Overrides, change: Overrides, reason: str) -> Trial:
        trial = Trial(
            index=len(result.trials) + 1,
            overrides=dict(overrides),
            change=dict(change),
            reason=reason,
            command=set_flags(cmd0, overrides),
        )
        result.trials.append(trial)
        tried.append(dict(overrides))
        label = " ".join(f"{k} {v}" for k, v in change.items()) or "your command"
        say(f"trial {trial.index}: {label}")
        server = ServerProcess(trial.command, port, log_dir / f"trial{trial.index}.log", ready_timeout)
        try:
            server.start()
            trial.startup_s = server.wait_ready()
            if twin is not None and not twin.ready() and trial.index == 1:
                say(f"  server ready in {trial.startup_s:.0f}s, calibrating the twin")
                try:
                    twin.calibrate(server.url, say)
                except (ConnectionError, ValueError, ZeroDivisionError) as exc:
                    say(f"  calibration failed ({exc}); measuring every change")
            say(f"  server ready in {trial.startup_s:.0f}s, measuring")
            trial.report = measure_fn(server.url)
            trial.status = "ok"
            trial.settings = read_resolved_settings(server.log_path)
        except LaunchError as exc:
            trial.status, trial.error = "failed", str(exc)
            say(f"  failed to start: {str(exc).splitlines()[0]}")
        except ConnectionError as exc:
            trial.status, trial.error = "failed", str(exc)
            say(f"  measurement failed: {exc}")
        finally:
            server.stop()
        if trial.report is not None:
            r = trial.report
            rate = f"{r.max_sustainable_rate:.2f} req/s" if r.max_sustainable_rate else "none"
            say(f"  max sustainable {rate}, bottleneck {r.bottleneck}")
        return trial

    def measure_again(trial: Trial) -> None:
        """Re-measure a configuration on a fresh server; failures leave its runs unchanged."""
        k = len(trial.repeats) + 2
        server = ServerProcess(trial.command, port, log_dir / f"trial{trial.index}_run{k}.log", ready_timeout)
        try:
            server.start()
            server.wait_ready()
            r = measure_fn(server.url)
            trial.repeats.append(r.max_sustainable_rate or 0.0)
            trial.repeat_reports.append(r)
            say(f"  trial {trial.index} run {k}: {trial.repeats[-1]:.2f} req/s")
        except (LaunchError, ConnectionError) as exc:
            say(f"  trial {trial.index} run {k} failed: {str(exc).splitlines()[0]}")
        finally:
            server.stop()

    base = run_trial({}, {}, "baseline")
    if base.status != "ok":
        result.stop_reason = "your command did not start or could not be measured"
        return result
    base.decision = "baseline"
    best = base
    pending: List[Move] = []

    def twin_models(overrides: Overrides) -> bool:
        return twin is not None and twin.ready() and set(overrides) <= set(TWIN_FLAGS)

    if twin_models({}):
        assert twin is not None
        base.predicted = twin.predict(_settings(base))
        say(f"  the twin predicted {base.predicted:.2f} req/s")

    def twin_proposals(current: Dict[str, float]) -> List[Move]:
        # The measured diagnosis is one noisy run: when it has nothing left to try, ask the
        # twin about the flags it models. Only a large predicted gain is worth a restart (a
        # predicted +5% measured -3% on 7B, docs/validation/knobs-results.md).
        if not twin_models({}) or not best.predicted:
            return []
        assert twin is not None
        out = []
        for flag in TWIN_FLAGS:
            now = current.get(flag, TWIN_FLAGS[flag])
            for new in (now * 2, now / 2):
                if new < 8 or {**best.overrides, flag: str(int(new))} in tried:
                    continue
                pred = twin.predict({**current, flag: new})
                gain = pred / best.predicted - 1
                if gain >= twin_propose_above:
                    out.append((gain, Move({flag: str(int(new))}, f"the twin predicts {gain:+.0%}")))
        return [m for _, m in sorted(out, key=lambda x: -x[0])]

    while len(result.launched) < max_trials:
        if not pending:
            assert best.report is not None
            current = _settings(best)
            # Runs of one config can disagree on the bottleneck (7B at --max-num-seqs 32: batch
            # cap in one run, prefill in another); try the moves for each diagnosis.
            proposed = []
            for rep_ in [best.report, *best.repeat_reports]:
                for m in propose_moves(engine, rep_, current, allow_lossy):
                    if all(m.overrides != p.overrides for p in proposed):
                        proposed.append(m)
            if len(set(best.bottlenecks)) > 1:
                say(
                    f"  runs disagree on the bottleneck ({', '.join(dict.fromkeys(best.bottlenecks))}); trying moves for each"
                )
            pending = [m for m in proposed if {**best.overrides, **m.overrides} not in tried]
            if not pending:
                pending = twin_proposals(current)
                if pending:
                    say(f"  measured diagnosis has nothing left; the twin suggests {len(pending)} change(s)")
            if not pending:
                bn = best.report.bottleneck
                if proposed:
                    result.stop_reason = f"every change for the remaining bottleneck ({bn}) was tried without gain"
                elif bn in ("none", "unknown"):
                    result.stop_reason = f"bottleneck is {bn}; nothing left to try"
                else:
                    result.stop_reason = f"no flag addresses the remaining bottleneck ({bn})"
                break
        move = pending.pop(0)
        merged = {**best.overrides, **move.overrides}
        if merged in tried:
            continue
        predicted = None
        if twin_models(merged) and best.predicted:
            # Only when the twin models the whole difference from the baseline: a kept change
            # it does not model (e.g. more KV memory) would make both predictions wrong.
            assert twin is not None
            new_settings = _settings(best)
            new_settings.update({k: float(v) for k, v in move.overrides.items()})
            predicted = twin.predict(new_settings)
            gain = predicted / best.predicted - 1
            if gain < twin_skip_below:
                skip = Trial(
                    index=len(result.trials) + 1,
                    overrides=dict(merged),
                    change=dict(move.overrides),
                    reason=move.reason,
                    command=set_flags(cmd0, merged),
                    status="skipped",
                    decision=f"skipped (twin predicts {gain:+.0%})",
                    predicted=predicted,
                )
                result.trials.append(skip)
                tried.append(dict(merged))
                label = " ".join(f"{k} {v}" for k, v in move.overrides.items())
                say(f"trial {skip.index}: {label}: skipped, the twin predicts {predicted:.2f} req/s ({gain:+.0%})")
                continue
        trial = run_trial(merged, move.overrides, move.reason)
        trial.predicted = predicted
        if trial.status == "ok" and trial.score[0] > best.score[0] * (1 + min_gain):
            gain = trial.score[0] / best.score[0] - 1 if best.score[0] else float("inf")
            if math.isfinite(gain) and gain < confirm_below:
                # Run-to-run spread of the whole measurement (server start, warm-up, Poisson
                # draws) is several percent, so a small gain from one run of each proves nothing.
                # Re-measure both and keep the change only if every run of it beats every run of
                # the incumbent by min_gain.
                say(f"  +{gain:.0%} is small enough to be noise; re-measuring both configurations")
                if len(best.repeats) == 0:
                    measure_again(best)
                measure_again(trial)
                confirmed = min(trial.rates) > max(best.rates) * (1 + min_gain)
                gain = trial.rate / best.rate - 1 if best.rate else gain
                if not confirmed:
                    trial.decision = (
                        f"rejected (+{gain:.0%} did not repeat)" if gain > 0 else "rejected (did not repeat)"
                    )
                    continue
                trial.decision = f"kept (+{gain:.0%}, repeated)"
            else:
                trial.decision = f"kept (+{gain:.0%})" if math.isfinite(gain) else "kept"
            best = trial
            pending = []  # re-diagnose from the new best
        elif trial.status == "ok":
            trial.decision = "rejected (no gain)"
        else:
            trial.decision = "rejected (failed)"
    else:
        result.stop_reason = f"reached --max-trials {max_trials}"

    result.best = best
    return result


# ----------------------------------------------------------------------------- rendering

_RESET, _BOLD, _DIM, _GREEN, _RED, _CYAN = "\033[0m", "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[36m"


def format_result(result: AutotuneResult, config: TuneConfig, color: bool = True) -> str:
    def c(code: str, s: str) -> str:
        return f"{code}{s}{_RESET}" if color else s

    from kvscope.tune import _BOTTLENECK_LABELS

    base = result.baseline
    model = base.report.model if base and base.report else "?"
    out = [
        c(_BOLD, f"kvscope autotune · {result.engine} · {model}"),
        c(
            _DIM,
            f"SLO TTFT<={config.slo_ttft:g}s, TPOT<={config.slo_tpot * 1000:g}ms for "
            f"{config.attainment_target:.0%} of requests · {len(result.launched)} trials"
            + (
                f", {len(result.trials) - len(result.launched)} skipped by the twin"
                if result.launched != result.trials
                else ""
            ),
        ),
        "",
        c(_DIM, "  trial  change                                   sustainable   bottleneck              decision"),
    ]
    for t in result.trials:
        change = " ".join(f"{k} {v}" for k, v in t.change.items()) or "(your command)"
        if t.report is not None and t.rate:
            rate = f"{t.rate:>7.2f} req/s"
        elif t.report is not None:
            rate = "    none     "
        elif t.status == "skipped":
            rate = c(_DIM, f"{t.predicted:>7.2f} pred.") if t.predicted else "             "
        else:
            rate = c(_RED, "   failed    ")
        bn = _BOTTLENECK_LABELS.get(t.report.bottleneck, t.report.bottleneck) if t.report else ""
        dec = t.decision
        if dec.startswith("kept"):
            dec = c(_GREEN, dec)
        runs = c(_DIM, f"  runs: {', '.join(f'{x:.2f}' for x in t.rates)}") if len(t.rates) > 1 else ""
        out.append(f"  {t.index:>5}  {change[:40]:<40} {rate}   {bn:<22}  {dec}{runs}")
    out.append("")
    best = result.best
    if best is None:
        out.append(c(_RED, f"No result: {result.stop_reason}."))
        if base is not None and base.error:
            out += ["", base.error]
        return "\n".join(out) + "\n"
    if best is base:
        out.append(c(_BOLD, "Your command is already the best configuration found."))
    else:
        sp = result.speedup
        sp_txt = f"{sp:.1f}x the max sustainable rate of your command" if sp else "better than your command"
        out.append(c(_BOLD, f"Best: {best.rate:.2f} req/s, {sp_txt}"))
        out.append("  " + c(_CYAN, format_command(best.command)))
    out.append(c(_DIM, f"Stopped: {result.stop_reason}."))
    if best.report is not None and best.report.findings:
        runs = f" (first of {len(best.rates)} runs)" if len(best.rates) > 1 else ""
        out += ["", c(_BOLD, "At the best configuration") + c(_DIM, runs)]
        out += [f"  • {f}" for f in best.report.findings]
    return "\n".join(out) + "\n"
