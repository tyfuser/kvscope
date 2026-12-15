"""Tests for kvscope autotune: command editing, the search policy, and real launches of a fake engine."""

from __future__ import annotations

import io
import json
import socket
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from kvscope.autotune import (
    LaunchError,
    ServerProcess,
    autotune,
    detect_engine,
    format_result,
    get_flag,
    port_in_use,
    prepare_command,
    propose_moves,
    read_resolved_settings,
    set_flags,
)
from kvscope.cli import main
from kvscope.tune import SchedSummary, TuneConfig, TuneReport, Workload

FAKE = str(Path(__file__).with_name("fake_engine.py"))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ----------------------------------------------------------------------------- command editing


def test_detect_engine():
    assert detect_engine(["vllm", "serve", "m"]) == "vllm"
    assert detect_engine(["python", "-m", "sglang.launch_server"]) == "sglang"
    assert detect_engine(["docker", "run", "vllm/vllm-openai:v0.32.0", "--model", "m"]) == "vllm"
    assert detect_engine(["python", "server.py"]) is None


def test_set_and_get_flags_both_spellings():
    cmd = ["vllm", "serve", "m", "--max-num-seqs", "8", "--gpu-memory-utilization=0.8"]
    out = set_flags(cmd, {"--max-num-seqs": "64", "--gpu-memory-utilization": "0.9", "--kv-cache-dtype": "fp8"})
    assert out == [
        "vllm", "serve", "m", "--max-num-seqs", "64", "--gpu-memory-utilization=0.9", "--kv-cache-dtype", "fp8",
    ]  # fmt: skip
    assert get_flag(out, "--gpu-memory-utilization") == "0.9"
    assert get_flag(out, "--nope") is None
    assert cmd[4] == "8"  # input not mutated


def test_prepare_command_adds_port_and_sglang_metrics():
    cmd, port = prepare_command(["vllm", "serve", "m"], "vllm")
    assert port == 8000 and cmd[-2:] == ["--port", "8000"]
    cmd, port = prepare_command(["python", "-m", "sglang.launch_server", "--port", "31000"], "sglang")
    assert port == 31000 and cmd[-1] == "--enable-metrics"


def test_read_resolved_settings(tmp_path):
    log = tmp_path / "l.log"
    log.write_text(
        "INFO Chunked prefill is enabled with max_num_batched_tokens=8192.\n"
        "INFO non-default args: {'max_num_seqs': 64, 'gpu_memory_utilization': 0.85}\n"
        "server_args: chunked_prefill_size=4096, mem_fraction_static=0.871, max_running_requests=None\n"
    )
    got = read_resolved_settings(log)
    assert got["--max-num-batched-tokens"] == 8192
    assert got["--max-num-seqs"] == 64
    assert got["--gpu-memory-utilization"] == 0.85
    assert got["--chunked-prefill-size"] == 4096
    assert got["--mem-fraction-static"] == 0.871
    assert "--max-running-requests" not in got


# ----------------------------------------------------------------------------- search policy


def _report(bottleneck, cap=64, running=60.0):
    r = TuneReport(target="x", model="m", engine="vllm", server_version="", workload="w", config=TuneConfig())
    r.bottleneck = bottleneck
    r.observed_batch_cap = cap
    r.knee_sched = SchedSummary(samples=5, mean_running=running, max_running=cap)
    return r


def test_moves_batch_limit_doubles_observed_cap():
    (m,) = propose_moves("vllm", _report("batch_limit", cap=48), {})
    assert m.overrides == {"--max-num-seqs": "128"}
    (m,) = propose_moves("sglang", _report("batch_limit", cap=8), {})
    assert m.overrides == {"--max-running-requests": "16"}


def test_moves_kv_memory_order_and_lossy_opt_in():
    moves = propose_moves("vllm", _report("kv_memory", running=50), {"--gpu-memory-utilization": 0.9})
    assert [m.overrides for m in moves] == [{"--gpu-memory-utilization": "0.95"}, {"--max-num-seqs": "40"}]
    moves = propose_moves("vllm", _report("kv_memory"), {"--gpu-memory-utilization": 0.95}, allow_lossy=True)
    assert moves[0].overrides == {"--kv-cache-dtype": "fp8"}
    moves = propose_moves("sglang", _report("kv_memory"), {"--mem-fraction-static": 0.8}, allow_lossy=True)
    assert moves[0].overrides == {"--mem-fraction-static": "0.85"}
    assert moves[1].overrides == {"--kv-cache-dtype": "fp8_e5m2"}


def test_moves_decode_and_prefill_and_terminal_states():
    moves = propose_moves("vllm", _report("decode_compute", running=100), {"--max-num-batched-tokens": 8192})
    assert [m.overrides for m in moves] == [{"--max-num-batched-tokens": "4096"}]  # never a lower batch cap
    moves = propose_moves("sglang", _report("prefill_compute"), {"--chunked-prefill-size": 2048})
    assert [m.overrides for m in moves] == [{"--chunked-prefill-size": "4096"}, {"--chunked-prefill-size": "8192"}]
    assert propose_moves("vllm", _report("none"), {}) == []
    assert propose_moves("vllm", _report("unknown"), {}) == []


# ----------------------------------------------------------------------------- process handling


def test_server_process_refuses_busy_port(tmp_path):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        srv = ServerProcess([sys.executable, FAKE, "--port", str(port)], port, tmp_path / "a.log", 10)
        with pytest.raises(LaunchError, match="already in use"):
            srv.start()


def test_server_process_reports_crash_with_log_tail(tmp_path):
    port = _free_port()
    cmd = [sys.executable, FAKE, "--port", str(port), "--max-num-seqs", "99", "--fail-if-seqs-above", "8"]
    srv = ServerProcess(cmd, port, tmp_path / "b.log", 30)
    srv.start()
    with pytest.raises(LaunchError, match="max_num_seqs too large"):
        srv.wait_ready()
    srv.stop()


def test_server_process_starts_and_stops_cleanly(tmp_path):
    port = _free_port()
    with ServerProcess([sys.executable, FAKE, "--port", str(port)], port, tmp_path / "c.log", 30) as srv:
        srv.wait_ready()
        assert port_in_use(port)
    assert not port_in_use(port)
    assert "max_num_seqs=4" in (tmp_path / "c.log").read_text()


# ----------------------------------------------------------------------------- end to end


def _cfg():
    return TuneConfig(
        slo_ttft=0.15, slo_tpot=0.08, duration=1.5, adaptive=False, warmup=0.3, max_concurrency=32, bisect_steps=1
    )


def test_autotune_raises_batch_cap_and_skips_a_config_that_will_not_start(tmp_path):
    """Fake engine: capacity grows with --max-num-seqs, but it refuses to start above 8.
    Expected: baseline 4 -> keep 8 (batch limit, ~2x) -> 16 fails to start -> stop."""
    port = _free_port()
    cmd = [sys.executable, FAKE, "--max-num-seqs", "4", "--step-ms", "20", "--fail-if-seqs-above", "8"]
    lines = []
    result = autotune(
        cmd + ["--port", str(port)],
        Workload(32, 8),
        _cfg(),
        engine="vllm",
        max_trials=4,
        log_dir=tmp_path / "logs",
        ready_timeout=30,
        progress=lines.append,
    )
    t = result.trials
    assert [tr.change for tr in t[:3]] == [{}, {"--max-num-seqs": "8"}, {"--max-num-seqs": "16"}]
    assert t[0].report.bottleneck == "batch_limit"
    assert t[1].decision.startswith("kept")
    assert t[2].status == "failed" and "too large" in t[2].error
    assert result.best is t[1]
    assert result.speedup > 1.5, result.speedup  # goodput can grow faster than capacity (tight TTFT)
    assert "--max-num-seqs 8" in " ".join(result.best.command)
    assert result.stop_reason == "every change for the remaining bottleneck (batch_limit) was tried without gain"
    text = format_result(result, _cfg(), color=False)
    assert "Best:" in text and "failed" in text
    assert not port_in_use(port)  # every server was stopped
    data = result.to_dict()
    assert data["best_overrides"] == {"--max-num-seqs": "8"}
    assert len(data["trials"]) == len(t)


def _measured(rates_by_chunk):
    """A measure function that reports the next scripted rate for the running fake engine's
    --max-num-batched-tokens (0 = not set), always diagnosing decode compute."""
    import urllib.request

    def measure(url):
        flags = json.load(urllib.request.urlopen(url + "/kvscope-fake/flags", timeout=5))
        r = _report("decode_compute", cap=flags["max_num_seqs"])
        r.max_sustainable_rate = rates_by_chunk[flags["max_num_batched_tokens"]].pop(0)
        return r

    return measure


@pytest.mark.parametrize(
    "candidate_runs,kept",
    [([10.7, 10.8], True), ([10.7, 9.9], False)],
    ids=["gain-repeats", "gain-was-noise"],
)
def test_autotune_remeasures_small_gains(tmp_path, candidate_runs, kept):
    """A +7% first run is re-measured: kept only if every run of it beats every run of the incumbent."""
    port = _free_port()
    cmd = [sys.executable, FAKE, "--max-num-seqs", "4", "--port", str(port)]
    measure = _measured({0: [10.0, 10.2], 1024: list(candidate_runs)})
    lines = []
    result = autotune(
        cmd, Workload(32, 8), _cfg(), engine="vllm", max_trials=2, log_dir=tmp_path,
        ready_timeout=30, progress=lines.append, measure=measure,
    )  # fmt: skip
    base, cand = result.trials
    assert cand.change == {"--max-num-batched-tokens": "1024"}  # halves the 2048 the log reports
    assert base.rates == [10.0, 10.2] and cand.rates == candidate_runs
    assert any("noise" in x for x in lines)
    assert result.best is (cand if kept else base)
    assert cand.decision.startswith("kept" if kept else "rejected")
    text = format_result(result, _cfg(), color=False)
    assert "runs: 10.00, 10.20" in text
    assert result.to_dict()["trials"][1]["max_sustainable_rate_runs"] == candidate_runs


def test_cli_autotune_dry_run_and_usage_errors():
    out = io.StringIO()
    with redirect_stdout(out):
        assert main(["autotune", "--dry-run", "--", "vllm", "serve", "m"]) == 0
    assert "vllm serve m --port 8000" in out.getvalue()
    err = io.StringIO()
    with redirect_stderr(err), pytest.raises(SystemExit):
        main(["autotune"])
    assert 'after "--"' in err.getvalue()
    with redirect_stderr(io.StringIO()):
        assert main(["autotune", "--", "python", "server.py"]) == 2


def test_cli_autotune_writes_json(tmp_path):
    port = _free_port()
    out = tmp_path / "r.json"
    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(io.StringIO()):
        code = main(["autotune", "--engine", "vllm", "--max-trials", "1", "--duration", "1", "--warmup", "0.2",
                     "--input-len", "32", "--output-len", "4", "--log-dir", str(tmp_path / "l"), "--out", str(out),
                     "--", sys.executable, FAKE, "--port", str(port)])  # fmt: skip
    assert code == 0
    data = json.loads(out.read_text())
    assert data["engine"] == "vllm" and len(data["trials"]) == 1
    assert data["trials"][0]["tune"]["model"] == "fake-model"
    assert "Your command is already the best" in buf.getvalue()


def test_batch_limit_below_configured_cap_raises_token_budget_instead():
    r = _report("batch_limit", cap=4, running=3.6)
    (m,) = propose_moves("vllm", r, {"--max-num-seqs": 1024, "--max-num-batched-tokens": 1024})
    assert m.overrides == {"--max-num-batched-tokens": "2048"}
    (m,) = propose_moves("vllm", r, {"--max-num-seqs": 4})  # at the cap: the cap really is the limit
    assert m.overrides == {"--max-num-seqs": "8"}


class _FakeTwin:
    """Stands in for TwinGuide: predicts capacity from --max-num-batched-tokens alone."""

    def __init__(self, by_mbt):
        self.by_mbt = by_mbt
        self.asked = []

    def ready(self):
        return True

    def predict(self, settings):
        self.asked.append(dict(settings))
        return self.by_mbt.get(settings.get("--max-num-batched-tokens", 8192.0), 0.0)


@pytest.mark.parametrize("predicted_gain,skipped", [(0.0, True), (0.10, False)], ids=["no-gain", "gain"])
def test_autotune_skips_a_change_the_twin_predicts_no_gain_for(tmp_path, predicted_gain, skipped):
    port = _free_port()
    cmd = [sys.executable, FAKE, "--max-num-seqs", "4", "--port", str(port)]
    measure = _measured({0: [10.0, 10.0], 1024: [12.0, 12.0]})
    twin = _FakeTwin({2048.0: 10.0, 1024.0: 10.0 * (1 + predicted_gain)})
    lines = []
    result = autotune(
        cmd, Workload(32, 8), _cfg(), engine="vllm", max_trials=2, log_dir=tmp_path,
        ready_timeout=30, progress=lines.append, measure=measure, twin=twin,
    )  # fmt: skip
    base, cand = result.trials[:2]
    assert base.predicted == 10.0
    assert cand.change == {"--max-num-batched-tokens": "1024"}
    assert cand.predicted == pytest.approx(10.0 * (1 + predicted_gain))
    text = format_result(result, _cfg(), color=False)
    if skipped:
        assert cand.status == "skipped" and cand.report is None
        assert cand.decision == "skipped (twin predicts +0%)"
        assert result.launched == [base] and result.best is base
        assert "1 trials, 1 skipped by the twin" in text
        assert not (tmp_path / "trial2.log").exists()  # no server was started for it
    else:
        assert cand.status == "ok" and cand.decision.startswith("kept")
        assert len(result.launched) == 2
    assert result.to_dict()["trials"][1]["twin_prediction"] == pytest.approx(10.0 * (1 + predicted_gain))


@pytest.mark.parametrize("seqs8_rate,launched", [(15.0, True), (10.5, False)], ids=["big-gain", "small-gain"])
def test_twin_proposes_a_change_when_the_diagnosis_has_none_left(tmp_path, seqs8_rate, launched):
    """Diagnosis says decode compute; its one move (smaller token budget) is skipped by the twin.
    The twin then proposes a bigger batch cap, but only when it predicts at least +10%."""
    import urllib.request

    port = _free_port()
    cmd = [sys.executable, FAKE, "--max-num-seqs", "4", "--port", str(port)]
    measured = {4: 10.0, 8: 15.0}

    def measure(url):
        flags = json.load(urllib.request.urlopen(url + "/kvscope-fake/flags", timeout=5))
        r = _report("decode_compute", cap=flags["max_num_seqs"])
        r.max_sustainable_rate = measured[flags["max_num_seqs"]]
        return r

    class Twin(_FakeTwin):
        def predict(self, settings):
            self.asked.append(dict(settings))
            return seqs8_rate if settings.get("--max-num-seqs") == 8 else 10.0

    lines = []
    result = autotune(
        cmd, Workload(32, 8), _cfg(), engine="vllm", max_trials=2, log_dir=tmp_path,
        ready_timeout=30, progress=lines.append, measure=measure, twin=Twin({}),
    )  # fmt: skip
    assert result.trials[1].status == "skipped"  # the diagnosis' own move: --max-num-batched-tokens 1024
    if launched:
        prop = result.trials[2]
        assert prop.change == {"--max-num-seqs": "8"} and prop.reason == "the twin predicts +50%"
        assert prop.status == "ok" and prop.decision.startswith("kept") and result.best is prop
        assert any("the twin suggests" in m for m in lines)
    else:
        assert result.launched == [result.trials[0]]
        assert "tried without gain" in result.stop_reason


def test_runs_that_disagree_on_the_bottleneck_get_moves_for_each(tmp_path):
    """A kept config whose two runs blame prefill and the batch cap gets both kinds of move."""
    import urllib.request

    port = _free_port()
    cmd = [sys.executable, FAKE, "--max-num-seqs", "4", "--port", str(port)]
    script = {  # (max-num-seqs, max-num-batched-tokens) -> [(rate, bottleneck), ...] per run
        (4, 0): [(10.0, "batch_limit"), (10.0, "batch_limit")],
        (8, 0): [(11.0, "prefill_compute"), (11.2, "batch_limit")],
    }

    def measure(url):
        f = json.load(urllib.request.urlopen(url + "/kvscope-fake/flags", timeout=5))
        runs = script.get((f["max_num_seqs"], f["max_num_batched_tokens"]))
        rate, bn = runs.pop(0) if runs else (9.0, "decode_compute")
        r = _report(bn, cap=f["max_num_seqs"])
        r.max_sustainable_rate = rate
        return r

    lines = []
    result = autotune(
        cmd, Workload(32, 8), _cfg(), engine="vllm", max_trials=5, log_dir=tmp_path,
        ready_timeout=30, progress=lines.append, measure=measure,
    )  # fmt: skip
    kept = result.trials[1]
    assert kept.change == {"--max-num-seqs": "8"} and kept.decision.startswith("kept")
    assert kept.bottlenecks == ["prefill_compute", "batch_limit"]
    later = [t.change for t in result.trials[2:]]
    assert {"--max-num-seqs": "16"} in later  # from the batch-cap diagnosis of run 2
    assert any("--max-num-batched-tokens" in c for c in later)  # from the prefill diagnosis
    assert any("runs disagree on the bottleneck" in m for m in lines)
    assert result.to_dict()["trials"][1]["bottleneck_runs"] == ["prefill_compute", "batch_limit"]


def test_autotune_measures_changes_the_twin_does_not_model(tmp_path):
    """Only batch cap and token budget are predicted; a KV-memory change is always measured."""
    from kvscope.autotune import TWIN_FLAGS

    assert set(TWIN_FLAGS) == {"--max-num-seqs", "--max-num-batched-tokens"}
    port = _free_port()
    cmd = [sys.executable, FAKE, "--max-num-seqs", "4", "--port", str(port)]

    def measure(url):
        r = _report("kv_memory", cap=4, running=4.0)
        r.max_sustainable_rate = 10.0
        return r

    twin = _FakeTwin({2048.0: 10.0})
    result = autotune(
        cmd, Workload(32, 8), _cfg(), engine="vllm", max_trials=2, log_dir=tmp_path,
        ready_timeout=30, measure=measure, twin=twin,
    )  # fmt: skip
    assert result.trials[1].change == {"--gpu-memory-utilization": "0.95"}
    # the fake engine does not take this flag, so it fails to start: launched, not skipped
    assert result.trials[1].status != "skipped" and result.trials[1].predicted is None


def test_cli_autotune_twin_needs_vllm_and_readable_files(tmp_path):
    err = io.StringIO()
    with redirect_stderr(err):
        assert main(["autotune", "--twin", "--", "python", "-m", "sglang.launch_server", "--model-path", "m"]) == 2
        assert main(["autotune", "--twin", str(tmp_path / "missing.json"), "--", "vllm", "serve", "m"]) == 2
    assert "vLLM only" in err.getvalue() and "--twin" in err.getvalue()
