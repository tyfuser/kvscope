import gzip
import json

import pytest

from kvscope.profile import ProfileReport, analyze, classify, format_report, load_trace, wait_for_trace


def _trace(steps=10, step_us=10_000.0, gemm=5_000.0, attn=2_000.0, other=1_000.0):
    """A torch-profiler-shaped trace: per step a CPU annotation, then GEMM, attention and a norm
    kernel back to back; the rest of the step the GPU is idle (2 ms of 10 here)."""
    ev = []
    for i in range(steps + 1):
        t = 1e6 + i * step_us
        ev.append({"ph": "X", "cat": "user_annotation", "name": "gpu_model_runner: preprocess", "ts": t, "dur": 300})
        ev.append({"ph": "X", "cat": "user_annotation", "name": "gpu_model_runner: sample", "ts": t + 9000, "dur": 200})
        if i == steps:
            break
        k = t + 500
        for name, d in (("sm80_xmma_gemm_bf16bf16_bf16f32_f32_tn_n", gemm),
                        ("flash_fwd_splitkv_kernel", attn), ("rms_norm_kernel", other)):  # fmt: skip
            ev.append({"ph": "X", "cat": "kernel", "name": name, "ts": k, "dur": d})
            k += d
    return {"traceEvents": ev}


def test_classify_kernel_names():
    assert classify("ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_tn") == "gemm"
    assert classify("void flash::flash_fwd_splitkv_kernel<...>") == "attention"
    assert classify("void vllm::reshape_and_cache_flash_kernel<...>") == "attention"
    assert classify("ncclDevKernel_AllReduce_Sum_bf16_RING_LL") == "comm"
    assert classify("void vllm::cross_device_reduce_1stage<...>") == "comm"
    assert classify("void at::native::_topk_kernel<...>") == "sampling"
    assert classify("void vllm::rms_norm_kernel<...>") == "other"


def test_breakdown_per_step(tmp_path):
    f = tmp_path / "kvscope-b8_dp0_pp0_tp0.pt.trace.json.gz"
    f.write_bytes(gzip.compress(json.dumps(_trace()).encode()))
    bd = analyze(load_trace(str(f)))
    assert bd.steps == 10 and bd.step_ms == pytest.approx(10.0)
    assert bd.gpu_busy_ms == pytest.approx(8.0) and bd.gpu_idle_ms == pytest.approx(2.0)
    assert bd.by_cat_ms["gemm"] == pytest.approx(5.0) and bd.by_cat_ms["attention"] == pytest.approx(2.0)
    assert bd.share("gemm") == pytest.approx(0.5) and bd.idle_share == pytest.approx(0.2)
    assert bd.cpu_phase_ms["preprocess"] == pytest.approx(0.3)
    assert bd.top_kernels[0][0].startswith("sm80_xmma_gemm")


def test_overlapping_kernels_count_once_in_busy():
    t = _trace(steps=4)
    for e in list(t["traceEvents"]):
        if e.get("name") == "rms_norm_kernel":  # on another stream, fully inside the GEMM
            t["traceEvents"].append({**e, "name": "ncclDevKernel_AllReduce", "ts": e["ts"] - 6000, "dur": 1000})
    bd = analyze(t["traceEvents"])
    assert bd.gpu_busy_ms == pytest.approx(8.0) and bd.by_cat_ms["comm"] == pytest.approx(1.0)


def test_report_and_advice():
    big = analyze(_trace(gemm=3000, attn=4000, other=500)["traceEvents"])  # 2.5 ms idle of 10
    small = analyze(_trace(gemm=7000, attn=500, other=500)["traceEvents"])
    text = format_report(ProfileReport("m", 512, {1: small, 128: big}, {}))
    assert "GEMM" in text and "attention is 40%" in text and "idle 25%" in text


def test_wait_for_trace_needs_a_stable_file(tmp_path):
    f = tmp_path / "kvscope-b1-5_dp0.pt.trace.json.gz"
    f.write_bytes(b"x" * 10)
    assert wait_for_trace(str(tmp_path), "kvscope-b1-5", 0.0, timeout=5, sleep=lambda s: None) == str(f)
    assert wait_for_trace(str(tmp_path), "other", 0.0, timeout=0.01, sleep=lambda s: None) is None


def test_cli_profile_from_trace_files(tmp_path, capsys):
    from kvscope.cli import main

    f = tmp_path / "t.json"
    f.write_text(json.dumps(_trace()))
    assert main(["profile", "--trace", str(f), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["points"]["0"]["idle_share"] == pytest.approx(0.2)
    assert main(["profile", "--trace", str(tmp_path / "missing.json")]) == 1


def test_vllm_032_step_annotations_set_steps_and_batch():
    from kvscope.profile import analyze

    ev = []
    for k in range(10):
        t = k * 1000.0
        ev.append(
            {"ph": "X", "cat": "user_annotation", "name": "execute_context_0(0)_generation_16(16)", "ts": t, "dur": 900}
        )
        ev.append({"ph": "X", "cat": "kernel", "name": "ampere_bf16_s16816gemm_bf16_64x64", "ts": t + 100, "dur": 600})
    bd = analyze(ev)
    assert bd.steps == 9 and bd.batch_seen == 16
    assert abs(bd.step_ms - 1.0) < 1e-6 and 0.35 < bd.idle_share < 0.45
