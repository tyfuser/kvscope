import json
from pathlib import Path

import pytest

from kvscope.transfer import GPUS, ModelShape, gpu, transfer
from kvscope.twin import TwinModel

CFG = Path(__file__).resolve().parents[1] / "docs" / "validation" / "transfer" / "configs"


def test_shapes_from_hf_configs_match_published_sizes():
    sizes = {k: ModelShape.from_config(str(CFG / f"{k}.json")).params / 1e9 for k in ("05b", "15b", "7b", "l3")}
    assert sizes["05b"] == pytest.approx(0.494, abs=0.01) and sizes["15b"] == pytest.approx(1.54, abs=0.02)
    assert sizes["7b"] == pytest.approx(7.62, abs=0.05) and sizes["l3"] == pytest.approx(8.03, abs=0.05)
    l3 = ModelShape.from_config(str(CFG / "l3.json"))
    assert l3.kv_bytes_per_token == 2 * 32 * 8 * 128 * 2  # GQA: 8 KV heads


def test_moe_counts_active_experts_for_compute(tmp_path):
    f = tmp_path / "moe.json"
    f.write_text(json.dumps({"hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 4,
                             "num_hidden_layers": 24, "intermediate_size": 5632, "moe_intermediate_size": 1408,
                             "vocab_size": 151936, "num_experts": 60, "num_experts_per_tok": 4}))  # fmt: skip
    m = ModelShape.from_config(str(f))
    assert m.params > 5 * m.compute_params  # 60 experts stored, 4 used per token


def test_identity_and_direction():
    from test_twin import _cal

    m = TwinModel.fit(_cal())
    l3 = ModelShape.from_config(str(CFG / "l3.json"))
    same = transfer(m, l3, l3)
    assert [s for _b, s in same.decode_table] == pytest.approx(
        [s for _b, s in m.decode_table]
    ) and same.kv_tokens == pytest.approx(m.kv_tokens)
    small = transfer(m, l3, ModelShape.from_config(str(CFG / "05b.json")))
    assert all(s < t for (_b, s), (_b2, t) in zip(small.decode_table, m.decode_table))  # fewer weights to read
    assert small.prefill(2048, 1, 0, 0) < m.prefill(2048, 1, 0, 0) / 5
    assert small.kv_tokens > m.kv_tokens
    h100 = transfer(m, l3, l3, "A800", "H100")
    assert h100.decode_table[0][1] < m.decode_table[0][1] and h100.prefill(2048, 1, 0, 0) < m.prefill(2048, 1, 0, 0) / 2
    assert gpu("h100") == GPUS["H100"] and gpu("100,1,24") == (100.0, 1.0, 24.0)
    with pytest.raises(ValueError):
        gpu("TPU")


def test_a_model_too_big_for_the_gpu_is_refused(tmp_path):
    from test_twin import _cal

    big = tmp_path / "big.json"
    big.write_text(json.dumps({"hidden_size": 8192, "num_attention_heads": 64, "num_key_value_heads": 8,
                               "num_hidden_layers": 80, "intermediate_size": 28672, "vocab_size": 128256}))  # fmt: skip
    m = TwinModel.fit(_cal(kv_tokens=400000))
    with pytest.raises(ValueError, match="no room"):
        transfer(m, ModelShape.from_config(str(CFG / "l3.json")), ModelShape.from_config(str(big)))


def test_cli_as_model(capsys):
    from kvscope.cli import main

    cal = str(Path(__file__).resolve().parents[1] / "docs" / "validation" / "rematch" / "l3cal1.json")
    rc = main(["twin", "predict", cal, "--from-config", str(CFG / "l3.json"), "--as-model", str(CFG / "7b.json"),
               "--input-len", "256", "--output-len", "64", "--json"])  # fmt: skip
    assert rc == 0 and json.loads(capsys.readouterr().out)["predictions"][0]["capacity"] > 0
    assert main(["twin", "predict", cal, "--as-model", str(CFG / "7b.json")]) == 2  # no --from-config


def test_levers_price_fp8_and_gpus():
    from kvscope.transfer import levers

    l3 = ModelShape.from_config(str(CFG / "l3.json"))
    opts = {label: (dst, g) for label, dst, g, _why in levers(l3, "A800", ("H100", "A100"))}
    w8 = opts["fp8 weights (--quantization fp8)"][0]
    assert w8.weight_bytes == pytest.approx(l3.weight_bytes / 2) and w8.kv_bytes_per_token == l3.kv_bytes_per_token
    kv8 = opts["fp8 KV cache (--kv-cache-dtype fp8)"][0]
    assert kv8.kv_bytes_per_token == l3.kv_bytes_per_token / 2 and kv8.weight_bytes == l3.weight_bytes
    assert "move to H100" in opts and "move to A100" not in opts  # same datasheet as the A800


def test_cli_advise(capsys):
    from kvscope.cli import main

    cal = str(Path(__file__).resolve().parents[1] / "docs" / "validation" / "rematch" / "l3cal1.json")
    rc = main(["twin", "advise", "--experimental", cal, "--from-config", str(CFG / "l3.json"), "--gpus", "H100",
               "--input-len", "256", "--output-len", "64", "--json"])  # fmt: skip
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["baseline"] > 0
    gains = {r["lever"]: r["gain"] for r in out["levers"]}
    assert (
        gains["move to H100"] > 0.3
        and gains["fp8 weights + fp8 KV cache"] >= gains["fp8 KV cache (--kv-cache-dtype fp8)"] - 0.02
    )


def test_tensor_parallel_splits_work_and_adds_link_cost():
    from test_twin import _cal

    from kvscope.transfer import Link, fit_link

    m = TwinModel.fit(_cal())
    l3 = ModelShape.from_config(str(CFG / "l3.json"))
    link = Link(alpha=8e-6, busbw=120e9, tau=0.4e-3)
    tp2 = transfer(m, l3, l3, src_tp=1, dst_tp=2, link=link)
    s1, s2 = dict(m.decode_table), dict(tp2.decode_table)
    assert s2[1.0] < s1[1.0] and s2[1.0] > 0.5 * s1[1.0]  # half the weights, plus the link
    assert tp2.kv_tokens > 2 * m.kv_tokens  # the second GPU's memory goes to KV
    back = transfer(tp2, l3, l3, src_tp=2, dst_tp=1, link=link)
    assert [s for _b, s in back.decode_table] == pytest.approx([s for _b, s in m.decode_table], rel=1e-6)
    got = fit_link(m, tp2, l3, 2, comm_small_batch=2 * 32 * 8e-6)
    assert got.busbw == pytest.approx(120e9, rel=0.05) and got.alpha == pytest.approx(8e-6, rel=0.05)
    assert got.tau == pytest.approx(0.4e-3, rel=0.05)
