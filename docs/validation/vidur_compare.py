"""Vidur's SLO capacity for kvscope validate scenarios, by the twin's own rule.

    python docs/validation/vidur_compare.py scenarios.json --vidur ~/vidur --python ~/vidur/.venv/bin/python \
        --model meta-llama/Meta-Llama-3-8B --out vidur_predictions.json

For each scenario: the highest rate whose simulated SLO attainment (mean over seeds 0 and 1)
is at least the target, by bisection, as kvscope.twin.predict_capacity does. Vidur runs its
shipped A100 profiles (`--device a100`) with the Sarathi scheduler: chunked prefill with
chunk = max_num_batched_tokens and batch cap = max_num_seqs, which is vLLM v1's scheduler.
Lengths are drawn with kvscope's own sampler and given to Vidur as a length trace, and
arrivals are Gamma with the scenario's CV (Poisson at CV 1), so both simulators see the
same workload. TTFT is Vidur's prefill_e2e_time; TPOT its decode time per output token.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from kvscope.tune import Workload  # noqa: E402
from kvscope.validation import read_scenarios  # noqa: E402


def attainment(vidur: Path, python: str, model: str, sc: dict, rate: float, seed: int, n: int, tmp: Path,
               batch_cap: int, chunk: int) -> float:  # fmt: skip
    wl = Workload(sc["input_len"], sc["output_len"], sc["dist"])
    rng = random.Random(1000 + seed)
    trace = tmp / f"len_{seed}.csv"
    with trace.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["num_prefill_tokens", "num_decode_tokens"])
        for _ in range(n):
            w.writerow([max(8, wl._length(wl.input_len, rng)), max(2, wl._length(wl.output_len, rng))])
    cv = float(sc.get("burstiness", 1.0))
    arrivals = (
        ["--interval_generator_config_type", "poisson", "--poisson_request_interval_generator_config_qps", f"{rate}"]
        if cv == 1.0
        else ["--interval_generator_config_type", "gamma", "--gamma_request_interval_generator_config_qps",
              f"{rate}", "--gamma_request_interval_generator_config_cv", f"{cv}"]
    )  # fmt: skip
    out = tmp / "out"
    cmd = [
        python, "-m", "vidur.main",
        "--replica_config_device", "a100", "--replica_config_model_name", model,
        "--cluster_config_num_replicas", "1",
        "--request_generator_config_type", "synthetic",
        "--synthetic_request_generator_config_num_requests", str(n),
        "--synthetic_request_generator_config_seed", str(seed),
        "--length_generator_config_type", "trace",
        "--trace_request_length_generator_config_trace_file", str(trace),
        "--trace_request_length_generator_config_max_tokens", "16384",
        *arrivals,
        "--replica_scheduler_config_type", "sarathi",
        "--sarathi_scheduler_config_batch_size_cap", str(batch_cap),
        "--sarathi_scheduler_config_chunk_size", str(chunk),
        "--random_forrest_execution_time_predictor_config_prediction_max_prefill_chunk_size", "16384",
        "--random_forrest_execution_time_predictor_config_prediction_max_batch_size", "512",
        "--random_forrest_execution_time_predictor_config_prediction_max_tokens_per_request", "16384",
        "--metrics_config_output_dir", str(out),
        "--no-metrics_config_store_plots", "--no-metrics_config_enable_chrome_trace",
    ]  # fmt: skip
    subprocess.run(cmd, cwd=vidur, check=True, capture_output=True, env={**os.environ, "WANDB_MODE": "disabled"})
    f = sorted(glob.glob(str(out / "*" / "request_metrics.csv")))[-1]
    rows = list(csv.DictReader(open(f)))
    for d in glob.glob(str(out / "*")):
        subprocess.run(["rm", "-rf", d], check=False)
    ok = sum(
        1
        for r in rows
        if float(r["prefill_e2e_time"]) <= sc["slo_ttft"]
        and float(r["decode_time_execution_plus_preemption_normalized"]) <= sc["slo_tpot"]
    )
    return ok / max(1, len(rows))


def capacity(vidur: Path, python: str, model: str, sc: dict, batch_cap: int, chunk: int, iters: int = 9) -> float:
    target = float(sc.get("target", 0.9))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def ok(rate: float) -> bool:
            n = int(min(12000, max(1500, rate * 90)))
            return sum(attainment(vidur, python, model, sc, rate, s, n, tmp, batch_cap, chunk) for s in (0, 1)) / 2 >= target

        lo, hi = 0.0, 4.0
        while ok(hi) and hi < 256:
            lo, hi = hi, hi * 2
        for _ in range(iters):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        return lo


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("scenarios")
    p.add_argument("--vidur", required=True, type=Path)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--model", default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--max-num-seqs", type=int, default=512, help="Vidur's profiles stop at batch 512.")
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = {}
    for sc in read_scenarios(a.scenarios):
        t0 = time.time()
        res[sc["key"]] = round(capacity(a.vidur, a.python, a.model, sc, a.max_num_seqs, a.max_num_batched_tokens), 3)
        print(f"{sc['key']}: {res[sc['key']]:.2f} req/s ({time.time() - t0:.0f}s)", flush=True)
    Path(a.out).write_text(json.dumps({"simulator": "vidur", "device": "a100", "model": a.model,
                                       "predictions": res}, indent=1) + "\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
