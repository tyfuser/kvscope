"""Diagnosis: for every passing rate of every truth run, simulate the twin at that rate and
compare TPOT, TTFT and sequences running with what the server did. Run from the repo root.
Usage: python3 levels.py [round ...]   (rtx5090, 5880, pro5000). Writes levels_<round>.json."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

V = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V.parents[1] / "src"))
from kvscope.tune import Workload  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel, simulate  # noqa: E402
from kvscope.validation import read_scenarios  # noqa: E402

ROUNDS = {
    "rtx5090": (V / "rtx5090/cal", V / "rtx5090", V / "rtx5090/runs"),
    "5880": (Path(__file__).resolve().parent / "5880/cal", V / "gpus2", V / "gpus2/5880/runs"),
    "pro5000": (Path(__file__).resolve().parent / "pro5000/cal", V / "gpus2", V / "gpus2/pro5000/runs"),
}
SPEC = {"rtx5090": (256, 2048), "5880": (256, 2048), "pro5000": (1024, 8192)}  # what vLLM 0.32 picked


def one(job):
    rnd, m, sc, lv = job
    cal = ROUNDS[rnd][0] / f"{m}cal1.json"
    model = TwinModel.fit(Calibration.load(str(cal)))
    w = Workload(sc["input_len"], sc["output_len"], sc["dist"], burstiness=sc["burstiness"])
    r = simulate(model, EngineSpec(), w, lv["rate"], sc["slo_ttft"], sc["slo_tpot"], 1500, 1)
    s = lv.get("sched") or {}
    return {
        "round": rnd,
        "model": m,
        "key": sc["key"],
        "rate": lv["rate"],
        "att": lv["attainment"],
        "tpot": lv["tpot_p50"],
        "ttft": lv["ttft_p50"],
        "running": s.get("mean_running"),
        "sim_tpot": r.tpot_p50,
        "sim_ttft": r.ttft_p50,
        "sim_running": r.mean_running,
        "sim_att": r.attainment,
    }


if __name__ == "__main__":
    rounds = sys.argv[1:] or list(ROUNDS)
    jobs = []
    for rnd in rounds:
        for m in ("l3", "q7", "q15"):
            for sc in read_scenarios(str(ROUNDS[rnd][1] / f"scenarios_{m}.jsonl")):
                f = ROUNDS[rnd][2] / m / f"{sc['key']}_s1.json"
                for lv in json.load(open(f))["sweep"]:
                    if lv["attainment"] >= 0.9 and (lv.get("sched") or {}).get("mean_running"):
                        jobs.append((rnd, m, sc, lv))
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(one, jobs))
    for rnd in rounds:
        rr = [r for r in rows if r["round"] == rnd]
        (Path(__file__).parent / f"levels_new_{rnd}.json").write_text(json.dumps(rr, indent=0) + "\n")
        for r in rr:
            print(
                f"{rnd:8s} {r['model']:3s} {r['key']} {r['rate']:6.2f}  tpot {r['tpot'] * 1e3:6.1f} sim {r['sim_tpot'] * 1e3:6.1f}  "
                f"running {r['running']:6.1f} sim {r['sim_running']:6.1f}  ttft {r['ttft'] * 1e3:7.1f} sim {r['sim_ttft'] * 1e3:7.1f}"
            )
