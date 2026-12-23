"""capacity_sensitivity for every engconfirm2/3 plan-A scenario (first calibration), against the
error of plan A on its single truth. Output: soft_survey.txt (sorted by sensitivity).
Usage: uv run python docs/validation/longprompt/soft_survey.py"""

import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, "src")
from kvscope.tune import Workload  # noqa: E402
from kvscope.twin import Calibration, EngineSpec, TwinModel, capacity_sensitivity  # noqa: E402
from kvscope.validation import truth_from_reports  # noqa: E402


def job(a):
    rnd, tag, m, s = a
    D = f"docs/validation/{rnd}/{tag}"
    mod = TwinModel.fit(Calibration.load(f"{D}/cal/{m}cal1.json"))
    w = Workload(s["input_len"], s["output_len"], s["dist"], burstiness=s.get("burstiness", 1.0))
    sens = capacity_sensitivity(mod, EngineSpec(), w, s["predicted"], s["slo_ttft"], s["slo_tpot"])
    f = f"{D}/runs/{m}/{s['key']}_s1.json"
    t = truth_from_reports([f]) if glob.glob(f) else None
    return rnd, tag, m, s["key"], s["predicted"], t, sens


if __name__ == "__main__":
    jobs = []
    for rnd in ("engconfirm2", "engconfirm3"):
        for tag in ("pro5000", "5880"):
            for m in ("l3", "q7", "q15"):
                for s in json.load(open(f"docs/validation/{rnd}/{tag}/plan_A_{m}.json"))["scenarios"]:
                    jobs.append((rnd, tag, m, s))
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(job, jobs))
    json.dump(rows, open("docs/validation/longprompt/soft_survey.json", "w"))
    for r in sorted(rows, key=lambda r: -r[6]):
        e = f"{(r[4] / r[5] - 1) * 100:+.1f}%" if r[5] else "n/a"
        print(f"{r[0][-1]} {r[1]:8s} {r[2]:4s} {r[3]} sens {r[6] * 100:5.1f}%  err {e}")
