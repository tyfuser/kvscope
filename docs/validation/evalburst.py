"""Bursty-arrival validation: twin predictions at CV 1/2/3 (median of 3 calibrations), and,
once measured, truth from burst_<key>_cv<cv>_s<seed>.json tune reports.

Usage: python evalburst.py [data dir]   (calibrations v2cal{1,2,3}_<model>.json in it)"""

import glob
import json
import os
import statistics
import sys

from kvscope.tune import Workload
from kvscope.twin import Calibration, EngineSpec, TwinModel, predict_capacities

S = [  # key, name, cal, in, out, dist, ttft, tpot
    ("U1", "7B 1024/256", "7b", 1024, 256, "lognormal", 1.0, 0.04),
    ("U2", "7B 512/512", "7b", 512, 512, "lognormal", 1.0, 0.04),
    ("U3", "1.5B 256/128", "15b", 256, 128, "lognormal", 0.5, 0.02),
    ("U4", "1.5B 2048/256", "15b", 2048, 256, "fixed", 1.5, 0.04),
]
CVS = (1.0, 2.0, 3.0)


def truth(d, key, cv):
    runs = []
    for f in sorted(glob.glob(f"{d}/burst_{key}_cv{cv:g}_s[0-9].json")):
        r = json.load(open(f))
        cap = r["max_sustainable_rate"] or 0.0
        fails = [lv["rate"] for lv in r["sweep"] if lv["rate"] > cap and lv["attainment"] < 0.9]
        runs.append((cap + min(fails)) / 2 if fails else cap)
    return statistics.mean(runs) if runs else None


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    for key, name, cal, i, o, dist, ttft, tpot in S:
        ms = [
            TwinModel.fit(Calibration.from_dict(json.load(open(f))))
            for f in sorted(glob.glob(f"{d}/v2cal[0-9]_{cal}.json"))
        ]
        preds = {}
        for cv in CVS:
            caps = predict_capacities(
                ms,
                EngineSpec(1024, 8192, None),
                Workload(i, o, dist, burstiness=cv),
                ttft,
                tpot,
                seeds=(0, 1),
                n_requests=1500,
                token_offset=31,
            )
            preds[cv] = statistics.median(caps)
        cells = []
        for cv in CVS:
            t = truth(d, key, cv)
            rel = f" ({preds[cv] / preds[1.0] - 1:+.0%})" if cv != 1.0 else ""
            meas = "" if t is None else f" | truth {t:.2f} err {preds[cv] / t - 1:+.0%}"
            cells.append(f"CV{cv:g} pred {preds[cv]:.2f}{rel}{meas}")
        print(f"{key} {name:14s} " + "; ".join(cells), flush=True)
