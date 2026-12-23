"""Engine steps rebuilt from stream.py token times (tokens of one step reach the client within
3 ms), split into pure decode steps and steps with a prompt in flight, and priced by the twin.
Usage: python3 analyse.py CAL_GLOB RUN.jsonl[.gz] [...]   (CAL_GLOB: the night's 3 calibrations)"""

import glob
import gzip
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from kvscope.twin import Calibration, TwinModel  # noqa: E402

ms = [TwinModel.fit(Calibration.load(f)) for f in sorted(glob.glob(sys.argv[1]))]
PT = 176  # the probe sends 176-token prompts (engconfirm4 F7)


def twin_pure(b, ctx):
    return st.mean(m.decode(b) + m.ctx_term(b, ctx) for m in ms)


def twin_mixed(b, ctx, k):  # the same step with k fresh prompts prefilled in it (simulate's price)
    n = k * PT
    return st.mean(
        m.prefill_scale * (m.prefill(n, k, 0.0, k * PT * PT / 2) + (m.ctx_mixed + m.mix_ctx(b)) * ctx + m.mix_extra(b)
                            + m.mix_seq(n) * (b - 16))
        for m in ms
    )


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


for f in sys.argv[2:]:
    recs = [json.loads(x) for x in (gzip.open(f, "rt") if f.endswith(".gz") else open(f))]
    recs = [r for r in recs if len(r.get("tok", [])) >= 2]
    times = sorted(t for r in recs for t in r["tok"])
    steps = []
    for t in times:
        if steps and t - steps[-1][-1] < 0.003:
            steps[-1].append(t)
        else:
            steps.append([t])
    ends = [s[0] for s in steps]
    T0, T1 = 20.0, max(ends) - 10  # skip warm-up and drain
    pure, mixed, wait = [], [], []
    for a, b, s in zip(ends, ends[1:], steps[1:]):
        if not T0 < a < T1:
            continue
        firsts = sum(1 for r in recs if abs(r["tok"][0] - b) < 0.003)
        dec = len(s) - firsts
        if dec < 1:
            continue
        pre = sum(1 for r in recs if r["t0"] < b and r["tok"][0] >= b - 1e-4)
        ctx = sum(PT + sum(1 for t in r["tok"] if t < a) for r in recs if r["tok"][0] < a and r["tok"][-1] >= b - 1e-4)
        row = (b - a, dec, twin_pure(dec, ctx), twin_mixed(dec, ctx, firsts) if firsts else 0.0, firsts)
        (mixed if firsts else wait if pre else pure).append(row)
    tpot = [(r["tok"][-1] - r["tok"][0]) / (len(r["tok"]) - 1) for r in recs if T0 < r["t0"] < T1]
    allsteps = pure + mixed
    print(f"== {Path(f).name}: TPOT p50 {pct(tpot, .5)*1e3:.1f} ms; steps {len(allsteps)+len(wait)}, prefill steps {len(mixed)} ({100*len(mixed)/max(1,len(allsteps)+len(wait)):.0f}%), prompt waiting but none prefilled {len(wait)}")
    print(f"   pure decode: mean batch {st.mean(r[1] for r in pure):.1f}, measured {st.mean(r[0] for r in pure)*1e3:.1f} ms, twin {st.mean(r[2] for r in pure)*1e3:.1f} ms, ratio {st.mean(r[0]/r[2] for r in pure):.2f}")
    if mixed:
        print(f"   prefill steps: mean batch {st.mean(r[1] for r in mixed):.1f}, prompts/step {st.mean(r[4] for r in mixed):.2f}, measured {st.mean(r[0] for r in mixed)*1e3:.1f} ms = twin decode part {st.mean(r[2] for r in mixed)*1e3:.1f} + extra {st.mean(r[0]-r[2] for r in mixed)*1e3:.1f}; twin extra {st.mean(r[3] for r in mixed)*1e3:.1f} ms")
    if wait:
        print(f"   waiting-only steps: n {len(wait)}, mean batch {st.mean(r[1] for r in wait):.1f}, measured {st.mean(r[0] for r in wait)*1e3:.1f} ms, twin {st.mean(r[2] for r in wait)*1e3:.1f} ms")
    # by batch bucket
    for lo, hi in ((1, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 2000)):
        rs = [r for r in pure if lo <= r[1] < hi]
        if len(rs) >= 20:
            print(f"     pure b {lo:3d}-{hi:<4d} n {len(rs):5d} measured {st.median(r[0] for r in rs)*1e3:6.1f} twin {st.median(r[2] for r in rs)*1e3:6.1f}")
