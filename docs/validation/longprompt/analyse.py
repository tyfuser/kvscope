"""Real vs twin for stream.py runs. For every engine step (reconstructed from the token
arrival times of all streams: tokens of one step reach the client together), how many
sequences were decoding and whether a prompt was being prefilled; then the twin's price for the
same step. Also per-request TPOT (as the SLO counts it) against the twin's simulation.
Usage: python3 analyse.py CAL RUN.jsonl [RUN.jsonl ...]"""

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from kvscope.twin import Calibration, TwinModel  # noqa: E402

m = TwinModel.fit(Calibration.load(sys.argv[1]))


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


for f in sys.argv[2:]:
    recs = [json.loads(x) for x in open(f)]
    recs = [r for r in recs if len(r.get("tok", [])) >= 2]
    times = sorted(t for r in recs for t in r["tok"])
    # step boundaries: token times within 3 ms are one step
    steps = []
    for t in times:
        if steps and t - steps[-1][-1] < 0.003:
            steps[-1].append(t)
        else:
            steps.append([t])
    ends = [s[0] for s in steps]
    rows = []
    for a, b, s in zip(ends, ends[1:], steps[1:]):
        dur = b - a
        n = len(s)  # tokens emitted at the end of this step = sequences that decoded (or finished prefill)
        firsts = sum(1 for r in recs if abs(r["tok"][0] - b) < 0.003)
        dec = n - firsts
        # a prompt was being prefilled during (a, b] if some request had arrived and not yet got its first token
        pre = sum(1 for r in recs if r["t0"] < b and r["tok"][0] >= b - 1e-4)
        ctx = statistics.mean([2079 + k for k in range(80)])  # rough mean decode context
        pure = m.decode(max(1, dec)) + m.ctx_cost * dec * ctx
        rows.append((dur, dec, pre, firsts, pure))
    rows = [r for r in rows if r[1] >= 1]  # someone decoding throughout: no idle time inside the step
    mixed = [r for r in rows if r[2] > 0]
    heavy = [r for r in mixed if r[3] == 0]  # prompt in flight, not finished in this step: a full chunk
    last = [r for r in mixed if r[3] > 0]  # the step a prompt finished in
    for name, rs in (("full-chunk steps", heavy), ("prompt-finishing steps", last)):
        if rs:
            d = sorted(r[0] for r in rs)
            print(
                f"  {name}: {len(rs)}, ms p10/50/90: "
                + " ".join(f"{pct(d, q) * 1e3:.0f}" for q in (0.1, 0.5, 0.9))
                + f", mean batch {statistics.mean(r[1] for r in rs):.1f}"
            )
    puredec = [r for r in rows if r[2] == 0]
    tpot = [(r["tok"][-1] - r["tok"][0]) / (len(r["tok"]) - 1) for r in recs]
    ttft = [r["tok"][0] - r["t0"] for r in recs]
    print(f"== {Path(f).name}: {len(recs)} requests, {len(rows)} steps")
    print(
        f"  TPOT p50/p90 {pct(tpot, 0.5) * 1e3:.1f}/{pct(tpot, 0.9) * 1e3:.1f} ms, TTFT p50/p90 {pct(ttft, 0.5):.2f}/{pct(ttft, 0.9):.2f} s"
    )
    if puredec:
        print(
            f"  pure decode steps: {len(puredec)}, mean {statistics.mean(r[0] for r in puredec) * 1e3:.1f} ms"
            f" vs twin {statistics.mean(r[4] for r in puredec) * 1e3:.1f} ms (mean batch {statistics.mean(r[1] for r in puredec):.1f})"
        )
    if mixed:
        tot = sum(r[0] for r in mixed)
        print(
            f"  steps with a prompt in flight: {len(mixed)}, {tot:.1f} s of {sum(r[0] for r in rows):.1f} s,"
            f" mean {tot / len(mixed) * 1e3:.1f} ms, mean batch {statistics.mean(r[1] for r in mixed):.1f}"
        )
        big = sorted(r[0] for r in mixed)
        print(
            "  their durations (ms) p10/50/90/99:", " ".join(f"{pct(big, q) * 1e3:.0f}" for q in (0.1, 0.5, 0.9, 0.99))
        )
    # prompt time: from the step a prompt entered to its first token, per request
    print(
        f"  twin prefill(2079) {m.prefill(2079, 1, 0, 2079**2 / 2) * 1e3:.0f} ms, two chunks"
        f" {m.prefill(2079, 2, 0, 2048**2 / 2 + 31 * 2079) * 1e3:.0f} ms; decode(8) {m.decode(8) * 1e3:.1f} ms"
    )
