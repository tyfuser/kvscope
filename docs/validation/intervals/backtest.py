"""Time-ordered backtest of interval methods: each round's interval is built only from the
rounds before it, then its coverage is counted. Run: python3 backtest.py [--all]"""

import json
import math
import statistics as st
from pathlib import Path

import sys

# points.json: the rounds behind the built-in interval. points_all.json (--all): those plus the
# six engconfirm rounds on the RTX PRO 5000 and RTX 5880 (2026-12-17 to 12-20).
R = json.loads((Path(__file__).parent / ("points_all.json" if "--all" in sys.argv else "points.json")).read_text())["rounds"]
Z80 = 1.2816


def errs(rounds):
    return [math.log(p["measured"] / p["predicted"]) for r in rounds for p in r["points"]]


def pooled(prior, cov=0.8):
    """Method A, the current one: split-conformal over all earlier points."""
    a = sorted(abs(e) for e in errs(prior))
    k = math.ceil((len(a) + 1) * cov)
    return a[min(k, len(a)) - 1]


def round_aware(prior):
    """Method B: a new round shares an unknown bias. Width from the spread of round biases
    (rounds of 4+ points) plus the spread within rounds, in quadrature."""
    big = [r for r in prior if len(r["points"]) >= 4] or prior
    biases = [st.mean(errs([r])) for r in big]
    within = [e - st.mean(errs([r])) for r in prior for e in errs([r])]
    between = math.sqrt(st.mean(b * b for b in biases))  # around 0: no correction is applied
    return Z80 * math.sqrt(between**2 + st.pstdev(within) ** 2)


if __name__ == "__main__":
    for name, f in (("A pooled conformal (current)", pooled), ("B round-aware", round_aware)):
        hit = tot = 0
        rows = []
        for i in range(3, len(R)):
            q = f(R[:i])
            e = errs([R[i]])
            h = sum(abs(x) <= q for x in e)
            hit, tot = hit + h, tot + len(e)
            rows.append(f"    {R[i]['source']:42s} +-{math.exp(q) - 1:5.1%}  {h}/{len(e)}")
        print(f"{name}: {hit}/{tot} = {hit / tot:.0%} inside the 80% interval")
        print("\n".join(rows))
    q = round_aware(R)
    print(f"B from all {len(errs(R))} points: +-{math.exp(q) - 1:.1%}; A: +-{math.exp(pooled(R)) - 1:.1%}")
