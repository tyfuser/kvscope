"""Figures for docs/report/kvscope-twin.md, from data already in the repository.

    python docs/report/make_figs.py            # writes docs/report/fig/*.svg

Standard library only; the SVG is written by hand. Every number is read from a file
under docs/validation/: Markdown result tables are parsed, and where raw `tune` reports
exist (vidur/runs, rematch/runs, confirm/runs) the measured truth is recomputed from them
with the rule used in every round: per seed, the midpoint of [max sustainable rate, lowest
higher failing rate], averaged over seeds (kvscope.validation.truth_from_reports).

The script checks each round's mean absolute error against the value its result file
states, and stops if they disagree by more than rounding.
"""

from __future__ import annotations

import glob
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "docs" / "validation"
OUT = Path(__file__).resolve().parent / "fig"

# ----------------------------------------------------------------------------- data


def _read(name: str) -> str:
    return (VAL / name).read_text(encoding="utf-8")


def _truth(paths) -> float:
    runs = []
    for f in paths:
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        cap = r.get("max_sustainable_rate") or 0.0
        target = (r.get("config") or {}).get("attainment_target", 0.9)
        fails = [lv["rate"] for lv in r.get("sweep", []) if lv["rate"] > cap and lv["attainment"] < target]
        runs.append((cap + min(fails)) / 2 if fails else cap)
    return statistics.mean(runs)


def _truth_dir(d: str, key: str) -> float:
    return _truth(sorted(glob.glob(str(VAL / d / "runs" / f"{key}_s*.json"))))


def _rows(text: str, first_col: str):
    """Cells of Markdown table rows whose first cell matches the regex `first_col`."""
    out = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if re.fullmatch(first_col, cells[0]):
            out.append(cells)
    return out


def _num(s: str) -> float:
    return float(re.search(r"-?\d+(?:\.\d+)?", s.replace("−", "-")).group(0))


def holdout1():
    # Primary metric as pre-registered: vs the mean of the 3 reported sustained rates.
    text = _read("holdout-results.md").split("## Secondary")[0]
    pts = []
    for m in re.finditer(r"^([K-T]) .*?pred\s+([\d.]+) .*?meas\s+([\d.]+)", text, re.M):
        pts.append((m.group(1), float(m.group(2)), float(m.group(3))))
    return pts


def holdout2():
    text = _read("holdout2-results.md")
    return [
        (m.group(1), float(m.group(2)), float(m.group(3)))
        for m in re.finditer(r"^(U|V|W|X|Y|Z|AA|AB|AC|AD) .*?pred\s+([\d.]+) .*?truth\s+([\d.]+)", text, re.M)
    ]


def holdout_table(name: str, keys: str):
    return [(c[0], _num(c[2]), _num(c[3])) for c in _rows(_read(name), keys)]


def api_servers():
    pts = []
    for c in _rows(_read("api-servers-results.md"), r"P[A-F]"):
        if "/" not in c[2]:
            continue  # the bar-2 table
        for n, cell in zip((1, 2, 4), c[2:5]):
            p, t = re.findall(r"[\d.]+", cell)[:2]
            pts.append((f"{c[0]} x{n}", float(p), float(t)))
    return pts


def burst():
    pred = {c[0]: [_num(x) for x in c[2:5]] for c in _rows(_read("burst-prereg.md"), r"U[1-4]")}
    meas = {c[0]: [_num(x) for x in c[2:5]] for c in _rows(_read("burst-results.md"), r"U[1-4]")}
    return [(f"{k} CV{cv}", pred[k][i], meas[k][i]) for k in pred for i, cv in enumerate((1, 2, 3))]


def knobs():
    return [(c[0], _num(c[2]), _num(c[3])) for c in _rows(_read("knobs-results.md"), r"K[1-4]")]


def vidur_round1():
    plan = json.loads((VAL / "vidur" / "plan.json").read_text())
    vid = json.loads((VAL / "vidur" / "vidur_predictions.json").read_text())["predictions"]
    out = []
    for s in plan["scenarios"]:
        k = s["key"]
        out.append((k, s["predicted"], vid[k], _truth_dir("vidur", k)))
    return out


def rematch():
    p = json.loads((VAL / "rematch" / "predictions.json").read_text())
    plan = {s["key"]: s for s in json.loads((VAL / "rematch" / "plan.json").read_text())["scenarios"]}
    return [(k, p["kvscope"][k], p["vidur"][k], _truth_dir("rematch", k), plan[k]["interval_80"]) for k in sorted(p["kvscope"])]


def confirm():
    p = json.loads((VAL / "confirm" / "predictions.json").read_text())
    return [(k, p[k]["no_arrival"], _truth_dir("confirm", k)) for k in sorted(p)]


def ctxtable():
    p = json.loads((VAL / "ctxtable" / "predictions.json").read_text())["table"]
    return [(k, p[k], _truth_dir("rematch", k)) for k in sorted(p)]


def mae(pts) -> float:
    return 100 * statistics.mean(abs(p / t - 1) for _k, p, t in pts)


def check(label: str, got: float, stated: float, tol: float = 0.6) -> None:
    if abs(got - stated) > tol:
        raise SystemExit(f"{label}: computed MAE {got:.2f}% but the result file states {stated}%")
    print(f"  {label:28s} MAE {got:5.1f}%  (file: {stated}%)")


# ----------------------------------------------------------------------------- SVG helpers

FONT = "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
# Reference categorical palette (dataviz skill), first slots, in fixed order.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
GOOD, BAD = "#008a17", "#ec4647"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=12, fill=INK, anchor="start", weight="normal", extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {extra}>{esc(s)}</text>')  # fmt: skip


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" {FONT}>\n'
            f"<title>{esc(title)}</title>\n<rect width=\"{w}\" height=\"{h}\" fill=\"#ffffff\"/>\n"
            + "\n".join(body) + "\n</svg>\n")  # fmt: skip


def marker(shape, x, y, color, tip, r=4.5):
    t = f"<title>{esc(tip)}</title>"
    ring = 'stroke="#ffffff" stroke-width="1.5"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" fill-opacity="0.85" {ring}>{t}</circle>'
    if shape == "square":
        return (f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" rx="1.5" fill="{color}" '
                f'fill-opacity="0.85" {ring}>{t}</rect>')  # fmt: skip
    pts = f"{x:.1f},{y - r * 1.2:.1f} {x + r * 1.1:.1f},{y + r * 0.8:.1f} {x - r * 1.1:.1f},{y + r * 0.8:.1f}"
    return f'<polygon points="{pts}" fill="{color}" fill-opacity="0.85" {ring}>{t}</polygon>'


def legend_item(x, y, shape, color, label):
    return marker(shape, x, y - 4, color, label) + text(x + 10, y, label, 12, INK)


# ----------------------------------------------------------------------------- figure 1


def fig_scatter(groups) -> str:
    W, H = 640, 600
    L, R, T, B = 70, 24, 64, 110
    lo, hi = 1.0, 300.0
    pw, ph = W - L - R, H - T - B
    sx = lambda v: L + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * pw  # noqa: E731
    sy = lambda v: T + ph - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * ph  # noqa: E731
    body = []
    n = sum(len(g[3]) for g in groups)
    body.append(text(L, 26, f"Predicted vs measured SLO capacity, all {n} pre-registered points", 15, INK, weight="600"))
    body.append(text(L, 44, "req/s, log axes; shaded band: prediction within ±15% of the measurement", 12, INK2))
    # ±15% band: measured / predicted in [1/1.15, 1/0.85] → predicted = measured × [0.85, 1.15]
    band = [(lo, lo * 0.85), (hi, hi * 0.85), (hi, hi * 1.15), (lo, lo * 1.15)]
    body.append(f'<clipPath id="plot"><rect x="{L}" y="{T}" width="{pw}" height="{ph}"/></clipPath>')
    body.append('<polygon clip-path="url(#plot)" points="' + " ".join(f"{sx(m):.1f},{sy(p):.1f}" for m, p in band)
                + '" fill="#257de0" fill-opacity="0.12"/>')  # fmt: skip
    for v in (1, 2, 5, 10, 20, 50, 100, 200):
        body.append(f'<line x1="{sx(v):.1f}" y1="{T}" x2="{sx(v):.1f}" y2="{T + ph}" stroke="{GRID}"/>')
        body.append(f'<line x1="{L}" y1="{sy(v):.1f}" x2="{L + pw}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        body.append(text(sx(v), T + ph + 18, str(v), 11, INK2, "middle"))
        body.append(text(L - 8, sy(v) + 4, str(v), 11, INK2, "end"))
    body.append(f'<line clip-path="url(#plot)" x1="{sx(lo)}" y1="{sy(lo)}" x2="{sx(hi)}" y2="{sy(hi)}" stroke="{AXIS}" stroke-dasharray="4 3"/>')
    body.append(f'<rect x="{L}" y="{T}" width="{pw}" height="{ph}" fill="none" stroke="{AXIS}"/>')
    body.append(text(L + pw / 2, T + ph + 40, "measured (tune, mean over seeds of the [last pass, first fail] midpoint)", 12, INK2, "middle"))
    body.append(text(18, T + ph / 2, "predicted by the twin", 12, INK2, "middle", extra=f'transform="rotate(-90 18 {T + ph / 2})"'))
    for _label, shape, color, pts, _src in groups:
        for k, p, t in pts:
            body.append(marker(shape, sx(t), sy(p), color, f"{k}: predicted {p:.2f}, measured {t:.2f} ({100 * (p / t - 1):+.0f}%)"))
    y = H - 46
    x = L
    for label, shape, color, pts, _src in groups:
        inside = sum(abs(p / t - 1) <= 0.15 for _k, p, t in pts)
        body.append(legend_item(x, y, shape, color, f"{label} ({inside}/{len(pts)} within 15%)"))
        y += 18
    return svg(W, H, body, "Predicted vs measured capacity")


# ----------------------------------------------------------------------------- figure 2


def fig_vidur(r1, r2) -> str:
    rows = [(k, kv / t - 1, vd / t - 1) for k, kv, vd, t in r1] + [(k, kv / t - 1, vd / t - 1) for k, kv, vd, t, _iv in r2]
    W = 640
    L, R, T = 56, 24, 84
    bh, gap, ggap = 9, 2, 10
    rowh = 2 * bh + gap + ggap
    H = T + len(rows) * rowh + 40 + 70
    lo, hi = -0.40, 0.20
    pw = W - L - R
    sx = lambda v: L + (v - lo) / (hi - lo) * pw  # noqa: E731
    body = [
        text(L, 26, "kvscope twin vs Vidur: signed error per scenario", 15, INK, weight="600"),
        text(L, 44, "Llama-3-8B, vLLM 0.32, A800; both predictions committed before measuring", 12, INK2),
    ]
    body.append(f'<rect x="{sx(-0.15):.1f}" y="{T - 6}" width="{sx(0.15) - sx(-0.15):.1f}" height="{len(rows) * rowh + 2}" fill="#257de0" fill-opacity="0.06"/>')
    for v in (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2):
        body.append(f'<line x1="{sx(v):.1f}" y1="{T - 6}" x2="{sx(v):.1f}" y2="{T + len(rows) * rowh - 4}" stroke="{AXIS if v == 0 else GRID}"/>')
        body.append(text(sx(v), T + len(rows) * rowh + 12, f"{100 * v:+.0f}%" if v else "0", 11, INK2, "middle"))
    body.append(text(L + pw / 2, T + len(rows) * rowh + 32, "prediction / measured − 1  (shaded: within ±15%)", 12, INK2, "middle"))
    y = T
    for i, (k, ek, ev) in enumerate(rows):
        if i == 8:
            body.append(f'<line x1="8" y1="{y - ggap / 2 - 1:.1f}" x2="{W - 8}" y2="{y - ggap / 2 - 1:.1f}" stroke="{AXIS}" stroke-dasharray="2 3"/>')
        if i in (0, 8):
            body.append(text(W - R, y + 4, "round 1 (pre-0.7.0)" if i == 0 else "rematch (0.7.0)", 11, INK2, "end"))
        body.append(text(L - 8, y + bh + 4, k, 12, INK, "end"))
        for j, (e, c, who) in enumerate(((ek, C1, "kvscope"), (ev, C2, "Vidur"))):
            yy = y + j * (bh + gap)
            x0, x1 = sorted((sx(0), sx(e)))
            body.append(f'<rect x="{x0:.1f}" y="{yy:.1f}" width="{max(1.0, x1 - x0):.1f}" height="{bh}" rx="2" fill="{c}">'
                        f"<title>{k} {who}: {100 * e:+.1f}%</title></rect>")  # fmt: skip
        y += rowh
    m1k = 100 * statistics.mean(abs(a) for _k, a, _b in rows[:8])
    m1v = 100 * statistics.mean(abs(b) for _k, _a, b in rows[:8])
    m2k = 100 * statistics.mean(abs(a) for _k, a, _b in rows[8:])
    m2v = 100 * statistics.mean(abs(b) for _k, _a, b in rows[8:])
    ly = H - 44
    body.append(f'<rect x="{L}" y="{ly - 10}" width="12" height="10" rx="2" fill="{C1}"/>')
    body.append(text(L + 18, ly, f"kvscope twin (mean |error| {m1k:.1f}% round 1, {m2k:.1f}% rematch)", 12))
    body.append(f'<rect x="{L}" y="{ly + 8}" width="12" height="10" rx="2" fill="{C2}"/>')
    body.append(text(L + 18, ly + 18, f"Vidur, shipped A100 profiles ({m1v:.1f}% round 1, {m2v:.1f}% rematch)", 12))
    return svg(W, H, body, "kvscope vs Vidur per scenario"), (m1k, m1v, m2k, m2v)


# ----------------------------------------------------------------------------- figure 3


def fig_rounds(rounds) -> str:
    W, H = 720, 400
    L, R, T, B = 56, 20, 70, 96
    pw, ph = W - L - R, H - T - B
    top = 20.0
    n = len(rounds)
    step = pw / n
    sy = lambda v: T + ph - v / top * ph  # noqa: E731
    body = [
        text(L, 26, "Mean absolute error of each pre-registered round, in order", 15, INK, weight="600"),
        text(L, 44, "dashed: the 10% bar the held-out sets were held to; ✓/✗ = the round's own pre-registered verdict", 12, INK2),
    ]
    for v in (0, 5, 10, 15, 20):
        body.append(f'<line x1="{L}" y1="{sy(v):.1f}" x2="{L + pw}" y2="{sy(v):.1f}" stroke="{AXIS if v == 0 else GRID}"/>')
        body.append(text(L - 8, sy(v) + 4, f"{v}%", 11, INK2, "end"))
    body.append(f'<line x1="{L}" y1="{sy(10):.1f}" x2="{L + pw}" y2="{sy(10):.1f}" stroke="{INK2}" stroke-dasharray="5 4"/>')
    bw = min(26.0, step * 0.42)
    for i, (label, date, m, vid, ok, note) in enumerate(rounds):
        cx = L + step * (i + 0.5)
        x = cx - (bw + 2 if vid is not None else bw / 2)
        body.append(f'<rect x="{x:.1f}" y="{sy(m):.1f}" width="{bw:.1f}" height="{sy(0) - sy(m):.1f}" rx="3" fill="{C1}">'
                    f"<title>{esc(label)} ({date}): {m:.1f}% — {esc(note)}</title></rect>")  # fmt: skip
        body.append(text(x + bw / 2, sy(m) - 5, f"{m:.1f}", 11, INK, "middle"))
        if vid is not None:
            xv = cx + 2
            body.append(f'<rect x="{xv:.1f}" y="{sy(vid):.1f}" width="{bw:.1f}" height="{sy(0) - sy(vid):.1f}" rx="3" fill="{C2}">'
                        f"<title>Vidur, same scenarios: {vid:.1f}%</title></rect>")  # fmt: skip
            body.append(text(xv + bw / 2, sy(vid) - 5, f"{vid:.1f}", 11, INK, "middle"))
        mark, col = ("✓", GOOD) if ok else ("✗", BAD)
        if ok is not None:
            body.append(text(cx, sy(0) + 16, mark, 13, col, "middle", "600"))
        lines = label.split("\n")
        for j, ln in enumerate(lines):
            body.append(text(cx, sy(0) + 32 + 13 * j, ln, 11, INK, "middle"))
        body.append(text(cx, sy(0) + 32 + 13 * len(lines), date, 10, INK2, "middle"))
    ly = H - 14
    body.append(f'<rect x="{L}" y="{ly - 10}" width="12" height="10" rx="2" fill="{C1}"/>')
    body.append(text(L + 18, ly, "kvscope twin", 12))
    body.append(f'<rect x="{L + 120}" y="{ly - 10}" width="12" height="10" rx="2" fill="{C2}"/>')
    body.append(text(L + 138, ly, "Vidur on the same scenarios", 12))
    return svg(W, H, body, "Mean error by round")


# ----------------------------------------------------------------------------- figure 4


def fig_intervals(rm) -> str:
    W = 640
    L, R, T = 56, 24, 76
    rowh = 30
    H = T + len(rm) * rowh + 96
    lo, hi = 0.7, 1.45  # relative to the prediction
    pw = W - L - R
    sx = lambda v: L + (v - lo) / (hi - lo) * pw  # noqa: E731
    cover = sum(iv[0] <= t <= iv[1] for _k, _p, _v, t, iv in rm)
    body = [
        text(L, 26, f"Rematch: kvscope 0.7.0's 80% intervals covered {cover} of {len(rm)}", 15, INK, weight="600"),
        text(L, 44, "each row scaled to its own prediction (= 1.0); bar = 80% interval, dot = measured", 12, INK2),
    ]
    for v in (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4):
        body.append(f'<line x1="{sx(v):.1f}" y1="{T - 10}" x2="{sx(v):.1f}" y2="{T + len(rm) * rowh - 8}" stroke="{AXIS if v == 1.0 else GRID}"/>')
        body.append(text(sx(v), T + len(rm) * rowh + 8, f"{v:.1f}×", 11, INK2, "middle"))
    body.append(text(L + pw / 2, T + len(rm) * rowh + 28, "value / kvscope prediction", 12, INK2, "middle"))
    for i, (k, p, _v, t, iv) in enumerate(rm):
        y = T + i * rowh
        a, b = iv[0] / p, iv[1] / p
        inside = iv[0] <= t <= iv[1]
        body.append(text(L - 8, y + 4, k, 12, INK, "end"))
        body.append(f'<rect x="{sx(a):.1f}" y="{y - 4}" width="{sx(b) - sx(a):.1f}" height="8" rx="4" fill="{C1}" fill-opacity="0.35">'
                    f"<title>{k}: 80% interval {iv[0]:.2f}-{iv[1]:.2f} req/s</title></rect>")  # fmt: skip
        body.append(f'<line x1="{sx(1):.1f}" y1="{y - 7}" x2="{sx(1):.1f}" y2="{y + 7}" stroke="{C1}" stroke-width="2"/>')
        col = GOOD if inside else BAD
        body.append(f'<circle cx="{sx(t / p):.1f}" cy="{y}" r="5" fill="{col}" stroke="#ffffff" stroke-width="1.5">'
                    f"<title>{k}: measured {t:.2f}, predicted {p:.2f}</title></circle>")  # fmt: skip
        body.append(text(max(sx(t / p), sx(b)) + 9, y + 4, f"{'inside' if inside else 'outside'} ({100 * (p / t - 1):+.0f}%)", 11, INK2))
    ly = H - 30
    body.append(f'<rect x="{L}" y="{ly - 8}" width="22" height="8" rx="4" fill="{C1}" fill-opacity="0.35"/>')
    body.append(text(L + 28, ly, "80% interval (split conformal, 0.7.0 built-in checks)", 12))
    body.append(f'<circle cx="{L + 6}" cy="{ly + 14}" r="5" fill="{GOOD}"/>')
    body.append(text(L + 16, ly + 18, "measured, inside", 12))
    body.append(f'<circle cx="{L + 136}" cy="{ly + 14}" r="5" fill="{BAD}"/>')
    body.append(text(L + 146, ly + 18, "measured, outside", 12))
    return svg(W, H, body, "Rematch interval coverage")


# ----------------------------------------------------------------------------- main


def main() -> None:
    OUT.mkdir(exist_ok=True)
    h1, h2 = holdout1(), holdout2()
    h3 = holdout_table("holdout3-results.md", r"B[A-J]")
    h4 = holdout_table("holdout4-results.md", r"B[K-T]")
    api, bu, kn = api_servers(), burst(), knobs()
    v1, rm, cf, ct = vidur_round1(), rematch(), confirm(), ctxtable()
    assert (len(h1), len(h2), len(h3), len(h4), len(api), len(bu), len(kn)) == (10, 10, 10, 10, 18, 12, 4)
    print("round checks:")
    check("holdout 1 (K-T)", mae(h1), 15)
    check("holdout 2 (U-AD)", mae(h2), 17)
    check("holdout 3 (BA-BJ)", mae(h3), 14.8)
    check("holdout 4 (BK-BT)", mae(h4), 9.0)
    check("api-server-count", mae(api), 10.7)
    bursty = [x for x in bu if not x[0].endswith("CV1")]
    check("burst (8 bursty points)", mae(bursty), 13.0)
    kn_mae = mae(kn)  # not stated in knobs-results.md; computed here
    print(f"  {'knobs (K1-K4)':28s} MAE {kn_mae:5.1f}%  (computed; not stated in the file)")
    v1k = [(k, p, t) for k, p, _v, t in v1]
    check("Vidur round 1, kvscope", mae(v1k), 10.0)
    check("Vidur round 1, Vidur", mae([(k, v, t) for k, _p, v, t in v1]), 13.0)
    check("confirm (no arrival cost)", mae(cf), 6.9)
    rmk = [(k, p, t) for k, p, _v, t, _iv in rm]
    check("rematch, kvscope", mae(rmk), 10.3)
    check("rematch, Vidur", mae([(k, v, t) for k, _p, v, t, _iv in rm]), 16.4)
    check("ctxtable (table)", mae(ct), 4.5)

    groups = [
        ("Qwen2.5 held-out sets 1-4", "circle", C1, h1 + h2 + h3 + h4, "holdout*-results.md"),
        ("Qwen2.5 API servers, bursts, knobs", "triangle", C2, api + bu + kn, "api-servers, burst, knobs"),
        ("Llama-3-8B: Vidur, confirm, rematch, ctx table", "square", C3, v1k + cf + rmk + ct, "vidur, confirm, rematch, ctxtable"),
    ]
    (OUT / "scatter.svg").write_text(fig_scatter(groups), encoding="utf-8")
    vid_svg, _ = fig_vidur(v1, rm)
    (OUT / "vidur.svg").write_text(vid_svg, encoding="utf-8")
    rounds = [
        ("held-out 1", "12-09", mae(h1), None, False, "bar: <=10% and >=8/10 within 15%"),
        ("held-out 2", "12-09", mae(h2), None, False, "bar: <=10% and >=8/10 within 15%"),
        ("held-out 3", "12-09", mae(h3), None, False, "bar: <=10% and >=8/10 within 15%"),
        ("held-out 4", "12-10", mae(h4), None, True, "first set to pass"),
        ("API\nservers", "12-10", mae(api), None, False, "bar: <=10% and >=15/18; direction bar failed on PD"),
        ("bursts\n(CV 2, 3)", "12-14", mae(bursty), None, False, "MAE bar passed; 2 of 3 bars failed"),
        ("knobs\n(K1-K4)", "12-14", kn_mae, None, False, "both bars failed on K3"),
        ("vs Vidur", "12-14", mae(v1k), mae([(k, v, t) for k, _p, v, t in v1]), True, "kvscope MAE no worse than Vidur's"),
        ("confirm\nno arrival", "12-15", mae(cf), None, True, "decision rule held; adopted"),
        ("rematch", "12-15", mae(rmk), mae([(k, v, t) for k, _p, v, t, _iv in rm]), True, "MAE won; intervals 3/8"),
        ("ctx table", "12-15", mae(ct), None, True, "adopted (4.5% vs 5.6% flat)"),
    ]
    (OUT / "rounds.svg").write_text(fig_rounds(rounds), encoding="utf-8")
    (OUT / "intervals.svg").write_text(fig_intervals(rm), encoding="utf-8")
    allpts = [p for g in groups for p in g[3]]
    print(f"scatter: {len(allpts)} points, MAE {mae(allpts):.1f}%, "
          f"{sum(abs(p / t - 1) <= 0.15 for _k, p, t in allpts)} within 15%, "
          f"{sum(p < t for _k, p, t in allpts)} under-predicted")  # fmt: skip
    print(f"wrote {', '.join(sorted(f.name for f in OUT.glob('*.svg')))} to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
