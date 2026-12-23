"""`kvscope twin report`: one self-contained HTML page of what the twin knows about a server.

From calibrations of one server (no load beyond a few minutes of calibration) it answers:
- how many requests per second meet the SLOs, and what limits it (in words);
- what each knob is worth: more or less KV memory, batch cap, token budget, looser SLOs,
  shorter requests, each as a predicted change in capacity;
- the batch cap x token budget grid, so the best config is visible at a glance;
- how much capacity bursty traffic may cost (an upper bound: see burst-results.md);
- how far to trust the numbers: the latest pre-registered held-out test, predicted vs measured.

Every number is a prediction except the validation points. The page says so.
"""

from __future__ import annotations

import dataclasses
import html
import json
import math
import re
import statistics
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from kvscope import __version__
from kvscope.tune import Workload
from kvscope.twin import (
    EngineSpec,
    TwinModel,
    capacity_sensitivity,
    cpu_regime_warning,
    predict_many,
    simulate,
    soft_capacity_note,
)
from kvscope.validation import BUILTIN, ValidationPoint, interval

# Pre-registered held-out set 4 (docs/validation/holdout4-results.md): twin version 2adbe74,
# whose predictions the current twin reproduces exactly. (key, model, scenario, predicted, measured)

# Gains below this are inside the twin's error (held-out mean 9%; knobs-results.md).
MIN_CLEAR_GAIN = 0.10
SEQS_GRID = (32, 64, 128, 256, 512, 1024)
TTFT_MULT = (0.5, 1.0, 2.0)  # the interactive SLO panel: multiples of the SLOs asked for
TPOT_MULT = (0.5, 0.75, 1.0, 1.5, 2.0)
MBT_GRID = (2048, 4096, 8192, 16384)
CV_GRID = (1.0, 1.5, 2.0, 3.0)
# the settings the held-out validations used
PREDICT_KW: Dict[str, object] = {"seeds": (0, 1), "n_requests": 1500, "token_offset": 31}


def _wl(base: Workload, **change: object) -> Workload:
    w = Workload(
        int(change.get("input_len", base.input_len)),  # type: ignore[arg-type]
        int(change.get("output_len", base.output_len)),  # type: ignore[arg-type]
        base.dist,
        burstiness=float(change.get("burstiness", base.burstiness)),  # type: ignore[arg-type]
        prefix_len=base.prefix_len,
        prefix_groups=base.prefix_groups,
    )
    w.rows = base.rows
    return w


def build_report(
    models: Sequence[TwinModel],
    model_name: str,
    spec: EngineSpec,
    workload: Workload,
    slo_ttft: float,
    slo_tpot: float,
    target: float = 0.9,
    progress: Optional[Callable[[str], None]] = None,
    points: Sequence[ValidationPoint] = BUILTIN,
    correction: float = 1.0,
    trust: str = "",
) -> Dict[str, object]:
    """Every prediction the page shows, as plain data (also the --json output). `points` are
    scored checks of the twin (for the 80% interval and the trust panel); `correction`
    multiplies every capacity (the twin's measured bias on this server, see validation.py)."""
    say = progress or (lambda _m: None)
    t0 = time.perf_counter()
    kw = dict(PREDICT_KW, target=target)

    say(f"predicting capacity from {len(models)} calibration(s)")
    caps = predict_many([(m, spec, workload, slo_ttft, slo_tpot, kw) for m in models])
    order = sorted(range(len(models)), key=lambda k: caps[k])
    mid = order[len(order) // 2]
    m, cap = models[mid], caps[mid]  # the what-ifs use the calibration with the median answer

    kv_now = spec.kv_tokens or m.kv_tokens
    knobs: List[Tuple[str, str, EngineSpec, Workload, float, float]] = []

    def knob(group: str, label: str, sp: EngineSpec = spec, wl: Workload = workload, t: float = slo_ttft,
             p: float = slo_tpot) -> None:  # fmt: skip
        knobs.append((group, label, sp, wl, t, p))

    knob("memory", "KV cache x2 (fp8 KV, more GPU memory)", dataclasses.replace(spec, kv_tokens=2 * kv_now))
    knob("memory", "KV cache x0.5", dataclasses.replace(spec, kv_tokens=0.5 * kv_now))
    knob("engine", f"batch cap {spec.max_num_seqs} → {spec.max_num_seqs * 2}",
         dataclasses.replace(spec, max_num_seqs=spec.max_num_seqs * 2))  # fmt: skip
    knob("engine", f"batch cap {spec.max_num_seqs} → {max(1, spec.max_num_seqs // 4)}",
         dataclasses.replace(spec, max_num_seqs=max(1, spec.max_num_seqs // 4)))  # fmt: skip
    knob("engine", f"token budget {spec.max_batched_tokens} → {spec.max_batched_tokens * 2}",
         dataclasses.replace(spec, max_batched_tokens=spec.max_batched_tokens * 2))  # fmt: skip
    knob("engine", f"token budget {spec.max_batched_tokens} → {max(256, spec.max_batched_tokens // 2)}",
         dataclasses.replace(spec, max_batched_tokens=max(256, spec.max_batched_tokens // 2)))  # fmt: skip
    knob("SLO", f"TTFT SLO {slo_ttft:g}s → {2 * slo_ttft:g}s", t=2 * slo_ttft)
    knob("SLO", f"TPOT SLO {slo_tpot * 1000:g}ms → {1.5 * slo_tpot * 1000:g}ms", p=1.5 * slo_tpot)
    if not workload.rows:
        knob("workload", f"outputs {workload.output_len} → {max(2, workload.output_len // 2)} tokens",
             wl=_wl(workload, output_len=max(2, workload.output_len // 2)))  # fmt: skip
        knob("workload", f"prompts {workload.input_len} → {max(8, workload.input_len // 2)} tokens",
             wl=_wl(workload, input_len=max(8, workload.input_len // 2)))  # fmt: skip

    grid = [(n, b) for n in SEQS_GRID for b in MBT_GRID]
    cvs = [cv for cv in CV_GRID if cv != workload.burstiness]
    jobs = [(m, sp, wl, t, p, kw) for _g, _l, sp, wl, t, p in knobs]
    jobs += [(m, dataclasses.replace(spec, max_num_seqs=n, max_batched_tokens=b), workload, slo_ttft, slo_tpot, kw)
             for n, b in grid]  # fmt: skip
    jobs += [(m, spec, _wl(workload, burstiness=cv), slo_ttft, slo_tpot, kw) for cv in cvs]
    slo_pts = [(a * slo_ttft, b * slo_tpot) for a in TTFT_MULT for b in TPOT_MULT]
    jobs += [(m, spec, workload, t, p, kw) for t, p in slo_pts]
    say(f"simulating {len(jobs)} what-ifs")
    res = predict_many(jobs)
    n_k, n_g = len(knobs), len(grid)
    k_res, g_res = res[:n_k], res[n_k : n_k + n_g]
    c_res, s_res = res[n_k + n_g : n_k + n_g + len(cvs)], res[n_k + n_g + len(cvs) :]

    burst = sorted([(workload.burstiness, cap)] + list(zip(cvs, c_res)))
    diag = diagnose(m, spec, workload, cap, slo_ttft, slo_tpot)
    if correction != 1.0:
        caps = [c * correction for c in caps]
        cap *= correction
        k_res = [c * correction for c in k_res]
        g_res = [c * correction for c in g_res]
        burst = [(cv, c * correction) for cv, c in burst]
        s_res = [c * correction for c in s_res]
    heat = [{"max_num_seqs": n, "max_num_batched_tokens": b, "capacity": c} for (n, b), c in zip(grid, g_res)]
    top = max(h["capacity"] for h in heat)
    # Configs within 0.5% (the bisection's resolution) tie; prefer the one closest to yours.
    best = min(
        (h for h in heat if h["capacity"] >= top * 0.995),
        key=lambda h: (
            abs(math.log2(h["max_num_seqs"] / spec.max_num_seqs))
            + abs(math.log2(h["max_num_batched_tokens"] / spec.max_batched_tokens))
        ),
    )
    return {
        "kvscope_version": __version__,
        "model": model_name,
        "workload": workload.describe(),
        "slo": {"ttft_s": slo_ttft, "tpot_s": slo_tpot, "target": target},
        "spec": {
            "max_num_seqs": spec.max_num_seqs,
            "max_num_batched_tokens": spec.max_batched_tokens,
            "kv_tokens": kv_now,
        },  # fmt: skip
        "capacity": {"median": cap, "low": min(caps), "high": max(caps), "calibrations": len(models)},
        "bottleneck": diag[0],
        "diagnosis": diag[1],
        "knobs": [
            {"group": g, "label": lab, "capacity": c, "change": (c / cap - 1) if cap else 0.0}
            for (g, lab, *_rest), c in zip(knobs, k_res)
        ],
        "heatmap": heat,
        "best_config": best,
        "burstiness": [{"cv": cv, "capacity": c} for cv, c in burst],
        "slo_grid": {
            "ttft_s": [a * slo_ttft for a in TTFT_MULT],
            "tpot_s": [b * slo_tpot for b in TPOT_MULT],
            "capacity": [s_res[i * len(TPOT_MULT) : (i + 1) * len(TPOT_MULT)] for i in range(len(TTFT_MULT))],
        },
        "output_len": workload.output_len,
        "interval_80": interval(cap, points),
        "correction": correction,
        "trust": trust or f"{len(points)} pre-registered checks",
        "validation": [
            {"key": p.key, "model": p.model, "scenario": p.scenario, "predicted": p.predicted, "measured": p.measured}
            for p in points
        ],
        "seconds": time.perf_counter() - t0,
    }


def diagnose(
    m: TwinModel, spec: EngineSpec, workload: Workload, cap: float, slo_ttft: float, slo_tpot: float
) -> Tuple[str, List[str]]:
    """(bottleneck, sentences): what limits capacity, from simulations at and just past it.
    bottleneck is kv_memory, batch_limit, throughput, decode_compute, prefill_compute or unknown."""
    if cap <= 0:
        return "unknown", [
            "No rate meets these SLOs; even an idle server misses them. Loosen the SLOs or shorten requests."
        ]
    n = int(min(12000, max(1500, cap * 90)))
    at = simulate(m, spec, workload, cap, slo_ttft, slo_tpot, n, 0, token_offset=31)
    over = simulate(m, spec, workload, cap * 1.15, slo_ttft, slo_tpot, n, 0, token_offset=31)
    out = [f"At {cap:.2f} req/s about {at.mean_running:.0f} requests run at once; "
           f"p90 TTFT {at.ttft_p90:.2f}s, p90 TPOT {at.tpot_p90 * 1000:.0f}ms."]  # fmt: skip
    ttft_miss = over.ttft_p90 > slo_ttft
    tpot_miss = over.tpot_p90 > slo_tpot
    key = "unknown"
    if over.preemptions > 0 and at.preemptions == 0:
        out.append("Just above it the KV cache runs out and requests are preempted: memory is the limit. "
                   "More KV (fp8 KV cache, higher --gpu-memory-utilization, a bigger GPU) buys capacity.")  # fmt: skip
        key = "kv_memory"
    elif at.mean_running >= 0.9 * spec.max_num_seqs:
        out.append(f"The batch cap ({spec.max_num_seqs}) is full: requests queue for a slot. "
                   "A higher --max-num-seqs buys capacity if KV memory allows.")  # fmt: skip
        key = "batch_limit"
    elif over.mean_running > 2 * at.mean_running or not over.stable:
        out.append(f"15% more traffic and the running batch grows "
                   f"from ~{at.mean_running:.0f} to ~{over.mean_running:.0f}: the server is at its maximum token "
                   "throughput and extra requests pile up. Looser SLOs buy little here; more throughput does: "
                   "fp8, a faster GPU, a smaller model or another replica.")  # fmt: skip
        key = "throughput"
    elif tpot_miss and not ttft_miss:
        out.append(f"Just above it decode steps get too slow with ~{over.mean_running:.0f} running "
                   f"(p90 TPOT {over.tpot_p90 * 1000:.0f}ms > {slo_tpot * 1000:g}ms): decode compute is the "
                   "limit. Scheduler flags do not move it; fp8 (weights or KV cache), a faster GPU, a smaller model "
                   "or a looser TPOT SLO do.")  # fmt: skip
        key = "decode_compute"
    elif ttft_miss:
        out.append(f"Just above it the first token comes too late (p90 TTFT {over.ttft_p90:.2f}s > {slo_ttft:g}s): "
                   "prefill work queues. Shorter prompts, prefix caching or a looser TTFT SLO buy capacity.")  # fmt: skip
        key = "prefill_compute"
    warn = cpu_regime_warning(m, spec, workload, cap, slo_ttft, slo_tpot)
    if warn:
        out.append("Caution: " + warn)
    soft = soft_capacity_note(capacity_sensitivity(m, spec, workload, cap, slo_ttft, slo_tpot))
    if soft:
        out.append("Soft limit: " + soft)
    return key, out


# ----------------------------------------------------------------------------- HTML

_CSS = """
*{box-sizing:border-box}
.viz-root{color-scheme:light;
--bg:#f2f2f7;--surface-1:#ffffff;--surface-2:#f2f2f7;--fill:rgba(118,118,128,.12);--sep:rgba(60,60,67,.14);
--text-primary:#000000;--text-secondary:rgba(60,60,67,.62);--text-tertiary:rgba(60,60,67,.42);
--grid:rgba(60,60,67,.09);--axis:rgba(60,60,67,.3);--s1:#007aff;--s2:#f08300;--s3:#af52de;--s4:#24a148;
--gain:#007aff;--loss:#ff3b30;--zero:rgba(60,60,67,.3);--band:rgba(0,122,255,.08);--accent:#007aff;
--green:#34c759;--orange:#ff9500;--red:#ff3b30;--indigo:#5856d6;--teal:#30b0c7;
--bar:rgba(249,249,249,.78);--tip-bg:rgba(30,30,32,.92);--tip-fg:#fff;
--shadow:0 1px 2px rgba(0,0,0,.04),0 8px 24px -12px rgba(0,0,0,.10);--crit:#ff3b30;--good:#34c759;--seg-on:#ffffff;--q0:#e8f1fd;--qi0:#000;--q1:#cce3fd;--qi1:#000;--q2:#b6d5f8;--qi2:#000;--q3:#9dc8f7;--qi3:#000;--q4:#84b9f3;--qi4:#000;--q5:#6aabf1;--qi5:#000;--q6:#519ced;--qi6:#000;--q7:#338ced;--qi7:#fff;--q8:#257de0;--qi8:#fff;--q9:#2370cd;--qi9:#fff;--q10:#1b64be;--qi10:#fff;--q11:#1757ac;--qi11:#fff;--q12:#0f4a96;--qi12:#fff;
margin:0;background:var(--bg);color:var(--text-primary);
font:15px/1.47 -apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue",ui-sans-serif,system-ui,"Segoe UI",Roboto,sans-serif;
letter-spacing:-.01em;-webkit-font-smoothing:antialiased;font-feature-settings:"tnum" 1}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--bg:#000000;--surface-1:#1c1c1e;--surface-2:#2c2c2e;--fill:rgba(118,118,128,.24);--sep:rgba(84,84,88,.6);
--text-primary:#ffffff;--text-secondary:rgba(235,235,245,.6);--text-tertiary:rgba(235,235,245,.36);
--grid:rgba(235,235,245,.08);--axis:rgba(235,235,245,.28);--s1:#0a84ff;--s2:#d97f00;--s3:#bf5af2;--s4:#2db04f;
--gain:#0a84ff;--loss:#ff453a;--zero:rgba(235,235,245,.3);--band:rgba(10,132,255,.14);--accent:#0a84ff;
--green:#30d158;--orange:#ff9f0a;--red:#ff453a;--indigo:#5e5ce6;--teal:#40c8e0;
--bar:rgba(22,22,24,.72);--tip-bg:rgba(58,58,60,.94);--shadow:none;--crit:#ff453a;--good:#30d158;--seg-on:#636366;--q0:#16263a;--qi0:rgba(255,255,255,.72);--q1:#1a304a;--qi1:rgba(255,255,255,.72);--q2:#1f3b5b;--qi2:rgba(255,255,255,.72);--q3:#23456b;--qi3:rgba(255,255,255,.72);--q4:#27507c;--qi4:rgba(255,255,255,.72);--q5:#2c5a8c;--qi5:rgba(255,255,255,.72);--q6:#30649c;--qi6:#fff;--q7:#346fad;--qi7:#fff;--q8:#3979bd;--qi8:#fff;--q9:#3d84ce;--qi9:#fff;--q10:#418ede;--qi10:#00122a;--q11:#4699ef;--qi11:#00122a;--q12:#4aa3ff;--qi12:#00122a}}
:root[data-theme=dark] .viz-root{color-scheme:dark;
--bg:#000000;--surface-1:#1c1c1e;--surface-2:#2c2c2e;--fill:rgba(118,118,128,.24);--sep:rgba(84,84,88,.6);
--text-primary:#ffffff;--text-secondary:rgba(235,235,245,.6);--text-tertiary:rgba(235,235,245,.36);
--grid:rgba(235,235,245,.08);--axis:rgba(235,235,245,.28);--s1:#0a84ff;--s2:#d97f00;--s3:#bf5af2;--s4:#2db04f;
--gain:#0a84ff;--loss:#ff453a;--zero:rgba(235,235,245,.3);--band:rgba(10,132,255,.14);--accent:#0a84ff;
--green:#30d158;--orange:#ff9f0a;--red:#ff453a;--indigo:#5e5ce6;--teal:#40c8e0;
--bar:rgba(22,22,24,.72);--tip-bg:rgba(58,58,60,.94);--shadow:none;--crit:#ff453a;--good:#30d158;--seg-on:#636366;--q0:#16263a;--qi0:rgba(255,255,255,.72);--q1:#1a304a;--qi1:rgba(255,255,255,.72);--q2:#1f3b5b;--qi2:rgba(255,255,255,.72);--q3:#23456b;--qi3:rgba(255,255,255,.72);--q4:#27507c;--qi4:rgba(255,255,255,.72);--q5:#2c5a8c;--qi5:rgba(255,255,255,.72);--q6:#30649c;--qi6:#fff;--q7:#346fad;--qi7:#fff;--q8:#3979bd;--qi8:#fff;--q9:#3d84ce;--qi9:#fff;--q10:#418ede;--qi10:#00122a;--q11:#4699ef;--qi11:#00122a;--q12:#4aa3ff;--qi12:#00122a}
.num,.value,.big,.stat .v{font-family:ui-rounded,"SF Pro Rounded",-apple-system,system-ui,sans-serif}
.nav{position:sticky;top:0;z-index:5;background:var(--bar);backdrop-filter:saturate(180%) blur(20px);
-webkit-backdrop-filter:saturate(180%) blur(20px);border-bottom:.5px solid var(--sep)}
.nav .in{max-width:1080px;margin:0 auto;padding:10px 24px;display:flex;align-items:center;gap:10px;font-size:13px;color:var(--text-secondary)}
.brand{display:flex;align-items:center;gap:8px;font-weight:600;color:var(--text-primary);font-size:15px;letter-spacing:-.02em}
.brand svg{display:block}
.grow{flex:1}
.theme{border:0;background:var(--fill);color:var(--text-primary);width:30px;height:30px;border-radius:50%;cursor:pointer;font-size:14px;line-height:1}
.badge{display:inline-flex;align-items:center;gap:6px;background:var(--fill);border-radius:999px;padding:3px 10px;font-size:12px;
color:var(--text-secondary);white-space:nowrap}
.badge::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--orange)}
.page{max-width:1080px;margin:0 auto;padding:8px 24px 64px}
.eyebrow{font-size:13px;font-weight:600;color:var(--accent);margin:26px 0 0;letter-spacing:0}
h1{font-size:34px;line-height:1.12;letter-spacing:-.035em;font-weight:700;margin:2px 0 18px;overflow-wrap:anywhere}
.section{font-size:13px;color:var(--text-secondary);text-transform:uppercase;letter-spacing:.02em;margin:30px 16px 7px;font-weight:400}
.card{background:var(--surface-1);border-radius:18px;box-shadow:var(--shadow)}
.list{padding:0 0 0 16px;overflow:hidden}
.list .row{display:flex;gap:16px;justify-content:space-between;align-items:baseline;padding:11px 16px 11px 0;
border-bottom:.5px solid var(--sep);font-size:15px}
.list .row:last-child{border-bottom:0}
.list .row .k{color:var(--text-primary);white-space:nowrap}
.list .row .v{color:var(--text-secondary);text-align:right;overflow-wrap:anywhere}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
.kpi{padding:16px 18px 17px;display:flex;flex-direction:column;animation:rise .5s cubic-bezier(.2,.8,.2,1) both}
.kpi:nth-child(2){animation-delay:.04s}.kpi:nth-child(3){animation-delay:.08s}.kpi:nth-child(4){animation-delay:.12s}
@keyframes rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){.kpi{animation:none}}
.kpi .label{display:flex;align-items:center;gap:7px;font-size:13px;font-weight:600;color:var(--text-secondary)}
.kpi .label i{width:20px;height:20px;border-radius:6px;display:inline-grid;place-items:center;color:#fff;font-style:normal;font-size:11px;font-weight:700}
.kpi .value{font-size:36px;font-weight:700;letter-spacing:-.03em;margin-top:10px;line-height:1.05;white-space:nowrap}
.kpi .value small{font-size:15px;font-weight:600;color:var(--text-secondary);letter-spacing:0;margin-left:4px}
.kpi .value.text{font-size:24px;white-space:normal;letter-spacing:-.025em;padding-top:4px}
.kpi .foot{font-size:13px;color:var(--text-secondary);margin-top:auto;padding-top:8px}
.neg{color:var(--loss)}.pos{color:var(--gain)}
.grid2{display:grid;grid-template-columns:3fr 2fr;gap:14px}
.panel{padding:18px 20px 18px}
.panel h2{font-size:17px;font-weight:600;margin:0;letter-spacing:-.02em}
.panel .desc{font-size:13px;color:var(--text-secondary);margin:3px 0 16px;line-height:1.45}
.try{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.try>div{background:var(--surface-2);border-radius:14px;padding:14px 16px 16px}
.ctl{margin:4px 0 14px;font-size:13px;color:var(--text-secondary)}
.ctl .t{display:flex;justify-content:space-between;margin-bottom:7px}
.ctl output{color:var(--text-primary);font-weight:600;font-variant-numeric:tabular-nums}
.seg{display:flex;background:var(--fill);border-radius:9px;padding:2px;gap:2px}
.seg button{flex:1;border:0;background:transparent;font:inherit;font-size:13px;font-weight:500;color:var(--text-primary);
padding:5px 4px;border-radius:7px;cursor:pointer;transition:background .2s,box-shadow .2s}
.seg button[aria-pressed=true]{background:var(--seg-on);box-shadow:0 3px 8px rgba(0,0,0,.12),0 0 0 .5px rgba(0,0,0,.04);font-weight:600}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:28px;background:transparent;margin:0}
input[type=range]::-webkit-slider-runnable-track{height:4px;border-radius:2px;
background:linear-gradient(90deg,var(--accent) var(--p,50%),var(--fill) var(--p,50%))}
input[type=range]::-moz-range-track{height:4px;border-radius:2px;background:var(--fill)}
input[type=range]::-moz-range-progress{height:4px;border-radius:2px;background:var(--accent)}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:26px;height:26px;border-radius:50%;background:#fff;
margin-top:-11px;box-shadow:0 3px 8px rgba(0,0,0,.16),0 0 0 .5px rgba(0,0,0,.06)}
input[type=range]::-moz-range-thumb{width:26px;height:26px;border:0;border-radius:50%;background:#fff;box-shadow:0 3px 8px rgba(0,0,0,.16)}
input[type=number]{width:84px;padding:5px 9px;border:0;border-radius:9px;background:var(--fill);color:var(--text-primary);
font:inherit;font-size:15px;text-align:right}
input:focus-visible,button:focus-visible{outline:3px solid color-mix(in srgb,var(--accent) 45%,transparent);outline-offset:1px}
.big{font-size:40px;font-weight:700;letter-spacing:-.035em;font-variant-numeric:tabular-nums;line-height:1.1;margin-top:4px}
.big small{font-size:15px;color:var(--text-secondary);font-weight:600;margin-left:5px;letter-spacing:0}
.sub{font-size:13px;color:var(--text-secondary);margin-top:4px}
.diag{display:grid;grid-template-columns:auto 1fr;gap:12px 12px;align-items:start;font-size:15px}
.diag .dot{width:8px;height:8px;margin:8px 7px 0;border-radius:50%;background:var(--accent);display:grid;place-items:center;color:#fff;
font-size:0;margin-top:8px}
.diag .dot::before{content:""}
.diag .dot.caution{background:var(--orange)}.diag .dot.caution::before{content:""}
svg{display:block;overflow:visible}
svg text{fill:var(--text-primary);font-size:12.5px;font-family:inherit}
svg .muted{fill:var(--text-secondary)}svg .faint{fill:var(--text-tertiary);font-size:11.5px}
svg .grp{fill:var(--text-secondary);font-size:11.5px;letter-spacing:.02em;text-transform:uppercase;font-weight:600}
.hit:hover .bar{filter:brightness(1.08)}.hit:hover .rowbg{fill:var(--fill)}
.cell rect.c{transition:transform .15s}.cell:hover rect.c{stroke:var(--text-primary);stroke-width:1.5}
.legend{display:flex;gap:16px;font-size:13px;color:var(--text-secondary);align-items:center;flex-wrap:wrap;margin-bottom:6px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.scale{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--text-secondary);margin-top:12px;flex-wrap:wrap}
.scale .bar{height:6px;width:140px;border-radius:3px}
.valwrap{display:grid;grid-template-columns:minmax(0,420px) 1fr;gap:28px;align-items:start}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}
.stat{background:var(--surface-2);border-radius:14px;padding:12px 14px}
.stat .v{font-size:26px;font-weight:700;letter-spacing:-.03em}.stat .l{font-size:12px;color:var(--text-secondary)}
table{border-collapse:collapse;width:100%;font-size:13px}
th{font-weight:600;color:var(--text-secondary);text-align:left;font-size:12px;padding:0 8px 7px 0;border-bottom:.5px solid var(--sep)}
td{padding:8px 8px 8px 0;border-bottom:.5px solid var(--sep);vertical-align:top}
tr:last-child td{border-bottom:0}
td:first-child,td.num{white-space:nowrap}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
td .sw{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:7px}
code{font:12.5px ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;background:var(--fill);padding:1px 6px;border-radius:6px}
.note{color:var(--text-tertiary);font-size:12.5px;margin:30px 16px 0;line-height:1.6}
#tip{position:fixed;pointer-events:none;background:var(--tip-bg);color:var(--tip-fg);padding:8px 11px;
border-radius:12px;font-size:12.5px;line-height:1.45;opacity:0;transition:opacity .12s;max-width:300px;z-index:9;
backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);box-shadow:0 8px 28px rgba(0,0,0,.22)}
#tip b{font-weight:600}
.grid2>*,.valwrap>*,.try>*,.kpis>*{min-width:0}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
@media (max-width:820px){.grid2,.valwrap,.try{grid-template-columns:1fr}.page,.nav .in{padding-left:16px;padding-right:16px}
h1{font-size:30px}.kpi .value{font-size:32px}.nav .ver{display:none}}
@media (max-width:600px){.scroll>svg{min-width:640px}}
@media (max-width:480px){.nav .badge .more{display:none}.kpis{grid-template-columns:1fr 1fr;gap:10px}.kpi{padding:14px}.kpi .value{font-size:26px}
.kpi .value.text{font-size:18px}.kpi .value small{font-size:12px}.list .row{flex-direction:column;gap:2px}.list .row .v{text-align:left}}

/* ---- materials, after macOS widgets: a vivid wallpaper only behind the hero; one tinted tile, frosted
   glass tiles on the wallpaper, solid cards for data. Depth comes from material contrast, not added gloss. ---- */
.viz-root{--wall-a:#e0479e;--wall-b:#8e6cf0;--wall-c:#f4a3c4;--wall-d:#5b8df5;--wall-base:#d9c8ee;
--tile-glass:rgba(255,255,255,.42);--tile-rim:rgba(255,255,255,.55);--card-shadow:0 .5px 1px rgba(0,0,0,.05),0 2px 10px -4px rgba(0,0,0,.06);
--tint-a:#1d56d6;--tint-b:#4b8bef;--h1-on-wall:#1c1030;--wall-ink:rgba(28,16,48,.62)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{--wall-a:#8c1c63;--wall-b:#3d2a8f;
--wall-c:#6b2a55;--wall-d:#1f3f8f;--wall-base:#1b1430;--tile-glass:rgba(30,30,36,.42);--tile-rim:rgba(255,255,255,.14);
--card-shadow:none;--tint-a:#0e3a96;--tint-b:#2a64c8;--h1-on-wall:#fff;--wall-ink:rgba(255,255,255,.7)}}
:root[data-theme=dark] .viz-root{--wall-a:#8c1c63;--wall-b:#3d2a8f;--wall-c:#6b2a55;--wall-d:#1f3f8f;--wall-base:#1b1430;
--tile-glass:rgba(30,30,36,.42);--tile-rim:rgba(255,255,255,.14);--card-shadow:none;--tint-a:#0e3a96;--tint-b:#2a64c8;
--h1-on-wall:#fff;--wall-ink:rgba(255,255,255,.7)}
.viz-root{position:relative;isolation:isolate;min-height:100vh}
.viz-root::before{content:"";position:absolute;left:0;right:0;top:0;height:640px;z-index:-1;pointer-events:none;
background:radial-gradient(60% 90% at 6% 0%,var(--wall-a),transparent 62%),radial-gradient(55% 80% at 96% 8%,var(--wall-b),transparent 64%),
radial-gradient(50% 70% at 62% 70%,var(--wall-c),transparent 66%),radial-gradient(45% 60% at 28% 92%,var(--wall-d),transparent 70%),var(--wall-base);
-webkit-mask:linear-gradient(#000 62%,transparent);mask:linear-gradient(#000 62%,transparent)}
.eyebrow{color:var(--wall-ink)}h1{color:var(--h1-on-wall)}
.nav{background:var(--tile-glass);-webkit-backdrop-filter:blur(30px) saturate(170%);backdrop-filter:blur(30px) saturate(170%);
border-bottom:.5px solid var(--tile-rim)}
.badge,.theme,.status{background:var(--tile-glass)}
.card{border-radius:24px;box-shadow:var(--card-shadow)}
/* hero tiles: big squares, one number each */
.kpis.hero-tiles{grid-template-columns:repeat(4,minmax(0,1fr));gap:18px}
.hero-tiles .kpi{aspect-ratio:1;padding:20px 22px;border-radius:28px;background:var(--tile-glass);box-shadow:inset 0 0 0 1px var(--tile-rim);
-webkit-backdrop-filter:blur(40px) saturate(160%);backdrop-filter:blur(40px) saturate(160%)}
.hero-tiles .kpi.tint{background:linear-gradient(180deg,var(--tint-a),var(--tint-b));box-shadow:inset 0 0 0 1px rgba(255,255,255,.18);color:#fff}
.hero-tiles .kpi.solid{background:var(--surface-1);box-shadow:none}
.hero-tiles .kpi .label{font-size:12px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--lc,var(--text-secondary))}
.hero-tiles .kpi .value{font-size:52px;font-weight:500;letter-spacing:-.04em;margin-top:6px}
.hero-tiles .kpi .value.text{font-size:26px;font-weight:600;line-height:1.15}
.hero-tiles .kpi .value small{font-size:17px;font-weight:500}
.hero-tiles .kpi .foot{font-size:14px;line-height:1.35;color:var(--text-secondary)}
.hero-tiles .kpi.tint .label,.hero-tiles .kpi.tint .foot,.hero-tiles .kpi.tint .value small{color:rgba(255,255,255,.82)}
@media (max-width:980px){.hero-tiles .kpi .value{font-size:42px}.hero-tiles .kpi .value.text{font-size:21px}}
@media (max-width:820px){.kpis.hero-tiles{grid-template-columns:1fr 1fr;gap:12px}.hero-tiles .kpi{aspect-ratio:auto;min-height:170px;padding:16px;border-radius:24px}
.hero-tiles .kpi .value{font-size:36px}.hero-tiles .kpi .value.text{font-size:19px}.hero-tiles .kpi .foot{font-size:12.5px}}
.seg button[aria-pressed=true]{box-shadow:0 3px 8px rgba(0,0,0,.12),0 0 0 .5px rgba(0,0,0,.04)}
/* icons, disclosure, and finish */
.ic,.pi{width:20px;height:20px;flex:none;display:block}
.ph{display:flex;align-items:center;gap:9px;margin-bottom:14px}
.ph .pi{color:var(--accent);width:22px;height:22px}
.ph h2{flex:1}
.infob{border:0;background:transparent;color:var(--text-tertiary);padding:4px;margin:-4px;border-radius:50%;cursor:pointer;
transition:color .2s,background .2s}
.infob:hover{color:var(--accent)}.infob[aria-expanded=true]{color:var(--accent);background:var(--fill)}
.panel .desc{margin:-4px 0 16px;padding:12px 14px;border-radius:14px;background:var(--surface-2);animation:drop .25s ease both}
@keyframes drop{from{opacity:0;transform:translateY(-4px)}to{opacity:1;transform:none}}
.hero-tiles .kpi{position:relative;cursor:pointer;-webkit-tap-highlight-color:transparent;transition:transform .25s cubic-bezier(.2,.8,.2,1)}
.hero-tiles .kpi:active{transform:scale(.98)}
.hero-tiles .kpi .label{display:flex;align-items:center;gap:7px}
.hero-tiles .kpi .label .ic{width:22px;height:22px;color:var(--lc,currentColor)}
.hero-tiles .kpi .hint{position:absolute;top:18px;right:18px;color:var(--text-tertiary);opacity:.8}
.hero-tiles .kpi.tint .hint{color:rgba(255,255,255,.7)}
.hero-tiles .kpi[aria-expanded] .foot{opacity:0;transform:translateY(6px);transition:opacity .25s,transform .25s}
.hero-tiles .kpi[aria-expanded=true] .foot{opacity:1;transform:none}
/* finish: tinted lift shadows that pick up the wallpaper, a top-left light on the tinted tile, a fine grain on the wallpaper */
.hero-tiles .kpi.solid{box-shadow:0 1px 1px rgba(40,10,70,.04),0 18px 36px -20px rgba(70,20,110,.35)}
.hero-tiles .kpi.tint{background:radial-gradient(120% 90% at 0% 0%,rgba(255,255,255,.24),transparent 55%),linear-gradient(170deg,var(--tint-a),var(--tint-b));
box-shadow:inset 0 1px 0 rgba(255,255,255,.3),inset 0 0 0 1px rgba(255,255,255,.12),0 20px 40px -20px rgba(29,86,214,.6)}
.hero-tiles .kpi.glass{box-shadow:inset 0 1px 0 rgba(255,255,255,.6),inset 0 0 0 1px var(--tile-rim),0 18px 36px -22px rgba(70,20,110,.3)}
:root[data-theme=dark] .hero-tiles .kpi.solid,:root[data-theme=dark] .hero-tiles .kpi.glass{box-shadow:inset 0 1px 0 rgba(255,255,255,.08),inset 0 0 0 1px var(--tile-rim),0 18px 40px -18px rgba(0,0,0,.7)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .hero-tiles .kpi.solid,:root:where(:not([data-theme="light"])) .hero-tiles .kpi.glass{box-shadow:inset 0 1px 0 rgba(255,255,255,.08),inset 0 0 0 1px var(--tile-rim),0 18px 40px -18px rgba(0,0,0,.7)}}
.viz-root::after{content:"";position:absolute;left:0;right:0;top:0;height:640px;z-index:-1;pointer-events:none;opacity:.5;mix-blend-mode:soft-light;
background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
-webkit-mask:linear-gradient(#000 55%,transparent);mask:linear-gradient(#000 55%,transparent)}
.card.panel{box-shadow:0 .5px 1px rgba(0,0,0,.04),0 10px 30px -18px rgba(40,30,80,.18)}
@media (prefers-reduced-motion:reduce){.panel .desc{animation:none}.hero-tiles .kpi,.hero-tiles .kpi .foot{transition:none}}
@supports not ((backdrop-filter:blur(1px)) or (-webkit-backdrop-filter:blur(1px))){.hero-tiles .kpi,.nav{background:var(--surface-1)}}
"""

_JS = """
const D=JSON.parse(document.getElementById('kvscope-data').textContent);
const $=id=>document.getElementById(id);
function fmt(x,d){return x.toLocaleString(undefined,{minimumFractionDigits:d,maximumFractionDigits:d})}
function slo(){const g=D.slo_grid;if(!g||!$('s-ttft'))return;const i=+$('s-ttft').value,j=+$('s-tpot').value;
 const c=g.capacity[i][j],base=D.capacity.median;$('s-cap').textContent=fmt(c,2);
 const ch=base?c/base-1:0;$('s-ch').textContent=Math.abs(ch)<0.005?'same as your SLOs':(ch>0?'+':'−')+fmt(Math.abs(ch)*100,0)+'% vs your SLOs';
 $('s-ch').className=ch>0.005?'pos':ch<-0.005?'neg':'';}
function plan(){if(!$('p-peak'))return;const cap=D.capacity.median,iv=D.interval_80,peak=+$('p-peak').value,
 h=+$('p-head').value/100,cost=+$('p-cost').value;$('p-peak-v').textContent=fmt(peak,0)+' req/s';
 $('p-head-v').textContent=fmt(h*100,0)+'%';const r=cap>0?Math.ceil(peak/(cap*(1-h))):0;
 const rl=iv?Math.ceil(peak/(iv[0]*(1-h))):r;$('p-rep').textContent=r;
 $('p-low').textContent=rl>r?'up to '+rl+' at the low end of the 80% interval':'covers the 80% interval';
 const tok=cap*D.output_len*3600;$('p-usd').textContent=cost>0&&tok>0?'$'+fmt(cost/tok*1e6,3):'—';}
document.querySelectorAll('.seg').forEach(g=>g.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{
 g.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));$(g.dataset.for).value=b.dataset.i;slo();})));
function prog(el){el.style.setProperty('--p',(el.value-el.min)/(el.max-el.min)*100+'%')}
document.querySelectorAll('input[type=range]').forEach(el=>{prog(el);el.addEventListener('input',()=>prog(el))});
['p-peak','p-head','p-cost'].forEach(id=>$(id)&&$(id).addEventListener('input',plan));slo();plan();
$('theme').addEventListener('click',()=>{const r=document.documentElement,
 dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme:dark)').matches;r.dataset.theme=dark?'light':'dark'});
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{const [h,...r]=el.dataset.tip.split('|');
  tip.innerHTML='<b></b><div></div>';tip.firstChild.textContent=h;tip.lastChild.textContent=r.join(' · ');
  tip.style.opacity=1;const x=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-10);
  const y=e.clientY+16+tip.offsetHeight>innerHeight?e.clientY-tip.offsetHeight-12:e.clientY+16;
  tip.style.left=x+'px';tip.style.top=y+'px'});
 el.addEventListener('mouseleave',()=>{tip.style.opacity=0});});
"""

_BOTTLENECK = {
    "kv_memory": ("KV memory", "the cache runs out just above it"),
    "batch_limit": ("Batch cap", "requests queue for a slot"),
    "throughput": ("Throughput", "saturated; more traffic piles up"),
    "decode_compute": ("Decode compute", "steps too slow past capacity"),
    "prefill_compute": ("Prefill compute", "first tokens come too late"),
    "unknown": ("Unclear", "see the diagnosis"),
}
_SEQ = ["#e8f1fd", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
        "#2370cd", "#1b64be", "#1757ac", "#0f4a96"]  # fmt: skip


def _e(x: object) -> str:
    return html.escape(str(x), quote=True)


def _f(x: object) -> float:
    return float(x)  # type: ignore[arg-type]


def _pct(x: float) -> str:
    s = f"{x:+.0%}"
    return s.replace("-", "−")


def _seg(id_: str, labels: Sequence[str], value: int, name: str) -> str:
    btn = "".join(
        f"<button type='button' data-i='{k}' aria-pressed='{str(k == value).lower()}'>{_e(t)}</button>"
        for k, t in enumerate(labels)
    )
    return f"<div class='seg' role='group' aria-label='{_e(name)}' data-for='{id_}'>{btn}</div><input type='hidden' id='{id_}' value='{value}'>"


def _try_panel(data: Dict[str, object], med: float) -> str:
    g = data.get("slo_grid")
    if not g:
        return ""
    i0, j0 = TTFT_MULT.index(1.0), TPOT_MULT.index(1.0)
    peak = max(1, round(med * 10))
    ttft = [f"{_f(x):g} s" for x in g["ttft_s"]]  # type: ignore[index]
    tpot = [f"{_f(x) * 1000:.0f} ms" for x in g["tpot_s"]]  # type: ignore[index]
    return (
        "<div class='card panel'><h2>Try it</h2><p class='desc'>Other SLOs, each point simulated, and what a peak load "
        "needs. Everything updates as you change it.</p><div class='try'><div>"
        f"<div class='ctl'><div class='t'><span>TTFT SLO</span></div>{_seg('s-ttft', ttft, i0, 'TTFT SLO')}</div>"
        f"<div class='ctl'><div class='t'><span>TPOT SLO</span></div>{_seg('s-tpot', tpot, j0, 'TPOT SLO')}</div>"
        "<div class='big num'><span id='s-cap'></span><small>req/s</small></div>"
        "<div class='sub'><span id='s-ch'></span></div></div><div>"
        f"<div class='ctl'><div class='t'><span>Peak load</span><output id='p-peak-v'></output></div>"
        f"<input id='p-peak' type='range' min='1' max='{max(10, peak * 5)}' step='1' value='{peak}' "
        "aria-label='Peak request rate'></div>"
        "<div class='ctl'><div class='t'><span>Headroom</span><output id='p-head-v'></output></div>"
        "<input id='p-head' type='range' min='0' max='50' step='5' value='10' aria-label='Headroom percent'></div>"
        "<div class='ctl'><div class='t' style='align-items:center'><span>GPU $ per hour</span>"
        "<input id='p-cost' type='number' min='0' step='0.1' value='2' aria-label='Price of one GPU-hour'></div></div>"
        "<div class='big num'><span id='p-rep'></span><small>replicas</small></div>"
        "<div class='sub'><span id='p-usd'></span> per 1M output tokens · <span id='p-low'></span></div></div></div></div>"
    )


def _knob_chart(knobs: List[Dict[str, object]], cap: float) -> str:
    groups: Dict[str, List[Dict[str, object]]] = {}
    for k in knobs:
        groups.setdefault(str(k["group"]), []).append(k)
    W, row, gap, left, right = 1060, 28, 22, 300, 64
    n_rows = len(knobs)
    H = row * n_rows + gap * len(groups) + 26
    chs = [_f(k["change"]) for k in knobs]
    step = 0.1 if max(map(abs, chs + [0.0])) <= 0.6 else 0.2
    hi = min(2.0, max(step, math.ceil(max(chs + [0.0]) / step - 1e-9) * step))
    lo = max(-1.0, min(-step, math.floor(min(chs + [0.0]) / step + 1e-9) * step))
    sc = (W - left - right) / (hi - lo)
    x0 = left - lo * sc
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Predicted capacity change for each knob">']
    ticks = [round(lo + step * k, 6) for k in range(int(round((hi - lo) / step)) + 1)]
    if len(ticks) > 9:
        ticks = [t for t in ticks if round(t / step) % 2 == 0]
    for t in ticks:
        x = x0 + t * sc
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="4" y2="{H - 22}" stroke="var(--{"axis" if t == 0 else "grid"})"/>'
                   f'<text x="{x:.1f}" y="{H - 6}" text-anchor="middle" class="faint">{_pct(t)}</text>')  # fmt: skip
    y = 0.0
    for g, items in groups.items():
        out.append(f'<text x="0" y="{y + 15:.1f}" class="grp">{_e(g)}</text>')
        y += gap
        for k in sorted(items, key=lambda k: -_f(k["change"])):
            ch = _f(k["change"])
            c = max(lo, min(hi, ch))
            w = abs(c) * sc
            zero = abs(ch) < 0.005
            color = "var(--zero)" if zero else "var(--gain)" if ch > 0 else "var(--loss)"
            x = x0 if c >= 0 else x0 - w
            tt = f"{k['label']}|{_f(k['capacity']):.2f} req/s|{_pct(ch)} vs {cap:.2f} req/s now"
            out.append(f'<g class="hit" data-tip="{_e(tt)}"><rect class="rowbg" x="-8" y="{y:.1f}" width="{W + 8}" '
                       f'height="{row}" rx="6" fill="transparent"/>'
                       f'<text x="16" y="{y + 18:.1f}">{_e(k["label"])}</text>')  # fmt: skip
            if zero:
                out.append(f'<circle cx="{x0:.1f}" cy="{y + row / 2:.1f}" r="3.5" fill="var(--zero)"/>'
                           f'<text x="{x0 + 10:.1f}" y="{y + 18:.1f}" class="muted">no change</text></g>')  # fmt: skip
            else:
                r = min(4.0, w / 2)
                # rounded at the data end only, square on the zero line
                if c >= 0:
                    d = (f"M{x0:.1f},{y + 7:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{14 - 2 * r:.1f}"
                         f"a{r},{r} 0 0 1 -{r},{r}h-{w - r:.1f}z")  # fmt: skip
                else:
                    d = (f"M{x0:.1f},{y + 7:.1f}h-{w - r:.1f}a{r},{r} 0 0 0 -{r},{r}v{14 - 2 * r:.1f}"
                         f"a{r},{r} 0 0 0 {r},{r}h{w - r:.1f}z")  # fmt: skip
                lx = x0 + c * sc + (8 if c >= 0 else -8)
                out.append(f'<path class="bar" d="{d}" fill="{color}"/><text x="{lx:.1f}" y="{y + 18:.1f}" '
                           f'text-anchor="{"start" if c >= 0 else "end"}" style="font-weight:600">{_pct(ch)}</text></g>')  # fmt: skip
            y += row
    out.append("</svg>")
    return "".join(out)


def _ramp(t: float) -> Tuple[str, str]:
    """Fill and ink of a heatmap cell: CSS variables, so dark mode gets its own ramp."""
    i = max(0, min(len(_SEQ) - 1, int(round(t * (len(_SEQ) - 1)))))
    return f"var(--q{i})", f"var(--qi{i})"


def _heatmap(heat: List[Dict[str, float]], spec: Dict[str, float], best: Dict[str, float]) -> str:
    cw, ch, left, top = 112, 40, 64, 24
    W, H = left + cw * len(MBT_GRID), top + ch * len(SEQS_GRID) + 28
    vals = [h["capacity"] for h in heat]
    lo, hi = min(vals), max(vals)
    out = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Predicted capacity by batch cap and token budget">'
    ]
    for j, b in enumerate(MBT_GRID):
        out.append(f'<text x="{left + cw * j + cw / 2}" y="{top - 9}" text-anchor="middle" class="muted">{b}</text>')
    for i, n in enumerate(SEQS_GRID):
        out.append(f'<text x="{left - 12}" y="{top + ch * i + ch / 2 + 4}" text-anchor="end" class="muted">{n}</text>')
    for h in heat:
        i, j = SEQS_GRID.index(int(h["max_num_seqs"])), MBT_GRID.index(int(h["max_num_batched_tokens"]))
        fill, ink = _ramp((h["capacity"] - lo) / (hi - lo) if hi > lo else 1.0)
        x, y = left + cw * j, top + ch * i
        cur = (
            h["max_num_seqs"] == spec["max_num_seqs"] and h["max_num_batched_tokens"] == spec["max_num_batched_tokens"]
        )
        is_best = h is best
        tag = " · yours" if cur else ""
        tag += " · best" if is_best else ""
        tt = (f'--max-num-seqs {h["max_num_seqs"]:.0f}, --max-num-batched-tokens {h["max_num_batched_tokens"]:.0f}|'
              f'{h["capacity"]:.2f} req/s{tag}')  # fmt: skip
        out.append(f'<g class="cell" data-tip="{_e(tt)}"><rect class="c" x="{x + 1.5}" y="{y + 1.5}" width="{cw - 3}" '
                   f'height="{ch - 3}" rx="6" fill="{fill}"/>')  # fmt: skip
        if cur:
            out.append(f'<rect x="{x + 1.5}" y="{y + 1.5}" width="{cw - 3}" height="{ch - 3}" rx="6" fill="none" '
                       'stroke="var(--text-primary)" stroke-width="2" stroke-dasharray="4 3"/>')  # fmt: skip
        label = f"{h['capacity']:.2f}"
        weight = "700" if is_best else "500"
        out.append(f'<text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" style="fill:{ink};font-weight:{weight}">'
                   f'{label}{" ★" if is_best else ""}</text></g>')  # fmt: skip
    out.append(f'<text x="{left + cw * len(MBT_GRID) / 2}" y="{H - 4}" text-anchor="middle" class="faint">'
               "--max-num-batched-tokens</text>")  # fmt: skip
    out.append(f'<text x="10" y="{top + ch * len(SEQS_GRID) / 2}" text-anchor="middle" class="faint" '
               f'transform="rotate(-90 10 {top + ch * len(SEQS_GRID) / 2})">--max-num-seqs</text></svg>')  # fmt: skip
    grad = ",".join(f"var(--q{k})" for k in range(len(_SEQ)))
    out.append(f'<div class="scale"><span>{lo:.2f}</span><span class="bar" style="background:linear-gradient(90deg,{grad})">'
               f'</span><span>{hi:.2f} req/s</span><span style="margin-left:auto">'
               '<span style="display:inline-block;width:14px;height:10px;border:1.5px dashed var(--text-primary);'
               'border-radius:3px;vertical-align:-1px;margin-right:6px"></span>your config</span></div>')  # fmt: skip
    return "".join(out)


def _nice_ticks(vmax: float, n: int = 4) -> List[float]:
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [step * k for k in range(int(math.ceil(vmax / step)) + 1)]


def _burst_chart(burst: List[Dict[str, float]]) -> str:
    W, H, lm, rm, tm, bm = 440, 330, 40, 18, 28, 30
    xs = [p["cv"] for p in burst]
    ys = [p["capacity"] for p in burst]
    ticks = _nice_ticks(max(ys) * 1.15 or 1.0)
    ymax = ticks[-1]
    X = lambda v: lm + (v - min(xs)) / (max(xs) - min(xs) or 1) * (W - lm - rm)  # noqa: E731
    Y = lambda v: tm + (1 - v / ymax) * (H - tm - bm)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Predicted capacity vs burstiness">']
    for v in ticks:
        out.append(f'<line x1="{lm}" x2="{W - rm}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--grid)"/>'
                   f'<text x="{lm - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" class="faint">{v:g}</text>')  # fmt: skip
    base = ys[xs.index(1.0)] if 1.0 in xs else ys[0]
    area = f"M{X(xs[0]):.1f},{Y(0):.1f} " + " ".join(f"L{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs, ys))
    area += f" L{X(xs[-1]):.1f},{Y(0):.1f}Z"
    out.append(f'<path d="{area}" fill="var(--band)"/>')
    out.append(
        f'<line x1="{lm}" x2="{W - rm}" y1="{Y(base):.1f}" y2="{Y(base):.1f}" stroke="var(--axis)" stroke-dasharray="3 3"/>'
    )
    pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs, ys))
    out.append(f'<polyline points="{pts}" fill="none" stroke="var(--s1)" stroke-width="2" stroke-linejoin="round"/>')
    for k, (x, y) in enumerate(zip(xs, ys)):
        rel = y / base - 1
        lab = "Poisson" if x == 1.0 else _pct(rel)
        tt = (
            f"CV {x:g}"
            + (" (Poisson)" if x == 1.0 else "")
            + f"|{y:.2f} req/s"
            + ("" if x == 1.0 else f"|{_pct(rel)} vs Poisson")
        )
        anchor = "start" if k == 0 else "end" if k == len(xs) - 1 else "middle"
        dx = 4 if k == 0 else -4 if k == len(xs) - 1 else 0
        out.append(f'<g data-tip="{_e(tt)}"><circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="14" fill="transparent"/>'
                   f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4.5" fill="var(--s1)" stroke="var(--surface-1)" stroke-width="2"/>'
                   f'<text x="{X(x) + dx:.1f}" y="{Y(y) - 11:.1f}" text-anchor="{anchor}" style="font-weight:600">{lab}</text>'
                   f'<text x="{X(x):.1f}" y="{H - 8}" text-anchor="{anchor}" class="muted">CV {x:g}</text></g>')  # fmt: skip
    out.append("</svg>")
    return "".join(out)


_MODEL_COLOR = {"7B": "var(--s1)", "1.5B": "var(--s2)", "0.5B": "var(--s3)", "Llama-3-8B": "var(--s4)"}


def _validation_chart(points: List[Dict[str, object]]) -> str:
    S, pad = 400, 44
    lg = lambda v: math.log10(max(v, 1e-3))  # noqa: E731
    allv = [_f(p["predicted"]) for p in points] + [_f(p["measured"]) for p in points]
    lo, hi = lg(min(allv) / 1.5), lg(max(allv) * 1.3)
    P = lambda v: pad + (lg(v) - lo) / (hi - lo) * (S - pad - 10)  # noqa: E731
    Q = lambda v: S - pad - (lg(v) - lo) / (hi - lo) * (S - pad - 10)  # noqa: E731
    a, b = 10**lo, 10**hi
    out = [f'<svg viewBox="0 0 {S} {S}" width="100%" role="img" aria-label="Twin prediction vs measured capacity">']
    for v in (1, 2, 5, 10, 20, 50, 100, 200, 500):
        if a <= v <= b:
            out.append(f'<line x1="{P(v):.1f}" x2="{P(v):.1f}" y1="10" y2="{S - pad}" stroke="var(--grid)"/>'
                       f'<line x1="{pad}" x2="{S - 10}" y1="{Q(v):.1f}" y2="{Q(v):.1f}" stroke="var(--grid)"/>'
                       f'<text x="{P(v):.1f}" y="{S - pad + 16}" text-anchor="middle" class="faint">{v}</text>'
                       f'<text x="{pad - 7}" y="{Q(v) + 4:.1f}" text-anchor="end" class="faint">{v}</text>')  # fmt: skip
    band = [(a, a * 1.15), (b, b * 1.15), (b, b * 0.85), (a, a * 0.85)]
    out.append('<polygon points="' + " ".join(f"{P(x):.1f},{Q(y):.1f}" for x, y in band) + '" fill="var(--band)"/>')
    out.append(
        f'<line x1="{P(a):.1f}" y1="{Q(a):.1f}" x2="{P(b):.1f}" y2="{Q(b):.1f}" stroke="var(--axis)" stroke-dasharray="4 3"/>'
    )
    out.append(
        f'<text x="{P(b * 0.62):.1f}" y="{Q(b * 0.62 * 1.15) - 6:.1f}" text-anchor="end" class="faint">±15%</text>'
    )
    out.append(f'<text x="{(pad + S) / 2}" y="{S - 6}" text-anchor="middle" class="muted">measured req/s</text>')
    out.append(f'<text x="10" y="{(S - pad) / 2}" text-anchor="middle" class="muted" '
               f'transform="rotate(-90 10 {(S - pad) / 2})">predicted before measuring</text>')  # fmt: skip
    for p in points:
        pr, me = _f(p["predicted"]), _f(p["measured"])
        tt = (
            f"{p['key']} · {p['model']} {p['scenario']}|predicted {pr:.2f}, measured {me:.2f}|error {_pct(pr / me - 1)}"
        )
        out.append(f'<g data-tip="{_e(tt)}"><circle cx="{P(me):.1f}" cy="{Q(pr):.1f}" r="13" fill="transparent"/>'
                   f'<circle cx="{P(me):.1f}" cy="{Q(pr):.1f}" r="5.5" fill="{_MODEL_COLOR.get(str(p["model"]), "var(--s1)")}" '
                   'stroke="var(--surface-1)" stroke-width="2"/></g>')  # fmt: skip
    out.append("</svg>")
    return "".join(out)


_LOGO = (
    '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><rect width="18" height="18" rx="5" '
    'fill="var(--accent)"/><path d="M4 12.5h2.2V9H4zM7.9 12.5h2.2V6H7.9zM11.8 12.5H14V4h-2.2z" fill="#fff"/></svg>'
)


# Line icons drawn for kvscope on a 24-unit grid (stroke 1.8, round joins), coloured by currentColor.
_ICONS = {
    "gauge": '<path d="M4 16a8 8 0 1 1 16 0"/><path d="M12 16l4.2-4.6"/><circle cx="12" cy="16" r="1.4" fill="currentColor"/>',
    "funnel": '<path d="M4 5h16l-6.2 7.4V18l-3.6 2v-7.6z"/>',
    "sliders": '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
    "wave": '<path d="M3 12h3l2.2-6 3.6 12 3.2-9 2 3H21"/>',
    "server": '<rect x="4" y="4" width="16" height="7" rx="2"/><rect x="4" y="13" width="16" height="7" rx="2"/><path d="M8 7.5h.01M8 16.5h.01"/>',
    "bolt": '<path d="M13 3L5 13.5h6L10 21l8-10.5h-6z"/>',
    "dial": '<circle cx="12" cy="12" r="8"/><path d="M12 12V7M12 12l3.5 2"/>',
    "grid": '<rect x="4" y="4" width="7" height="7" rx="1.6"/><rect x="13" y="4" width="7" height="7" rx="1.6"/><rect x="4" y="13" width="7" height="7" rx="1.6"/><rect x="13" y="13" width="7" height="7" rx="1.6"/>',
    "seal": '<path d="M12 3l7 3v5.5c0 4.3-3 7.6-7 9.5-4-1.9-7-5.2-7-9.5V6z"/><path d="M9 12l2.2 2.2L15.5 10"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5"/><circle cx="12" cy="7.6" r=".9" fill="currentColor" stroke="none"/>',
    "cache": '<ellipse cx="12" cy="6" rx="7" ry="2.6"/><path d="M5 6v12c0 1.4 3.1 2.6 7 2.6s7-1.2 7-2.6V6M5 12c0 1.4 3.1 2.6 7 2.6s7-1.2 7-2.6"/>',
    "play": '<path d="M8 5.5v13l10.5-6.5z"/>',
    "queue": '<path d="M5 7h14M5 12h14M5 17h9"/>',
    "loop": '<path d="M20 12a8 8 0 1 1-2.3-5.7"/><path d="M20 4v4.5h-4.5"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12.2l2.7 2.7L16.2 9.4"/>',
}


def _icon(name: str, cls: str = "ic") -> str:
    return (f"<svg class='{cls}' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.8' "
            f"stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>{_ICONS[name]}</svg>")  # fmt: skip


_PANEL_ICON = {"What limits it": "bolt", "What each knob is worth": "dial", "Try it": "sliders",
               "Batch cap × token budget": "grid", "Bursty traffic": "wave", "How far to trust it": "seal"}  # fmt: skip


def _disclose(page: str) -> str:
    """Put each panel's explanation behind an info button next to its title."""

    def rep(m: "re.Match[str]") -> str:
        title, desc = m.group(1), m.group(2)
        return (f"<div class='ph'>{_icon(_PANEL_ICON.get(title, 'info'), 'pi')}<h2>{title}</h2>"
                f"<button class='infob' type='button' aria-expanded='false' aria-label='About this'>{_icon('info')}</button></div>"
                f"<p class='desc' hidden>{desc}</p>")  # fmt: skip

    return re.sub(r"<h2>(.*?)</h2><p class='desc'>(.*?)</p>", rep, page, flags=re.S)


_DISCLOSE_JS = """
document.addEventListener('click',e=>{const b=e.target.closest('.infob');if(b){const d=b.parentElement.nextElementSibling;
 const o=d.hidden;d.hidden=!o;b.setAttribute('aria-expanded',o);return}
 const t=e.target.closest('.kpi[aria-expanded]');if(t)t.setAttribute('aria-expanded',t.getAttribute('aria-expanded')!=='true')});
document.addEventListener('keydown',e=>{const t=e.target.closest&&e.target.closest('.kpi[aria-expanded]');
 if(t&&(e.key==='Enter'||e.key===' ')){e.preventDefault();t.click()}});
"""


def render_html(data: Dict[str, object]) -> str:
    cap = data["capacity"]  # type: ignore[index]
    slo = data["slo"]  # type: ignore[index]
    spec = data["spec"]  # type: ignore[index]
    best = data["best_config"]  # type: ignore[index]
    knobs = list(data["knobs"])  # type: ignore[call-overload]
    val = list(data["validation"])  # type: ignore[call-overload]
    burst = list(data["burstiness"])  # type: ignore[call-overload]
    med = _f(cap["median"])  # type: ignore[index]
    errs = [abs(_f(p["predicted"]) / _f(p["measured"]) - 1) for p in val]
    within = sum(e <= 0.15 for e in errs)
    n_cal = int(cap["calibrations"])  # type: ignore[index]
    rng = f"{_f(cap['low']):.2f}–{_f(cap['high']):.2f} across {n_cal} calibrations" if n_cal > 1 else "1 calibration"  # type: ignore[index]
    iv = data.get("interval_80")
    if iv:
        rng = f"80% interval {_f(iv[0]):.2f}–{_f(iv[1]):.2f}"  # type: ignore[index]
    corr = _f(data.get("correction", 1.0))
    corr_txt = (
        f"; every number here is corrected by ×{corr:.3f}, the twin's median error on them" if corr != 1.0 else ""
    )
    gain = _f(best["capacity"]) / med - 1 if med else 0.0  # type: ignore[index]
    is_cur = (
        best["max_num_seqs"] == spec["max_num_seqs"]
        and best["max_num_batched_tokens"] == spec["max_num_batched_tokens"]
    )  # type: ignore[index]
    base_b = next((_f(p["capacity"]) for p in burst if _f(p["cv"]) == 1.0), _f(burst[0]["capacity"]))
    worst = min(burst, key=lambda p: _f(p["capacity"]))
    loss = _f(worst["capacity"]) / base_b - 1 if base_b else 0.0
    bn_label, bn_foot = _BOTTLENECK.get(str(data.get("bottleneck", "unknown")), _BOTTLENECK["unknown"])

    if is_cur or gain < 0.02:
        best_value, best_foot = "Already best", "on the batch cap × token budget grid"
        best_txt = "Your config is already the best on this grid."
    elif gain < MIN_CLEAR_GAIN:
        best_value = "No clear win"
        best_foot = f"best on the grid {_pct(gain)}, inside the twin's ~9% error"
        best_txt = (f"The best cell is {_pct(gain)} over yours, inside the twin's error: measured, a predicted "
                    "+5% on 7B came out −3%. Not worth a restart without <code>kvscope tune</code>.")  # fmt: skip
    else:
        best_value = f'<span class="pos">{_pct(gain)}</span>'
        moves = []
        if best["max_num_seqs"] != spec["max_num_seqs"]:  # type: ignore[index]
            moves.append(f"max-num-seqs {spec['max_num_seqs']} → {best['max_num_seqs']:.0f}")  # type: ignore[index]
        if best["max_num_batched_tokens"] != spec["max_num_batched_tokens"]:  # type: ignore[index]
            moves.append(f"batched-tokens {spec['max_num_batched_tokens']} → {best['max_num_batched_tokens']:.0f}")  # type: ignore[index]
        best_foot = f"{_f(best['capacity']):.2f} req/s with " + _e(", ".join(moves))  # type: ignore[index]
        best_txt = (f'Best: <code>--max-num-seqs {best["max_num_seqs"]:.0f} --max-num-batched-tokens '
                    f'{best["max_num_batched_tokens"]:.0f}</code>, {_f(best["capacity"]):.2f} req/s ({_pct(gain)}). '
                    "Confirm with <code>kvscope tune</code> before switching.")  # type: ignore[index]  # fmt: skip

    chips = [
        ("Workload", data["workload"]),
        ("SLO", f"TTFT ≤ {slo['ttft_s']:g}s · TPOT ≤ {slo['tpot_s'] * 1000:g}ms · {slo['target']:.0%} of requests"),  # type: ignore[index]
        ("Engine", f"max-num-seqs {spec['max_num_seqs']} · max-num-batched-tokens {spec['max_num_batched_tokens']}"),  # type: ignore[index]
        ("KV cache", f"{_f(spec['kv_tokens']):,.0f} tokens"),  # type: ignore[index]
    ]
    diag_rows = "".join(
        f'<span class="dot{" caution" if str(x).startswith("Caution") else ""}"></span><span>{_e(x)}</span>'
        for x in data["diagnosis"]  # type: ignore[union-attr]
    )
    vrows = "".join(
        f'<tr><td><span class="sw" style="background:{_MODEL_COLOR.get(str(p["model"]))}"></span>{_e(p["key"])}</td>'
        f'<td>{_e(p["model"])} · {_e(p["scenario"])}</td><td class="num">{_f(p["predicted"]):.2f}</td>'
        f'<td class="num">{_f(p["measured"]):.2f}</td><td class="num">{_pct(_f(p["predicted"]) / _f(p["measured"]) - 1)}</td></tr>'
        for p in val
    )
    blob = json.dumps(data).replace("</", "<\\/")  # safe inside <script>
    seen = list(dict.fromkeys(str(p["model"]) for p in val))
    legend = "".join(f"<span><i style='background:{_MODEL_COLOR.get(m, 'var(--s1)')}'></i>{_e(m)}</span>" for m in seen)
    setup = "".join(
        f"<div class='row'><span class='k'>{_e(k)}</span><span class='v'>{_e(v)}</span></div>" for k, v in chips
    )

    def kpi(
        kind: str, icon: str, lc: str, label: str, value: str, foot: str, text: bool = False, tap: bool = True
    ) -> str:
        more = " role='button' tabindex='0' aria-expanded='false'" if tap else ""
        hint = _icon("info", "ic hint") if tap else ""
        return (f"<div class='kpi {kind}' style='--lc:{lc}'{more}>{hint}<div class='label'>{_icon(icon)}{label}</div>"
                f"<div class='value{' text' if text else ''}'>{value}</div><div class='foot'>{foot}</div></div>")  # fmt: skip

    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1,viewport-fit=cover'>",
        "<meta name='color-scheme' content='light dark'>",
        f"<title>{_e(data['model'])} · kvscope twin report</title><style>{_CSS}</style></head>",
        "<body class='viz-root'><div id='tip'></div>",
        f"<div class='nav'><div class='in'><span class='brand'>{_LOGO}kvscope</span><span class='grow'></span>"
        f"<span class='badge'>Simulated<span class='more'> · confirm with <code>kvscope tune</code></span></span>"
        f"<span class='ver'>v{_e(data['kvscope_version'])}</span>"
        "<button class='theme' id='theme' type='button' aria-label='Switch light or dark'>◐</button></div></div><div class='page'>",
        "<div class='eyebrow'>Twin report</div>",
        f"<h1>{_e(data['model'])}</h1>",
        "<div class='kpis hero-tiles'>",
        kpi("tint", "gauge", "#fff", "Sustainable rate", f"{med:.2f}<small>req/s</small>", _e(rng), tap=False),
        kpi("solid", "funnel", "var(--indigo)", "Bottleneck", _e(bn_label), _e(bn_foot), True),
        kpi("solid", "sliders", "var(--green)", "Best config", best_value, best_foot, is_cur or gain < MIN_CLEAR_GAIN),
        kpi(
            "glass",
            "wave",
            "var(--wall-ink)",
            "Bursty traffic",
            f"<span class='{'neg' if loss < -0.005 else ''}'>{_pct(loss)}</span>",
            f"at inter-arrival CV {_f(worst['cv']):g}: {_f(worst['capacity']):.2f} req/s vs Poisson",
        ),
        "</div>",
        "<div class='section'>Setup</div>",
        f"<div class='card list'>{setup}</div>",
        "<div class='section'>Why</div>",
        "<div class='card panel'><h2>What limits it</h2><p class='desc'>Simulated at the predicted capacity and 15% above it.</p>"
        f"<div class='diag'>{diag_rows}</div></div>",
        "<div class='section'>What to change</div>",
        "<div class='card panel'><h2>What each knob is worth</h2>"
        f"<p class='desc'>Predicted change in sustainable rate, one change at a time, from {med:.2f} req/s.</p>"
        f"<div class='scroll'>{_knob_chart(knobs, med)}</div></div>",
        "<div style='height:14px'></div>" if data.get("slo_grid") else "",
        _try_panel(data, med),
        "<div style='height:14px'></div><div class='grid2'>",
        "<div class='card panel'><h2>Batch cap × token budget</h2>"
        f"<p class='desc'>Predicted req/s for {len(SEQS_GRID) * len(MBT_GRID)} configs, none of them started. {best_txt}</p>"
        f"<div class='scroll'>{_heatmap(data['heatmap'], spec, best)}</div></div>",  # type: ignore[arg-type]
        "<div class='card panel'><h2>Bursty traffic</h2><p class='desc'>Same mean rate, burstier arrivals. Production LLM "
        "traffic has inter-arrival CV of 2–4. Read this as an upper bound: measured on A800s, bursts "
        "cost less than the twin predicts (7B 1024/256 at CV 3: −54% predicted, −37% measured; three "
        "other scenarios lost 0–2% where it predicted 9–29%).</p>"
        f"{_burst_chart(burst)}</div>",
        "</div>",
        "<div class='section'>Trust</div>",
        "<div class='card panel'><h2>How far to trust it</h2><p class='desc'>Predictions committed before measuring, "
        f"then measured: {_e(str(data.get('trust', '')))}. They set the 80% interval above"
        f"{_e(corr_txt)}.</p>"
        "<div class='valwrap'><div>"
        f"<div class='legend'>{legend}<span>shaded: within ±15%</span></div>"
        f"{_validation_chart(val)}</div><div>"
        f"<div class='stats'><div class='stat'><div class='v'>{statistics.mean(errs):.1%}</div><div class='l'>mean absolute error</div></div>"
        f"<div class='stat'><div class='v'>{within}/{len(val)}</div><div class='l'>within ±15%</div></div></div>"
        "<table><tr><th>key</th><th>scenario</th><th class='num'>pred.</th><th class='num'>meas.</th><th class='num'>err</th></tr>"
        f"{vrows}</table></div></div></div>",
        "<p class='note'>Every number on this page except the validation points is a simulation of this server by the "
        "kvscope twin, calibrated in a few minutes through the server's API and /metrics. Against Vidur on Llama-3-8B, "
        "pre-registered: 10.0% vs 13.0% mean error. All pre-registered checks, including the ones that failed, are in "
        "docs/validation.</p>",
        f"<script type='application/json' id='kvscope-data'>{blob}</script>",
        f"<script>{_JS}{_DISCLOSE_JS}</script></div></body></html>",
    ]
    return _disclose("".join(parts))
