"""`kvscope twin report`: one self-contained HTML page of what the twin knows about a server.

From calibrations of one server (no load beyond the 2-minute calibration) it answers:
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
import statistics
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from kvscope import __version__
from kvscope.tune import Workload
from kvscope.twin import EngineSpec, TwinModel, cpu_regime_warning, predict_many, simulate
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
    bottleneck is kv_memory, batch_limit, decode_compute, prefill_compute or unknown."""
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
    elif tpot_miss and not ttft_miss:
        out.append(f"Just above it decode steps get too slow with ~{over.mean_running:.0f} running "
                   f"(p90 TPOT {over.tpot_p90 * 1000:.0f}ms > {slo_tpot * 1000:g}ms): decode compute is the "
                   "limit. No flag fixes that; a faster GPU, a smaller model or a looser TPOT SLO does.")  # fmt: skip
        key = "decode_compute"
    elif ttft_miss:
        out.append(f"Just above it the first token comes too late (p90 TTFT {over.ttft_p90:.2f}s > {slo_ttft:g}s): "
                   "prefill work queues. Shorter prompts, prefix caching or a looser TTFT SLO buy capacity.")  # fmt: skip
        key = "prefill_compute"
    warn = cpu_regime_warning(m, spec, workload, cap, slo_ttft, slo_tpot)
    if warn:
        out.append("Caution: " + warn)
    return key, out


# ----------------------------------------------------------------------------- HTML

_CSS = """
*{box-sizing:border-box}
.viz-root{color-scheme:light;
--bg:#f7f7f5;--surface-1:#ffffff;--surface-2:#f3f3f1;--border:#e6e6e3;--border-strong:#d4d4d0;
--text-primary:#191919;--text-secondary:#666666;--text-tertiary:#8f8f8f;
--grid:#ececea;--axis:#c9c9c5;--s1:#257de0;--s2:#f47230;--s3:#00b894;
--gain:#257de0;--loss:#ec4647;--zero:#c9c9c5;--band:rgba(37,125,224,.08);--accent:#257de0;
--tip-bg:#191919;--tip-fg:#f5f5f5;--shadow:0 1px 2px rgba(0,0,0,.04),0 1px 1px rgba(0,0,0,.02);
--crit:#dc3c3d;--good:#0aac23;
margin:0;background:var(--bg);color:var(--text-primary);
font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
-webkit-font-smoothing:antialiased;font-feature-settings:"tnum" 1,"cv11" 1}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--bg:#111111;--surface-1:#191919;--surface-2:#202020;--border:#2a2a2a;--border-strong:#3a3a3a;
--text-primary:#efefef;--text-secondary:#9c9c9c;--text-tertiary:#777777;--grid:#262626;--axis:#444444;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--gain:#338ced;--loss:#eb6263;--zero:#4a4a4a;
--band:rgba(51,140,237,.12);--accent:#338ced;--tip-bg:#efefef;--tip-fg:#191919;--shadow:none}}
.page{max-width:1120px;margin:0 auto;padding:28px 28px 56px}
.topbar{display:flex;align-items:center;gap:10px;color:var(--text-secondary);font-size:12.5px}
.brand{display:flex;align-items:center;gap:8px;font-weight:600;color:var(--text-primary);font-size:13px}
.brand svg{display:block}
.pill{border:1px solid var(--border-strong);border-radius:999px;padding:1px 9px;font-size:11.5px;
color:var(--text-secondary);background:var(--surface-1)}
.pill.warn{border-color:transparent;background:var(--surface-2)}
.grow{flex:1}
h1{font-size:26px;letter-spacing:-.02em;font-weight:650;margin:22px 0 10px}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{display:inline-flex;gap:6px;align-items:baseline;background:var(--surface-1);border:1px solid var(--border);
border-radius:7px;padding:3px 9px;font-size:12.5px}
.chip b{font-weight:500;color:var(--text-tertiary);font-size:11px;text-transform:uppercase;letter-spacing:.04em}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:22px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;box-shadow:var(--shadow)}
.kpi{padding:16px 18px 15px}
.kpi .label{font-size:11.5px;color:var(--text-secondary);text-transform:uppercase;letter-spacing:.05em;font-weight:500}
.kpi .value{font-size:30px;font-weight:650;letter-spacing:-.02em;margin-top:6px;line-height:1.1;white-space:nowrap}
.kpi .value small{font-size:14px;font-weight:500;color:var(--text-secondary);letter-spacing:0;margin-left:3px}
.kpi .value.text{font-size:21px;padding-top:6px}
.kpi .foot{font-size:12.5px;color:var(--text-secondary);margin-top:6px}
.neg{color:var(--loss)}.pos{color:var(--gain)}
.grid2{display:grid;grid-template-columns:3fr 2fr;gap:12px;margin-top:12px}
.panel{padding:18px 20px 16px;margin-top:12px}
.try{display:grid;grid-template-columns:1fr 1fr;gap:28px}
.ctl{display:grid;grid-template-columns:110px 1fr 74px;align-items:center;gap:10px;margin:8px 0;font-size:12.5px;color:var(--text-secondary)}
.ctl output,.ctl b{color:var(--text-primary);font-variant-numeric:tabular-nums;text-align:right;font-weight:600}
.ctl input[type=range]{width:100%;accent-color:var(--accent)}
.ctl input[type=number]{width:70px;padding:3px 6px;border:1px solid var(--border-strong);border-radius:6px;background:var(--surface-2);color:var(--text-primary)}
.big{font-size:30px;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.big small{font-size:13px;color:var(--text-secondary);font-weight:500;margin-left:4px}
.sub{font-size:12.5px;color:var(--text-secondary);margin-top:2px}
.grid2 .panel{margin-top:0}
.panel h2{font-size:14.5px;font-weight:600;margin:0;letter-spacing:-.005em}
.panel .desc{font-size:12.5px;color:var(--text-secondary);margin:3px 0 14px}
.diag{display:grid;grid-template-columns:auto 1fr;gap:6px 14px;align-items:start;font-size:13.5px}
.diag .dot{width:7px;height:7px;border-radius:50%;background:var(--accent);margin-top:7px}
.diag .dot.caution{background:var(--crit)}
svg{display:block;overflow:visible}
svg text{fill:var(--text-primary);font-size:12px;font-family:inherit}
svg .muted{fill:var(--text-secondary)}svg .faint{fill:var(--text-tertiary);font-size:11px}
svg .grp{fill:var(--text-tertiary);font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;font-weight:600}
.hit:hover .bar{filter:brightness(1.08)}.hit:hover .rowbg{fill:var(--surface-2)}
.cell:hover rect.c{stroke:var(--text-primary);stroke-width:1.5}
.legend{display:flex;gap:14px;font-size:12px;color:var(--text-secondary);align-items:center;flex-wrap:wrap}
.legend i{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
.scale{display:flex;align-items:center;gap:8px;font-size:11.5px;color:var(--text-secondary);margin-top:10px}
.scale .bar{height:8px;width:160px;border-radius:4px}
.valwrap{display:grid;grid-template-columns:minmax(0,420px) 1fr;gap:24px;align-items:start}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}
.stat{background:var(--surface-2);border-radius:9px;padding:10px 12px}
.stat .v{font-size:20px;font-weight:650}.stat .l{font-size:11.5px;color:var(--text-secondary)}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th{font-weight:500;color:var(--text-tertiary);text-align:left;font-size:11px;text-transform:uppercase;
letter-spacing:.04em;padding:0 8px 6px 0;border-bottom:1px solid var(--border)}
td{padding:6px 8px 6px 0;border-bottom:1px solid var(--border);vertical-align:top}
td:first-child,td.num{white-space:nowrap}
td.num,th.num{text-align:right}
td .sw{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:6px}
code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--surface-2);padding:1px 5px;border-radius:5px}
.foot{color:var(--text-tertiary);font-size:12px;margin-top:22px;line-height:1.6}
#tip{position:fixed;pointer-events:none;background:var(--tip-bg);color:var(--tip-fg);padding:7px 10px;
border-radius:8px;font-size:12px;line-height:1.45;opacity:0;transition:opacity .1s;max-width:300px;z-index:9;
box-shadow:0 4px 16px rgba(0,0,0,.18)}
#tip b{font-weight:600}
@media (max-width:860px){.kpis{grid-template-columns:repeat(2,1fr)}.grid2,.valwrap,.try{grid-template-columns:1fr}}
"""

_JS = """
const D=JSON.parse(document.getElementById('kvscope-data').textContent);
const $=id=>document.getElementById(id);
function fmt(x,d){return x.toLocaleString(undefined,{minimumFractionDigits:d,maximumFractionDigits:d})}
function slo(){const g=D.slo_grid;if(!g||!$('s-ttft'))return;const i=+$('s-ttft').value,j=+$('s-tpot').value;
 const c=g.capacity[i][j],base=D.capacity.median;$('s-ttft-v').textContent=fmt(g.ttft_s[i],2).replace(/\\.?0+$/,'')+' s';
 $('s-tpot-v').textContent=fmt(g.tpot_s[j]*1000,0)+' ms';$('s-cap').textContent=fmt(c,2);
 const ch=base?c/base-1:0;$('s-ch').textContent=(ch>=0?'+':'−')+fmt(Math.abs(ch)*100,0)+'% vs your SLOs';
 $('s-ch').className=ch>0.005?'pos':ch<-0.005?'neg':'';}
function plan(){if(!$('p-peak'))return;const cap=D.capacity.median,iv=D.interval_80,peak=+$('p-peak').value,
 h=+$('p-head').value/100,cost=+$('p-cost').value;$('p-peak-v').textContent=fmt(peak,0)+' req/s';
 $('p-head-v').textContent=fmt(h*100,0)+'%';const r=cap>0?Math.ceil(peak/(cap*(1-h))):0;
 const rl=iv?Math.ceil(peak/(iv[0]*(1-h))):r;$('p-rep').textContent=r;
 $('p-low').textContent=rl>r?'up to '+rl+' if capacity is at the low end of its 80% interval':'covers the 80% interval too';
 const tok=cap*D.output_len*3600;$('p-usd').textContent=cost>0&&tok>0?'$'+fmt(cost/tok*1e6,3):'—';}
['s-ttft','s-tpot'].forEach(id=>$(id)&&$(id).addEventListener('input',slo));
['p-peak','p-head','p-cost'].forEach(id=>$(id)&&$(id).addEventListener('input',plan));slo();plan();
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


def _try_panel(data: Dict[str, object], med: float) -> str:
    g = data.get("slo_grid")
    if not g:
        return ""
    i0, j0 = TTFT_MULT.index(1.0), TPOT_MULT.index(1.0)
    peak = max(1, round(med * 10))
    return (
        "<div class='card panel'><h2>Try it</h2><p class='desc'>Other SLOs (each point simulated), and what a peak "
        "load needs. Everything updates as you drag.</p><div class='try'><div>"
        f"<div class='ctl'><span>TTFT SLO</span><input id='s-ttft' type='range' min='0' max='{len(TTFT_MULT) - 1}' "
        f"step='1' value='{i0}' aria-label='TTFT SLO'><output id='s-ttft-v'></output></div>"
        f"<div class='ctl'><span>TPOT SLO</span><input id='s-tpot' type='range' min='0' max='{len(TPOT_MULT) - 1}' "
        f"step='1' value='{j0}' aria-label='TPOT SLO'><output id='s-tpot-v'></output></div>"
        "<div class='big'><span id='s-cap'></span><small>req/s sustainable</small></div>"
        "<div class='sub'><span id='s-ch'></span></div></div><div>"
        f"<div class='ctl'><span>Peak load</span><input id='p-peak' type='range' min='1' max='{max(10, peak * 5)}' "
        f"step='1' value='{peak}' aria-label='Peak request rate'><output id='p-peak-v'></output></div>"
        "<div class='ctl'><span>Headroom</span><input id='p-head' type='range' min='0' max='50' step='5' value='10' "
        "aria-label='Headroom percent'><output id='p-head-v'></output></div>"
        "<div class='ctl'><span>GPU $/hour</span><span></span><input id='p-cost' type='number' min='0' step='0.1' "
        "value='2' aria-label='Price of one GPU-hour'></div>"
        "<div class='big'><span id='p-rep'></span><small>replicas</small> "
        "<span id='p-usd' style='margin-left:18px'></span><small>per 1M output tokens</small></div>"
        "<div class='sub' id='p-low'></div></div></div></div>"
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
    i = max(0, min(len(_SEQ) - 1, int(round(t * (len(_SEQ) - 1)))))
    return _SEQ[i], ("#191919" if i < 7 else "#ffffff")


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
    grad = ",".join(_SEQ)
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


_MODEL_COLOR = {"7B": "var(--s1)", "1.5B": "var(--s2)", "0.5B": "var(--s3)"}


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
        ("workload", data["workload"]),
        ("SLO", f"TTFT ≤ {slo['ttft_s']:g}s · TPOT ≤ {slo['tpot_s'] * 1000:g}ms · {slo['target']:.0%} of requests"),  # type: ignore[index]
        ("engine", f"max-num-seqs {spec['max_num_seqs']} · max-num-batched-tokens {spec['max_num_batched_tokens']}"),  # type: ignore[index]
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
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>{_e(data['model'])} · kvscope twin report</title><style>{_CSS}</style></head>",
        "<body class='viz-root'><div id='tip'></div><div class='page'>",
        f"<div class='topbar'><span class='brand'>{_LOGO}kvscope</span><span class='pill'>twin report</span>"
        f"<span class='grow'></span><span class='pill warn'>Simulated · confirm with <code>kvscope tune</code></span>"
        f"<span>v{_e(data['kvscope_version'])}</span></div>",
        f"<h1>{_e(data['model'])}</h1>",
        "<div class='chips'>"
        + "".join(f"<span class='chip'><b>{_e(k)}</b>{_e(v)}</span>" for k, v in chips)
        + "</div>",
        "<div class='kpis'>",
        f"<div class='card kpi'><div class='label'>Sustainable rate</div><div class='value'>{med:.2f}<small>req/s</small></div>"
        f"<div class='foot'>{_e(rng)}</div></div>",
        f"<div class='card kpi'><div class='label'>Bottleneck</div><div class='value text'>{_e(bn_label)}</div>"
        f"<div class='foot'>{_e(bn_foot)}</div></div>",
        f"<div class='card kpi'><div class='label'>Best config</div><div class='value{' text' if is_cur or gain < MIN_CLEAR_GAIN else ''}'>"
        f"{best_value}</div><div class='foot'>{best_foot}</div></div>",
        f"<div class='card kpi'><div class='label'>Bursty traffic (CV {_f(worst['cv']):g})</div>"
        f"<div class='value'><span class='{'neg' if loss < -0.005 else ''}'>{_pct(loss)}</span></div>"
        f"<div class='foot'>at most; {_f(worst['capacity']):.2f} req/s vs Poisson</div></div>",
        "</div>",
        "<div class='card panel'><h2>What limits it</h2><p class='desc'>Simulated at the predicted capacity and 15% above it.</p>"
        f"<div class='diag'>{diag_rows}</div></div>",
        "<div class='card panel'><h2>What each knob is worth</h2>"
        f"<p class='desc'>Predicted change in sustainable rate, one change at a time, from {med:.2f} req/s.</p>"
        f"{_knob_chart(knobs, med)}</div>",
        _try_panel(data, med),
        "<div class='grid2'>",
        "<div class='card panel'><h2>Batch cap × token budget</h2>"
        f"<p class='desc'>Predicted req/s for {len(SEQS_GRID) * len(MBT_GRID)} configs, none of them started. {best_txt}</p>"
        f"{_heatmap(data['heatmap'], spec, best)}</div>",  # type: ignore[arg-type]
        "<div class='card panel'><h2>Bursty traffic</h2><p class='desc'>Same mean rate, burstier arrivals. Production LLM "
        "traffic has inter-arrival CV of 2–4. Read this as an upper bound: measured on A800s, bursts "
        "cost less than the twin predicts (7B 1024/256 at CV 3: −54% predicted, −37% measured; three "
        "other scenarios lost 0–2% where it predicted 9–29%).</p>"
        f"{_burst_chart(burst)}</div>",
        "</div>",
        "<div class='card panel'><h2>How far to trust it</h2><p class='desc'>Predictions committed before measuring, "
        f"then measured: {_e(str(data.get('trust', '')))}. They set the 80% interval above"
        f"{_e(corr_txt)}.</p>"
        "<div class='valwrap'><div>"
        "<div class='legend'><span><i style='background:var(--s1)'></i>7B</span><span><i style='background:var(--s2)'></i>1.5B"
        "</span><span><i style='background:var(--s3)'></i>0.5B</span><span>shaded: within ±15%</span></div>"
        f"{_validation_chart(val)}</div><div>"
        f"<div class='stats'><div class='stat'><div class='v'>{statistics.mean(errs):.1%}</div><div class='l'>mean absolute error</div></div>"
        f"<div class='stat'><div class='v'>{within}/{len(val)}</div><div class='l'>within ±15%</div></div></div>"
        "<table><tr><th>key</th><th>scenario</th><th class='num'>pred.</th><th class='num'>meas.</th><th class='num'>err</th></tr>"
        f"{vrows}</table></div></div></div>",
        "<p class='foot'>Every number on this page except the held-out points is a simulation of this server by the kvscope twin, "
        "calibrated in about two minutes through the server's API and /metrics. 0.5B models run CPU-paced near capacity, "
        "where the twin under-predicts by 8–25%. Three earlier held-out sets missed their bar; all four are in docs/validation.</p>",
        f"<script type='application/json' id='kvscope-data'>{blob}</script>",
        f"<script>{_JS}</script></div></body></html>",
    ]
    return "".join(parts)
