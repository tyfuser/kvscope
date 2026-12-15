"""The live web page `kvscope exporter` serves at /: one look at a running server.

It polls /api/state (Exporter.state) and draws, in the same style as `twin report`:
- a ring for the share of SLO capacity in use, from `--twin` calibrations, and the headroom
  left. Past 100% the ring laps itself, as Apple's activity rings do;
- widgets for the live request rate, KV cache, running and waiting requests, prefix hit
  rate and SLO shares, each with a ten-minute sparkline;
- kvscope's findings, in words.

No dependencies and no build step: one HTML string, served as is.
"""

from __future__ import annotations

from kvscope.report import _CSS, _LOGO

_LIVE_CSS = """
.kpis.six{grid-template-columns:repeat(3,minmax(0,1fr))}
@media (max-width:820px){.kpis.six{grid-template-columns:repeat(2,minmax(0,1fr))}}
.hero{display:grid;grid-template-columns:auto 1fr;gap:28px;align-items:center;padding:22px 24px}
.ring{position:relative;width:184px;height:184px}
.ring svg{transform:rotate(-90deg)}
.ring .c{position:absolute;inset:0;display:grid;place-content:center;text-align:center}
.ring .c b{font:700 34px/1 ui-rounded,"SF Pro Rounded",-apple-system,system-ui,sans-serif;letter-spacing:-.03em}
.ring .c span{font-size:13px;color:var(--text-secondary);margin-top:4px}
.ring circle{fill:none;stroke-linecap:round;transition:stroke-dashoffset .8s cubic-bezier(.2,.8,.2,1),stroke .4s}
.verdict{font-size:24px;font-weight:700;letter-spacing:-.025em}
.facts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:14px}
.fact{background:var(--surface-2);border-radius:14px;padding:10px 12px}
.fact .v{font:700 22px/1.1 ui-rounded,"SF Pro Rounded",-apple-system,system-ui,sans-serif;letter-spacing:-.02em}
.fact .l{font-size:12px;color:var(--text-secondary);margin-top:2px}
.w{padding:14px 16px 10px;display:flex;flex-direction:column;min-height:150px}
.w .label{display:flex;align-items:center;gap:7px;font-size:13px;font-weight:600;color:var(--text-secondary)}
.w .label i{width:20px;height:20px;border-radius:6px;display:inline-grid;place-items:center;color:#fff;font-style:normal;font-size:11px;font-weight:700}
.w .value{font:700 30px/1.1 ui-rounded,"SF Pro Rounded",-apple-system,system-ui,sans-serif;letter-spacing:-.03em;margin-top:8px}
.w .value small{font-size:14px;font-weight:600;color:var(--text-secondary);margin-left:4px;letter-spacing:0}
.w svg{margin-top:auto;width:100%;height:44px}
.status{display:inline-flex;align-items:center;gap:7px;border-radius:999px;padding:3px 11px;font-size:12.5px;font-weight:600;
background:var(--fill);color:var(--text-primary)}
.status i{width:8px;height:8px;border-radius:50%;background:var(--zero)}
.status.live i{animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
@media (prefers-reduced-motion:reduce){.status.live i{animation:none}.ring circle{transition:none}}
.banner{display:none;margin-top:14px;padding:12px 16px;border-radius:14px;background:color-mix(in srgb,var(--red) 14%,var(--surface-1));
color:var(--text-primary);font-size:14px}
.empty{color:var(--text-secondary);font-size:14px;line-height:1.5}
.findings .row{justify-content:flex-start;gap:12px;align-items:flex-start}
.findings .row .ic{flex:none;width:22px;height:22px;border-radius:50%;display:grid;place-items:center;color:#fff;font-size:12px;font-weight:700}
.findings .row .tx{color:var(--text-primary);text-align:left}
.findings .row .tx small{display:block;color:var(--text-secondary);font-size:13px;margin-top:2px}
@media (max-width:640px){.hero{grid-template-columns:1fr;justify-items:center;text-align:center}.facts{grid-template-columns:1fr 1fr 1fr}
.ring{width:164px;height:164px}}
"""

_JS = r"""
const $=id=>document.getElementById(id);
const css=n=>getComputedStyle(document.body).getPropertyValue(n).trim();
const fmt=(x,d=2)=>x==null||isNaN(x)?'—':Number(x).toLocaleString(undefined,{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=x=>x==null?'—':Math.round(x*100)+'%';
const STATUS={IDLE:['Idle','zero'],HEALTHY:['Healthy','green'],QUEUEING:['Queueing','orange'],PREEMPTING:['Preempting','red']};
const VERDICT={ok:['Room to grow','green'],tight:['Running tight','orange'],over:['Over capacity','red'],idle:['Idle','zero'],unknown:['Not enough traffic yet','zero']};
let last=0;
function spark(id,hist,key,color,max){
 const el=$(id);if(!el)return;const pts=hist.filter(r=>r[key]!=null);
 if(pts.length<2){el.innerHTML='';return}
 const t0=pts[0].t,t1=pts[pts.length-1].t||t0+1,vs=pts.map(r=>r[key]);
 const hi=max!=null?max:Math.max(...vs)*1.15||1,W=300,H=44;
 const X=t=>(t-t0)/(t1-t0||1)*W,Y=v=>H-2-(Math.min(v,hi)/hi)*(H-6);
 const d=pts.map((r,i)=>(i?'L':'M')+X(r.t).toFixed(1)+','+Y(r[key]).toFixed(1)).join('');
 el.setAttribute('viewBox',`0 0 ${W} ${H}`);el.setAttribute('preserveAspectRatio','none');
 el.innerHTML=`<defs><linearGradient id="g${id}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${color}" stop-opacity=".28"/>`+
  `<stop offset="1" stop-color="${color}" stop-opacity="0"/></linearGradient></defs>`+
  `<path d="${d}L${W},${H}L0,${H}Z" fill="url(#g${id})"/><path d="${d}" fill="none" stroke="${color}" stroke-width="2" `+
  `vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>`;
}
function ring(util,color){
 const C=2*Math.PI*76,a=$('lap1'),b=$('lap2');a.style.stroke=b.style.stroke=color;
 const u=Math.max(0,util||0);a.style.strokeDashoffset=C*(1-Math.min(1,u));
 b.style.strokeDashoffset=C*(1-Math.max(0,Math.min(1,u-1)));b.style.opacity=u>1?1:0;
}
function draw(s){
 last=Date.now();const snap=s.snapshot,h=s.headroom,hist=s.history||[];
 $('engine').textContent=s.engine.replace(/^https?:\/\//,'');
 const st=!s.up?['Unreachable','red']:STATUS[snap&&snap.status]||['Unknown','zero'];
 $('status').innerHTML=`<i style="background:var(--${st[1]})"></i>${st[0]}`;$('status').className='status'+(s.up?' live':'');
 $('banner').style.display=s.up?'none':'block';
 if(!s.twin){$('hero-body').innerHTML='<div class="empty"><b>Headroom needs the twin.</b><br>Start the exporter with <code>--twin cal.json</code> '+
   '(from <code>kvscope twin calibrate</code>) to see how much more of today\'s traffic fits under your SLOs.</div>';ring(0,css('--zero'))}
 else if(!h){$('verdict').textContent='Collecting traffic…';$('vsub').textContent=`the first estimate comes after a ${Math.round(s.window)} s window`;ring(0,css('--zero'))}
 else{const v=VERDICT[h.verdict]||VERDICT.unknown,util=h.capacity?h.workload.rate/h.capacity:0;
  ring(util,css('--'+v[1]));$('verdict').textContent=v[0];$('verdict').style.color=v[1]==='zero'?'':`var(--${v[1]})`;
  $('ring-v').textContent=h.capacity?Math.round(util*100)+'%':'—';
  $('vsub').textContent=h.headroom!=null?(h.headroom>=0?`${Math.round(h.headroom*100)}% headroom: about ${fmt(h.capacity-h.workload.rate)} more req/s fit`:
   `${Math.round(-h.headroom*100)}% over what the SLOs sustain`):'';
  $('f-rate').textContent=fmt(h.workload.rate);$('f-cap').textContent=fmt(h.capacity);
  $('f-iv').textContent=h.interval_80?fmt(h.interval_80[0],1)+'–'+fmt(h.interval_80[1],1):'—';
  $('f-rate2').textContent=fmt(h.workload.rate);$('w-ttft').textContent=pct(h.workload.ttft_ok);
  $('w-slo').textContent='TPOT '+pct(h.workload.tpot_ok)+' · of finished requests';
  $('w-mix').textContent=`${Math.round(h.workload.input_len)} in / ${Math.round(h.workload.output_len)} out`+(h.workload.burstiness!=null?` · CV ${fmt(h.workload.burstiness,1)}`:'')}
 if(snap){$('w-kv').textContent=pct(snap.kv_cache_usage);$('w-run').textContent=snap.requests_running;
  $('w-wait').textContent=snap.requests_waiting;$('w-hit').textContent=pct(snap.prefix_cache_hit_rate)}
 const blue=css('--accent'),green=css('--green'),orange=css('--orange'),purple=css('--s3');
 spark('s-rate',hist,'rate',blue);spark('s-kv',hist,'kv',purple,1);spark('s-run',hist,'running',green);
 spark('s-wait',hist,'waiting',orange);spark('s-hit',hist,'hit',css('--teal'),1);
 const hints=(snap&&snap.hints)||[],col={bad:'red',warn:'orange',info:'accent'},ic={bad:'!',warn:'!',info:'i'};
 $('findings').innerHTML=hints.length?hints.map(x=>`<div class="row"><span class="ic" style="background:var(--${col[x.level]||'accent'})">${ic[x.level]||'i'}</span>`+
  `<span class="tx"></span></div>`).join(''):'<div class="row"><span class="tx" style="color:var(--text-secondary)">Nothing to flag.</span></div>';
 [...$('findings').querySelectorAll('.tx')].forEach((el,i)=>{if(!hints[i])return;el.textContent=hints[i].text;
  if(hints[i].action){const m=document.createElement('small');m.textContent=hints[i].action;el.appendChild(m)}});
}
async function tick(){try{const r=await fetch('api/state',{cache:'no-store'});draw(await r.json())}catch(e){
 $('status').innerHTML='<i style="background:var(--red)"></i>Exporter offline';$('status').className='status'}
 setTimeout(tick,2000)}
setInterval(()=>{if(last)$('ago').textContent='updated '+Math.round((Date.now()-last)/1000)+' s ago'},1000);
$('theme').addEventListener('click',()=>{const r=document.documentElement,
 dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme:dark)').matches;r.dataset.theme=dark?'light':'dark'});
tick();
"""


def _widget(icon: str, color: str, label: str, value_id: str, unit: str, spark_id: str = "", sub_id: str = "") -> str:
    sub = f"<div class='sub' id='{sub_id}'></div>" if sub_id else ""
    sp = f"<svg id='{spark_id}' aria-hidden='true'></svg>" if spark_id else ""
    return (f"<div class='card w'><div class='label'><i style='background:var(--{color})'>{icon}</i>{label}</div>"
            f"<div class='value'><span id='{value_id}'>—</span><small>{unit}</small></div>{sub}{sp}</div>")  # fmt: skip


C = 2 * 3.141592653589793 * 76
PAGE = (
    "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width,initial-scale=1,viewport-fit=cover'>"
    "<meta name='color-scheme' content='light dark'><title>kvscope live</title>"
    f"<style>{_CSS}{_LIVE_CSS}</style></head><body class='viz-root'>"
    f"<div class='nav'><div class='in'><span class='brand'>{_LOGO}kvscope</span><span class='grow'></span>"
    "<span id='ago' class='ver'></span><span class='status' id='status'><i></i>Connecting</span>"
    "<button class='theme' id='theme' type='button' aria-label='Switch light or dark'>◐</button></div></div>"
    "<div class='page'><div class='eyebrow'>Live</div><h1 id='engine'>…</h1>"
    "<div class='banner' id='banner'>The engine's /metrics is not answering. The numbers below are the last ones seen.</div>"
    "<div class='card hero'><div class='ring'>"
    f"<svg width='100%' height='100%' viewBox='0 0 184 184'><circle cx='92' cy='92' r='76' stroke='var(--fill)' stroke-width='18'/>"
    f"<circle id='lap1' cx='92' cy='92' r='76' stroke-width='18' stroke-dasharray='{C:.1f}' stroke-dashoffset='{C:.1f}'/>"
    f"<circle id='lap2' cx='92' cy='92' r='76' stroke-width='18' stroke-dasharray='{C:.1f}' stroke-dashoffset='{C:.1f}' "
    "style='filter:drop-shadow(0 0 3px rgba(0,0,0,.35));opacity:0'/></svg>"
    "<div class='c'><b id='ring-v'>—</b><span>of capacity</span></div></div>"
    "<div id='hero-body'><div class='verdict' id='verdict'>Connecting…</div><div class='sub' id='vsub'></div>"
    "<div class='facts'><div class='fact'><div class='v' id='f-rate'>—</div><div class='l'>req/s now</div></div>"
    "<div class='fact'><div class='v' id='f-cap'>—</div><div class='l'>req/s the SLOs sustain</div></div>"
    "<div class='fact'><div class='v' id='f-iv'>—</div><div class='l'>80% interval</div></div></div></div></div>"
    "<div class='section'>Right now</div><div class='kpis six'>"
    + _widget("↗", "accent", "Request rate", "f-rate2", "req/s", "s-rate", "w-mix")
    + _widget("▦", "s3", "KV cache", "w-kv", "used", "s-kv")
    + _widget("▶", "green", "Running", "w-run", "requests", "s-run")
    + _widget("…", "orange", "Waiting", "w-wait", "requests", "s-wait")
    + _widget("⟲", "teal", "Prefix hits", "w-hit", "of tokens", "s-hit")
    + _widget("✓", "indigo", "SLOs met", "w-ttft", "TTFT", "", "w-slo")
    + "</div><div class='section'>Findings</div><div class='card list findings' id='findings'></div>"
    "<p class='note'>Headroom compares the live request rate with the rate this traffic sustains under your SLOs, "
    "simulated by the kvscope twin from your calibrations. Prometheus metrics: <code>/metrics</code>. "
    "State as JSON: <code>/api/state</code>.</p></div>"
    f"<script>{_JS}</script></body></html>"
)
