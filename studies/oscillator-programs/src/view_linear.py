"""Generate a self-contained replay of the measured linear lattice trajectory."""
import argparse
import json
import math
from pathlib import Path


def render(directory):
    raw = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    data = {k: raw[k] for k in ("width", "depth", "probes", "samples", "ring_floor",
                                "exact_mismatches")}
    data["groups"] = [{k: row[k] for k in ("span", "programs", "ticks", "scalars",
                                           "operator_error", "sample_error", "float32_error")}
                      for row in sorted(raw["groups"], key=lambda g: g["span"])]
    demo = data["demo"] = {k: raw["demo"][k] for k in ("states", "target", "gain_tick")}
    states, width = demo["states"], data["width"]
    if not data["groups"] or data["groups"][-1]["span"] != data["depth"]:
        raise ValueError("Missing complete-network comparison")
    if len(states) != data["groups"][-1]["ticks"] + 1 or not 0 < demo["gain_tick"] < len(states):
        raise ValueError("Inconsistent tick count")
    if width < 2 or any(len(row) != width or not all(map(math.isfinite, row))
                        for row in [*states, demo["target"]]):
        raise ValueError("Invalid measured trajectory")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>From linear layers to a lattice · Initial Conditions 15</title>
<style>
:root{--ink:#172e31;--muted:#526965;--paper:#f6f4ed;--line:#d7dfd9;--pos:#007468;--neg:#b54c24;--card:#fffefa;--mint:#e7f2eb}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1150px,94%);margin:24px auto 42px}
header,footer,.row,.controls,.legend,.legend span,.buttons,.scale{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.row,.controls,.scale{justify-content:space-between}
header,footer,.small,button{font-size:14px}
header,footer,p{color:var(--muted)}
footer{margin-top:20px}
a{color:var(--pos);text-underline-offset:3px}
h1,h2,h3{font:normal clamp(38px,5vw,66px)/1.07 Georgia,serif;letter-spacing:-.036em;margin:0}
h1{margin-top:20px}h2{font-size:clamp(27px,3vw,34px)}h3{font-size:24px}
p{margin:8px 0}
strong{color:var(--ink)}
.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:750;color:var(--pos)}
#intro{max-width:890px;font-size:17px}
.card{margin-top:18px;padding:clamp(14px,2.1vw,28px);background:var(--card);border:1px solid var(--line);border-radius:20px}
.replay,.compare{display:grid;grid-template-columns:minmax(0,2.45fr) minmax(270px,1fr);gap:clamp(18px,3vw,36px)}
#count{font-size:16px;font-weight:650;color:var(--pos)}
.legend{margin-top:14px;font-size:13px;gap:6px 16px}
.legend span{gap:6px}
.legend i{width:11px;height:11px;border-radius:2px;background:var(--pos)}
.legend .neg{background:var(--neg)}
.legend .target{height:3px;width:15px;background:var(--ink)}
#signal{height:228px;width:100%;margin:4px 0 0;display:block}
#signal text{fill:var(--muted);font:12px system-ui,sans-serif}
#signal .grid{stroke:var(--line)}
#signal .zero{stroke:#829892}
.buttons{gap:6px}
.controls{margin:4px 0 12px}
button,input{cursor:pointer;accent-color:var(--pos)}
button{background:transparent;border:1px solid #bdccc8;border-radius:9px;padding:9px 13px;color:var(--ink);font:600 14px system-ui,sans-serif}
button:hover{background:#edf4ef}
button[aria-pressed=true]{color:var(--pos);background:var(--mint);border-color:#95bdb3}
#play{background:var(--ink);color:white;min-width:100px;border-color:var(--ink)}
#play:hover{background:var(--pos)}
#play span{display:inline-block;width:17px;font-size:13px;margin-right:4px}
:focus-visible{outline:3px solid #c77922;outline-offset:2px}
#tick{width:100%;height:22px;margin:0;display:block}
.scale{font-size:12px;color:var(--muted)}
.timing{position:relative;margin:7px 0}
#heatmap{display:block;width:100%;height:124px;cursor:crosshair;image-rendering:pixelated;background:#f4f4ed;border-radius:4px}
#cursor,#gainLine{position:absolute;top:-3px;bottom:-3px;pointer-events:none;background:var(--ink);width:2px;box-shadow:0 0 0 1px #fff}
#cursor:before{content:"";position:absolute;top:-5px;left:-4px;border:5px solid transparent;border-top:6px solid var(--ink)}
#gainLine{background:transparent;width:0;border-left:1px dashed #354344;box-shadow:none}
aside{border-radius:14px;background:#edf3ed;padding:20px}
#phase{margin-top:9px}
#explain{min-height:4.5em;margin-bottom:12px}
aside p,article p{font-size:14px}
dl{margin:12px 0 15px}
dl div{padding:10px 0;border-top:1px solid #cbd9ce}
dt{color:var(--muted);font-size:13px}
dd{font:normal 29px/1.2 Georgia,serif;letter-spacing:-.018em;margin:2px 0 0;color:var(--pos)}
#site{font-size:14px;margin:2px 0}
#site input{width:61px;cursor:auto;padding:4px 6px;border:1px solid #b5c7be;color:var(--ink);font:600 14px system-ui,sans-serif;border-radius:6px}
#read{min-height:3em;font-variant-numeric:tabular-nums;margin:4px 0}
#read span{display:flex;justify-content:space-between;gap:5px}
.note{padding-left:12px;border-left:3px solid var(--pos);margin-top:16px}
.compare{grid-template-columns:minmax(0,2fr) minmax(240px,1fr)}
table{font-size:14px;width:100%;border-collapse:collapse;margin:15px 0 12px}
th,td{text-align:right;padding:8px 5px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}
thead th{font-size:12px;color:var(--muted);line-height:1.3;vertical-align:bottom}
tbody tr:last-child{background:var(--mint);font-weight:650}
#certificate{border-top:1px solid var(--line);padding-top:12px;margin-top:12px}
@media(max-width:930px){
.replay,.compare{grid-template-columns:minmax(0,1fr)}
aside{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px 24px}
#explain,dl,aside p{min-height:0;margin:6px 0 0}
aside .sitebox{grid-column:1/-1}
dl div{padding:2px 0 6px;border-top:0}
dd{font-size:24px}
}
@media(max-width:640px){
aside{padding:15px;display:block}
dl{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
dt{font-size:12px}
dd{font-size:21px}
#signal{height:187px}
#intro{font-size:15px}
.controls{gap:7px}
button{font-size:13px;padding:8px 10px}
#play{min-width:80px}
main{margin-top:15px}
#count{font-size:14px}
.eyebrow{font-size:11px}
.legend{gap:5px 10px;font-size:12px}
th,td{font-size:12px;padding:7px 2px}
}
@media(max-width:520px){
table,tbody{display:block}
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px 0;border-bottom:1px solid var(--line);padding:7px}
th,td{border:0}
th{grid-column:span 3}
td{text-align:left;padding:2px}
td:before{content:attr(data-label);font-size:11px;display:block;color:var(--muted)}
}
@media(max-width:370px){
.controls{display:grid;grid-template-columns:1fr}
.buttons{justify-content:space-between}
}
</style>
</head>
<body>
<main>
<header><span class="eyebrow">Initial Conditions · 15</span><a href="../../reports/EXPERIMENT_15.md">Experiment notes ↗</a></header>
<h1>From linear layers to a lattice</h1>
<p id="intro"></p>
<section class="card replay" aria-labelledby="heading">
<div>
<div class="row"><h2 id="heading">Follow one input</h2><output id="count" for="tick"></output></div>
<div class="legend"><span><i></i>Positive</span><span><i class="neg"></i>Negative</span><span><i class="target"></i>Network’s final output</span></div>
<svg id="signal" role="img" aria-label="Signed lattice values by site, compared with the network output"></svg>
<div class="controls">
<button id="play" type="button"><span aria-hidden="true">▶</span>Play</button>
<div class="buttons" role="group" aria-label="Jump to a tick">
<button id="start" type="button">Start</button>
<button id="gain" type="button">Gain tick</button>
<button id="finish" type="button">Finish</button>
</div>
</div>
<input id="tick" type="range" min="0" max="123" step="1" value="0" aria-label="Lattice tick">
<div class="scale"><span>Input</span><span id="middle"></span><span>Output</span></div>
<div class="timing">
<canvas id="heatmap" aria-label="All site amplitudes through time, with the input on the left and output on the right"></canvas>
<i id="gainLine"></i><i id="cursor"></i>
</div>
<p class="small" id="hint"></p>
</div>
<aside>
<div>
<span class="eyebrow">Current step</span>
<h3 id="phase"></h3>
<p id="explain"></p>
</div>
<dl>
<div><dt>Signal norm</dt><dd id="norm"></dd></div>
<div><dt>Distance to final output</dt><dd id="distance"></dd></div>
</dl>
<div class="sitebox">
<label id="site">Inspect site <input id="index" type="number" min="1" value="1" step="1"></label>
<p id="read"><span>Lattice now <strong id="actual"></strong></span><span>Network at end <strong id="target"></strong></span></p>
<p class="note">Select a bar to inspect a site. Each rotation preserves the signal norm. The gain tick can change it. Compare the values at the finish.</p>
</div>
</aside>
</section>
<section class="card compare">
<div>
<h2>How much does one program replace?</h2>
<p class="small" id="summary"></p>
<table aria-label="Program size and error as more linear layers are combined">
<thead><tr><th scope="col">Layers per<br>program</th><th scope="col">Programs</th><th scope="col">Ticks</th><th scope="col">Scalars</th><th scope="col">Map<br>64-bit</th><th scope="col">Cases<br>64-bit</th><th scope="col">Map<br>32-bit</th></tr></thead>
<tbody id="groups"></tbody>
</table>
<p class="small" id="metric"></p>
</div>
<article>
<h3>What makes it work?</h3>
<p id="program"></p>
<p id="floor"></p>
<p id="certificate"></p>
</article>
</section>
<footer><span>Linear networks · Experiment 15</span><a href="evaluation.json">Measured values ↗</a></footer>
</main>
<script>
'use strict';
const data=__DATA__, $=id=>document.getElementById(id);
const {width:n,depth,groups,demo:{states,target,gain_tick:gain}}=data;
const last=states.length-1, full=groups[groups.length-1];
const num=x=>x.toLocaleString('en-US'), norm=v=>Math.hypot(...v);
const sci=x=>x===0?'0':x.toExponential(2).replace('e-','e−');
const fmt=x=>x!==0 && (Math.abs(x)<.00001 || Math.abs(x)>=1e5)?sci(x):x.toFixed(5);
const peak=Math.max(1e-12,...states.map(v=>Math.max(...v.map(Math.abs))),...target.map(Math.abs));
const bound=Math.ceil(peak*10)/10;
const color=x=>x<0?'#b54c24':'#007468';
let tick=0,site=0,timer=null;
$('intro').textContent='The teacher has '+depth+' trained linear layers. Its responses to '+data.probes+
  ' basis vectors give us a program for '+n+' sites. Replay the measured trajectory as neighboring sites rotate in pairs, apply signed gains, then rotate again.';
$('summary').textContent='Combining all '+depth+' layers reduces the program from '+num(groups[0].scalars)+
  ' to '+num(full.scalars)+' coefficients. That is the same count as the single '+n+' × '+n+' matrix for the complete map.';
$('metric').textContent='Errors are relative Frobenius norms. “Map” checks every coefficient against the 64-bit network. “Cases” checks all outputs for '+num(data.samples)+' fresh inputs together.';
$('program').textContent='The complete program stores '+num(full.scalars-n)+' local rotation angles and '+n+' signed gains. The input and output coordinates stay fixed.';
$('floor').textContent='A linear ring with one channel, identical couplings everywhere and direct input and output has a minimum relative map error of '+(100*data.ring_floor).toFixed(2)+'% on this network.';
$('certificate').textContent='A separate ring using exact arithmetic found '+num(data.exact_mismatches)+
  ' mismatched coefficients out of '+num(n*n)+'. The rotation replay above uses floating-point arithmetic.';
$('hint').textContent='Each heatmap row tracks one site, from site 1 at the top to '+n+' at the bottom. Select a column to jump to that tick. The dashed line marks the gains.';
$('tick').max=last;
$('index').max=n;
$('middle').textContent='Gain · '+gain;
$('gainLine').style.left=((gain+.5)/states.length*100)+'%';
for(const row of groups){
  const tr=$('groups').insertRow(), th=document.createElement('th');
  th.scope='row';th.textContent=row.span+' layer'+(row.span===1?'':'s');tr.append(th);
  const cells=[num(row.programs),num(row.ticks),num(row.scalars),sci(row.operator_error),
               sci(row.sample_error),sci(row.float32_error)];
  cells.forEach((value,i)=>{
    const td=tr.insertCell();td.textContent=value;
    td.dataset.label=['Programs','Ticks','Scalars','Map · 64-bit','Cases · 64-bit','Map · 32-bit'][i];
  });
}
function heatmap(){
  const c=$('heatmap');
  c.width=states.length;c.height=n;
  const g=c.getContext('2d');
  g.fillStyle='#f3f1e9';g.fillRect(0,0,c.width,c.height);
  states.forEach((row,t)=>row.forEach((amp,i)=>{
    g.globalAlpha=Math.sqrt(Math.abs(amp)/peak);
    g.fillStyle=color(amp);g.fillRect(t,i,1,1);
  }));
}
function signal(){
  const el=$('signal'), w=el.clientWidth, h=el.clientHeight;
  const left=w<380?34:43, top=12, bottom=h-29, mid=(top+bottom)/2;
  const step=(w-left-3)/n, bar=Math.max(1,step*.68), y=x=>mid-x*(mid-top)/bound;
  let svg='<rect x="'+(left+site*step)+'" y="0" width="'+step+'" height="'+(bottom+4)+'" rx="4" fill="#e7f2eb"/>';
  for(const a of [-bound,0,bound]){
    const pos=y(a);
    svg+='<line class="'+(a===0?'zero':'grid')+'" x1="'+left+'" x2="'+w+'" y1="'+pos+'" y2="'+pos+'"/>';
    svg+='<text x="'+(left-6)+'" y="'+(pos+4)+'" text-anchor="end">'+(a===0?'0':a.toFixed(1))+'</text>';
  }
  states[tick].forEach((value,i)=>{
    const x=left+(i+.5)*step, pos=y(value), end=y(target[i]);
    svg+='<g style="cursor:pointer" data-site="'+i+'"><title>Site '+(i+1)+' · '+fmt(value)+' · target '+fmt(target[i])+'</title>';
    svg+='<rect x="'+(x-bar/2)+'" y="'+Math.min(pos,mid)+'" width="'+bar+'" height="'+Math.abs(mid-pos)+'" fill="'+color(value)+'" rx="1.5"/>';
    svg+='<line x1="'+(x-step*.42)+'" x2="'+(x+step*.42)+'" y1="'+end+'" y2="'+end+'" stroke="#172e31" stroke-width="2.2"/>';
    if(i===0 || i===n-1 || ((i+1)%(step<13?8:4)===0 && i<n-2)){
      svg+='<text x="'+x+'" y="'+(h-8)+'" text-anchor="middle">'+(i+1)+'</text>';
    }
    svg+='<rect x="'+(x-step/2)+'" y="0" width="'+step+'" height="'+h+'" fill="transparent"/></g>';
  });
  el.innerHTML=svg;
}
function render(){
  const row=states[tick];
  $('tick').value=tick;
  $('count').textContent='Tick '+tick+' / '+last;
  $('cursor').style.left=((tick+.5)/states.length*100)+'%';
  $('norm').textContent=fmt(norm(row));
  $('distance').textContent=fmt(norm(row.map((v,i)=>v-target[i])));
  $('actual').textContent=fmt(row[site]);
  $('target').textContent=fmt(target[site]);
  const stage=tick===0?0:tick<gain?1:tick===gain?2:tick<last?3:4;
  $('phase').textContent=['Input loaded','First rotations','Signed gains','Final rotations','Output reached'][stage];
  $('explain').textContent=[
    'Each site starts with one input coordinate. The dark marks show the answer from the original network.',
    'Pairs of neighboring sites mix their values. Together these rotations align the input with the directions the network scales.',
    'Every site multiplies its value by its own gain. A negative gain also reverses the sign.',
    'The second sequence of local rotations aligns the scaled signal with the output coordinates.',
    'The lattice has finished. The distance below measures the remaining difference for this one input.'
  ][stage];
  for(const [id,t] of [['start',0],['gain',gain],['finish',last]]){
    $(id).setAttribute('aria-pressed',String(tick===t));
  }
  signal();
}
function pause(){
  clearInterval(timer);timer=null;
  $('play').innerHTML='<span aria-hidden="true">▶</span>'+(tick===last?'Replay':'Play');
}
function jump(t){
  tick=Math.min(last,Math.max(0,t));pause();render();
}
$('start').onclick=()=>jump(0);
$('gain').onclick=()=>jump(gain);
$('finish').onclick=()=>jump(last);
$('tick').oninput=e=>jump(Number(e.target.value));
$('play').onclick=()=>{
  if(timer!==null){pause();return}
  if(tick===last){tick=0;render()}
  $('play').innerHTML='<span aria-hidden="true">Ⅱ</span>Pause';
  timer=setInterval(()=>{
    tick++;render();
    if(tick===last)pause();
  },95);
};
$('index').oninput=e=>{
  const v=e.target.valueAsNumber;
  if(Number.isInteger(v)&&v>=1&&v<=n){site=v-1;render()}
};
$('index').onchange=()=>{$('index').value=site+1};
$('signal').onclick=e=>{
  const g=e.target.closest('g[data-site]');
  if(g){site=Number(g.dataset.site);$('index').value=site+1;render()}
};
$('heatmap').onclick=e=>{
  const rect=e.currentTarget.getBoundingClientRect();
  site=Math.max(0,Math.min(n-1,Math.floor((e.clientY-rect.top)/rect.height*n)));
  $('index').value=site+1;
  jump(Math.floor((e.clientX-rect.left)/rect.width*states.length));
};
window.addEventListener('resize',signal);
heatmap();render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/linear_15"))
    folder = parser.parse_args().output
    (folder / "index.html").write_text(render(folder), encoding="utf-8")
