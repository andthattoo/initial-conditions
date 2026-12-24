"""Build the offline two-ReLU identification viewer from measured outputs."""
import argparse
import json
from pathlib import Path


def render(directory):
    raw = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    data = {k: raw[k] for k in ("width", "samples", "linear_error")}
    data["float64"] = {k: raw["float64"][k] for k in ("queries", "error")}
    data["exact"] = e = {k: raw["exact"][k] for k in
                          ("queries", "first_matched", "second_matched", "mismatches",
                           "tests", "error", "masks")}
    e["paths"] = [{k: row[k] for k in ("events", "repeated")} for row in raw["exact"]["paths"]]
    if not e["masks"] or any(len(m) != data["width"] or any(v not in (0, 1) for v in m)
                             for m in e["masks"]):
        raise ValueError("Invalid activation matrix")
    if not e["paths"]:
        raise ValueError("Missing direction scans")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Recovering two nonlinear layers · Initial Conditions 17</title>
<style>
:root{--ink:#172e31;--muted:#526965;--paper:#f6f4ed;--line:#d7dfd9;--teal:#007468;--rust:#ae461f;--card:#fffefa;--mint:#edf3ed;--pale:#dfe7df}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1150px,94%);margin:24px auto 42px}
header,footer,.row,.legend,.legend span,.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.row{justify-content:space-between}
header,footer,.small,article p,aside p{font-size:14px}
header,footer,p,.small,dt,th{color:var(--muted)}
footer{margin-top:20px}
a{color:var(--teal);text-underline-offset:3px}
h1,h2,h3{font:normal clamp(38px,5vw,66px)/1.07 Georgia,serif;letter-spacing:-.036em;margin:0}
h1{margin-top:20px}
h2{font-size:clamp(27px,3vw,34px)}
h3{font-size:24px}
p{margin:8px 0}
strong,tbody th{color:var(--ink)}
.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:750;color:var(--teal)}
#intro{max-width:895px;font-size:17px}
.card{margin-top:18px;padding:clamp(14px,2.1vw,28px);background:var(--card);border:1px solid var(--line);border-radius:20px;display:grid;grid-template-columns:minmax(0,2.25fr) minmax(288px,1fr);gap:clamp(18px,3vw,36px)}
.legend{margin:12px 0;font-size:13px;gap:6px 16px}
.legend span{gap:6px;color:var(--muted)}
.legend i{width:12px;height:12px;border-radius:2px;background:var(--teal)}
.legend .off{background:var(--pale);border:1px solid #c2cec5}
.legend .selected{background:transparent;border:2px solid var(--rust)}
.legend .density{margin-left:auto}
canvas{display:block;width:100%;cursor:crosshair;touch-action:manipulation}
#hint{margin:12px 0 0}
select,button{background:var(--card);border:1px solid #bdccc8;border-radius:9px;padding:8px 10px;color:var(--ink);font:600 14px system-ui,sans-serif;cursor:pointer}
select:hover,button:hover{background:#e2eee8}
label{font-size:14px}
label select{margin-left:4px;padding-right:2px}
:focus-visible{outline:3px solid #c77922;outline-offset:2px}
aside{background:var(--mint);border-radius:14px;padding:20px}
.controls{margin:16px 0;gap:8px 15px}
#state{min-height:2.12em;margin-bottom:12px}
#status{color:var(--rust)}
#fingerprint{display:grid;grid-template-columns:repeat(16,minmax(0,1fr));gap:2px;margin:9px 0}
#fingerprint i{height:13px;border-radius:2px;background:#ccd8d0}
#fingerprint .on{background:var(--teal)}
#fingerprint .pick{box-shadow:0 0 0 2px var(--rust);border:1px solid var(--mint);z-index:1}
dl{margin:13px 0}
dl div{padding:10px 0;border-top:1px solid #cbd9ce}
dt{font-size:13px}
dd{font:normal 25px/1.23 Georgia,serif;letter-spacing:-.018em;margin:2px 0 0;color:var(--teal)}
.note{padding-left:12px;border-left:3px solid var(--teal);margin-top:14px}
.compare{grid-template-columns:minmax(0,1.35fr) minmax(0,1fr)}
table{font-size:14px;width:100%;border-collapse:collapse;margin:15px 0 12px}
th,td{text-align:right;padding:8px 5px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}
thead th{font-size:12px;line-height:1.3;vertical-align:bottom}
tbody tr:first-child{background:var(--mint)}
#paths{display:grid;gap:8px;margin:12px 0}
.path{display:grid;grid-template-columns:48px minmax(0,1fr) 64px;gap:9px;align-items:center;font-size:13px;color:var(--muted)}
.track{background:var(--pale);border-radius:3px;height:11px;overflow:hidden}
.track i{display:block;background:var(--teal);height:100%}
.path strong{text-align:right;color:var(--teal)}
#certificate{margin-top:12px}
@media(max-width:930px){
.card{grid-template-columns:minmax(0,1fr)}
aside{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px 24px}
dl{margin:6px 0 0}
dl div{padding:4px 0 6px;border-top:0}
dd{font-size:24px}
}
@media(max-width:640px){
aside{padding:15px;display:block}
#intro{font-size:15px}
main{margin-top:15px}
.eyebrow{font-size:11px}
.legend{gap:5px 10px;font-size:12px}
.legend .density{margin-left:0}
th,td{font-size:12px;padding:7px 3px}
#state{min-height:0}
}
@media(max-width:420px){
table,tbody{display:block}
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:1fr 1.4fr;gap:4px 0;border-bottom:1px solid var(--line);padding:8px}
th,td{border:0}
th{grid-column:span 2}
td{text-align:left;padding:2px}
td:before{content:attr(data-label);font-size:11px;display:block;color:var(--muted)}
}
</style>
</head>
<body>
<main>
<header><span class="eyebrow">Initial Conditions · 17</span><a href="../../reports/EXPERIMENT_17.md">Experiment notes ↗</a></header>
<h1>Recovering two nonlinear layers</h1>
<p id="intro"></p>
<section class="card" aria-labelledby="heading">
<div>
<h2 id="heading">Which second-layer gates opened?</h2>
<p class="small" id="overview"></p>
<div class="legend"><span><i></i>Open</span><span><i class="off"></i>Closed</span><span><i class="selected"></i>Selected</span><span id="density" class="density"></span></div>
<canvas id="matrix" tabindex="0" role="group" aria-describedby="hint" aria-label="Inferred second-layer activity at each anchor"></canvas>
<p id="hint" class="small">Select a cell, a row or a column. Use the arrow keys to move across the matrix. Each row represents a different input chosen to keep all first-layer units active.</p>
</div>
<aside>
<div>
<span class="eyebrow">Inspect one gate</span>
<div class="controls">
<label>Unit<select id="unit"></select></label>
<label>Anchor<select id="anchor"></select></label>
</div>
<h3 id="state" aria-live="polite"></h3>
<p id="caption"></p>
<div id="fingerprint" aria-hidden="true"></div>
<p class="small">Read across each row from left to right. Each square gives the state of this unit at one anchor.</p>
</div>
<div>
<dl>
<div><dt>Anchors where this unit opened</dt><dd id="unitCount"></dd></div>
<div><dt>Units open at this anchor</dt><dd id="anchorCount"></dd></div>
</dl>
<p id="distinct" class="note"></p>
</div>
</aside>
</section>
<section class="card compare">
<article>
<h2>Did the recovery work?</h2>
<p id="certificate"></p>
<table aria-label="Relative errors on fresh inputs">
<thead><tr><th scope="col">Source</th><th scope="col">Input queries</th><th scope="col">Relative error</th></tr></thead>
<tbody id="results"></tbody>
</table>
<p id="metric" class="small"></p>
<p id="runtime" class="note"></p>
</article>
<article>
<h3>Finding first-layer directions</h3>
<p>Several paths through input space reveal bends from both layers. Repeated input directions help identify the first layer. Queries along opposite directions give each unit its orientation.</p>
<div id="paths"></div>
<p class="small" id="bends"></p>
<h3>Inferring the second layer</h3>
<p>At each anchor we measure how the network output changes with small input shifts. Joint diagonalization of those local maps reveals which second-layer gates opened. Their activation patterns let us recover the remaining weights.</p>
</article>
</section>
<footer><span>Two nonlinear layers · Experiment 17</span><a href="evaluation.json">Measured values ↗</a></footer>
</main>
<script>
'use strict';
const data=__DATA__, $=id=>document.getElementById(id);
const {width:n,exact:e,float64:fp}=data, masks=e.masks, m=masks.length;
const num=x=>x.toLocaleString('en-US');
const sci=x=>x===null?'Recovery failed':x===0?'0':x.toExponential(3).replace('e-','e−');
const cols=Array.from({length:n},(_,i)=>masks.map(row=>Number(row[i])));
const signatures=cols.map(col=>col.join('')), distinct=new Set(signatures).size;
const total=masks.reduce((sum,row)=>sum+row.filter(Boolean).length,0);
$('intro').textContent='The teacher has two layers of '+n+' ReLU units and no biases. We used its input–output responses to infer the switching patterns. The hidden weights were reserved for an independent check.';
$('overview').textContent='These '+m+' anchor inputs yield '+distinct+' distinct activation patterns across the '+n+' recovered second-layer units.';
$('density').textContent=(100*total/(m*n)).toFixed(1)+'% of gates open';
$('certificate').textContent='The exact comparison matched '+e.first_matched+' of '+n+' first-layer units and '+e.second_matched+' of '+n+' second-layer units. The separate arithmetic ring had '+num(e.mismatches)+' mismatched outputs across '+num(e.tests)+' scalar checks.';
$('metric').textContent='Errors are relative Frobenius norms over all outputs on '+num(data.samples)+' fresh vectors. Both extracted oscillator programs run in FP64.';
$('runtime').textContent='The oscillator chain executes 369 local ticks, applying ReLU at the two internal boundaries. The exact arithmetic ring uses 96 ticks.';
$('bends').textContent='Each bar gives the cumulative number of distinct first-layer directions seen repeatedly. The scans found '+e.paths.map(p=>num(p.events)).join(', ')+' bent intervals in order.';
for(const [name,q,err] of [
  ['Exact observations',e.queries,e.error],['FP64 observations',fp.queries,fp.error],['Linear baseline',null,data.linear_error]]){
  const tr=$('results').insertRow(), th=document.createElement('th');
  th.scope='row';th.textContent=name;tr.append(th);
  for(const [text,label] of [[q===null?'—':num(q),'Input queries'],[sci(err),'Relative error']]){
    const td=tr.insertCell();td.textContent=text;td.dataset.label=label;
  }
}
e.paths.forEach((p,i)=>{
  const row=document.createElement('div'), label=document.createElement('span'), track=document.createElement('div');
  row.className='path';label.textContent='Path '+(i+1);track.className='track';
  const fill=document.createElement('i');fill.style.width=(100*p.repeated/n)+'%';track.append(fill);
  const number=document.createElement('strong');number.textContent=p.repeated+' / '+n;
  row.append(label,track,number);$('paths').append(row);
});
for(const [id,count] of [['unit',n],['anchor',m]]){
  for(let i=1;i<=count;i++)$(id).add(new Option(String(i),String(i)));
}
let unit=0,anchor=0,geom;
function draw(){
  const el=$('matrix'), w=el.clientWidth, left=35, top=38;
  const dx=(w-left-3)/n, dy=Math.max(6,Math.min(14,490/m,dx)), h=Math.ceil(top+m*dy+3);
  const dpr=window.devicePixelRatio||1;
  el.style.height=h+'px';el.width=Math.round(w*dpr);el.height=Math.round(h*dpr);
  const g=el.getContext('2d');g.scale(dpr,dpr);
  geom={left,top,dx,dy};
  g.font='12px system-ui, sans-serif';g.textAlign='left';g.textBaseline='middle';
  g.fillStyle='#526965';g.fillText('Row',0,top-12);
  g.textAlign='center';g.fillText('Second-layer unit',left+(w-left)/2,8);
  const skipX=Math.ceil(22/dx),skipY=Math.ceil(16/dy);
  function show(i,chosen,every){
    return i===chosen || (i%every===0 && Math.abs(i-chosen)>=every);
  }
  for(let j=0;j<n;j++){
    if(!show(j,unit,skipX))continue;
    g.fillStyle=j===unit?'#ae461f':'#526965';
    g.fillText(String(j+1),left+dx*(j+.5),top-12);
  }
  g.textAlign='right';
  const gap=Math.max(.6,Math.min(dx,dy)*.11);
  for(let i=0;i<m;i++){
    const y=top+i*dy;
    if(show(i,anchor,skipY)){
      g.fillStyle=i===anchor?'#ae461f':'#526965';
      g.fillText(String(i+1),left-7,y+dy/2);
    }
    for(let j=0;j<n;j++){
      g.fillStyle=masks[i][j]?'#007468':'#dfe7df';
      g.fillRect(left+j*dx+gap/2,y+gap/2,dx-gap,dy-gap);
    }
  }
  g.lineWidth=1;g.strokeStyle='#ae461f';
  g.strokeRect(left+unit*dx,top,dx,m*dy);
  g.strokeRect(left,top+anchor*dy,n*dx,dy);
  const x=left+unit*dx, y=top+anchor*dy;
  g.lineWidth=2;g.strokeStyle='#fffefa';
  g.strokeRect(x+1.5,y+1.5,dx-3,dy-3);
  g.strokeStyle='#ae461f';g.strokeRect(x+.5,y+.5,dx-1,dy-1);
}
function render(){
  $('unit').value=unit+1;$('anchor').value=anchor+1;
  $('state').textContent='Unit '+(unit+1)+' is ';
  const status=document.createElement('span');status.id='status';
  status.textContent=masks[anchor][unit]?'open':'closed';
  $('state').append(status,' at anchor '+(anchor+1)+'.');
  $('unitCount').textContent=cols[unit].reduce((a,b)=>a+b,0)+' / '+m;
  $('anchorCount').textContent=masks[anchor].filter(Boolean).length+' / '+n;
  $('caption').textContent='Activation pattern of unit '+(unit+1);
  $('fingerprint').replaceChildren(...cols[unit].map((v,i)=>{
    const bit=document.createElement('i');bit.className=(v?'on ':'')+(i===anchor?'pick':'');return bit;
  }));
  const similar=signatures.filter(s=>s===signatures[unit]).length-1;
  $('distinct').textContent=similar===0?'This pattern uniquely identifies the selected unit among the recovered columns.':
    similar+' other units have the same activation pattern at these anchors.';
  draw();
}
$('unit').onchange=ev=>{unit=Number(ev.target.value)-1;render()};
$('anchor').onchange=ev=>{anchor=Number(ev.target.value)-1;render()};
$('matrix').onclick=ev=>{
  const r=ev.currentTarget.getBoundingClientRect(), {left,top,dx,dy}=geom;
  const x=Math.floor((ev.clientX-r.left-left)/dx),y=Math.floor((ev.clientY-r.top-top)/dy);
  if(x>=0&&x<n)unit=x;
  if(y>=0&&y<m)anchor=y;
  render();
};
$('matrix').onkeydown=ev=>{
  const keys={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]};
  if(!Object.hasOwn(keys,ev.key))return;
  ev.preventDefault();
  const [dx,dy]=keys[ev.key];unit=Math.max(0,Math.min(n-1,unit+dx));anchor=Math.max(0,Math.min(m-1,anchor+dy));
  render();
};
window.addEventListener('resize',draw);
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/relu_17"))
    folder = parser.parse_args().output
    (folder / "index.html").write_text(render(folder), encoding="utf-8")
