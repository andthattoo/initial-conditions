"""Build the offline coefficient-law explorer from the saved evaluation and factors."""
import argparse
import json
from pathlib import Path

import numpy as np


def render(directory):
    raw = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    data = {k: raw[k] for k in ("selected", "samples", "teacher_accuracy", "reference_accuracy")}
    keys = ("name", "stage", "rank", "bits", "scalars", "bytes", "accuracy",
            "disagreements", "relative", "val_disagreements")
    rows = [{k: r[k] for k in keys} for r in raw["rows"]]
    names = {r["name"] for r in rows}
    if len(names) != len(rows) or data["selected"] not in names:
        raise ValueError("Expected distinct candidate names and a matching selection")
    with np.load(directory / "illustration.npz", allow_pickle=False) as pack:
        g, u, v, target = (pack[k].astype(float) for k in ("g", "u", "v", "target"))
    rank = g.shape[1]
    if (rank == 0 or g.shape != (10, rank) or u.shape != (32, rank)
            or v.shape != (32, rank) or target.shape != (10, 32, 32)):
        raise ValueError("Unexpected coefficient-law dimensions")
    # Sort by each term's Frobenius norm across all active entries, once for
    # every block. Discard the unused output padding from this calculation.
    row_energy = np.sum(u**2, axis=0)
    active = np.sum(g[:9]**2, axis=0)*row_energy + g[9]**2*np.sum(u[:10]**2, axis=0)
    order = np.argsort(-active*np.sum(v**2, axis=0), kind="stable")
    data.update(g=g.tolist(), u=u.tolist(), v=v.tolist(), target=target.tolist(),
                order=order.tolist(), rows=rows)
    replicas = directory / "replication.json"
    if replicas.exists():
        data["replications"] = json.loads(replicas.read_text(encoding="utf-8"))["summaries"]
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", encoded)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>One law for ten blocks · Initial Conditions 23</title>
<style>
:root{--ink:#172e31;--muted:#526965;--paper:#f6f4ed;--line:#d7dfd9;--teal:#007468;--rust:#ae461f;--card:#fffefa;--mint:#edf3ed}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1160px,94%);margin:24px auto 42px}
header,footer,.row,.controls,label,.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.row{justify-content:space-between}
header,footer,p,label,th,.legend{font-size:14px;color:var(--muted)}
footer{margin-top:20px}
a{color:var(--teal);text-underline-offset:3px}
h1,h2,h3,.formula{font:normal clamp(38px,5vw,66px)/1.07 Georgia,serif;letter-spacing:-.036em;margin:0}
h1{margin-top:20px}
h2{font-size:clamp(27px,3vw,34px)}
h3{font-size:23px}
p{margin:8px 0}
strong,tbody th{color:var(--ink)}
.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:750;color:var(--teal)}
#intro{max-width:885px;font-size:17px}
.card{margin-top:18px;padding:clamp(14px,2.1vw,28px);background:var(--card);border:1px solid var(--line);border-radius:20px}
select,button{background:var(--card);border:1px solid #bdccc8;border-radius:9px;padding:8px 10px;color:var(--ink);font:600 14px system-ui,sans-serif;cursor:pointer;max-width:100%}
select:hover,button:hover{background:#e2eee8}
button:disabled{opacity:.55;cursor:default}
label{gap:7px;min-width:0}
:focus-visible{outline:3px solid #c77922;outline-offset:3px}
.formula{font-size:clamp(21px,2.4vw,30px);color:var(--teal);white-space:nowrap;letter-spacing:0}
.formula sub{font-size:55%}
#tuning{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:16px;align-items:center;border-top:1px solid var(--line);margin-top:15px;padding-top:14px}
#rank{margin:0;accent-color:var(--teal);width:100%;cursor:pointer}
#count{min-width:80px;text-align:right}
#strip{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:7px;margin-bottom:16px}
#strip button{padding:9px 2px;color:var(--muted);font-size:13px;font-weight:600}
#strip button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}
#strip canvas{width:min(64px,95%);height:auto;margin:0 auto 6px;image-rendering:pixelated;cursor:pointer}
#strip button:nth-child(7),#strip button:last-child{border-left-width:4px}
#maps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px;margin-top:18px}
figure{margin:0}
figcaption{display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap}
figcaption strong{font:normal 23px/1.2 Georgia,serif;letter-spacing:-.02em}
figcaption span{color:var(--muted);font:14px ui-monospace,monospace}
canvas{display:block;width:100%;margin:9px 0;cursor:crosshair;touch-action:manipulation}
.legend{gap:5px;font-size:12px}
.legend i{height:8px;flex:1;background:linear-gradient(to right,#b7441a,#f7f4e9,#006960);border-radius:4px}
#inspect{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.3fr);gap:20px;background:var(--mint);padding:18px;border-radius:14px;margin-top:16px}
#inspect p{margin-bottom:0}
#values{font:15px/1.55 ui-monospace,monospace;color:var(--teal);overflow-wrap:anywhere}
#partial,#selected{color:var(--teal);font-weight:650;overflow-wrap:anywhere}
table{width:100%;font-size:14px;border-collapse:collapse;margin:12px 0}
th,td{text-align:right;padding:8px 6px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}
tbody th{max-width:240px;overflow-wrap:anywhere}
tbody tr.active{background:var(--mint)}
thead th{font-size:12px;vertical-align:bottom;line-height:1.3}
tbody small{display:block;color:var(--muted);font-weight:500}
@media(max-width:850px){
#maps{gap:14px}
#strip{grid-template-columns:repeat(5,minmax(0,1fr))}
#inspect{grid-template-columns:minmax(0,1fr);gap:12px}
table,tbody{display:block}
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px 0;border-bottom:1px solid var(--line);padding:8px}
th,td{border:0}
tbody th{grid-column:span 4;max-width:100%}
td{text-align:left;padding:2px;font-size:13px}
td:before{content:attr(data-label);font-size:11px;display:block;color:var(--muted)}
}
@media(max-width:640px){
#intro{font-size:15px}
select,button{padding:7px;font-size:13px}
#maps{grid-template-columns:repeat(2,minmax(0,1fr));gap:15px 10px}
#maps figure:last-child{grid-column:span 2;width:min(78%,265px);justify-self:center}
figcaption strong{font-size:18px}
figcaption span{font-size:12px}
.legend{font-size:10px}
#tuning{grid-template-columns:1fr auto;gap:12px}
#rank{grid-row:2;grid-column:span 2}
#inspect{padding:12px}
#strip{gap:5px}
#strip button{font-size:11px}
#values{font-size:13px}
.eyebrow{font-size:11px}
tbody tr{grid-template-columns:repeat(3,minmax(0,1fr))}
tbody th{grid-column:span 3}
}
</style>
</head>
<body>
<main>
<header><span class="eyebrow">Initial Conditions · 23</span><a href="../../reports/EXPERIMENT_23.md">Experiment notes ↗</a></header>
<h1>One law for ten weight blocks</h1>
<p id="intro">Each term multiplies a row factor by a column factor to form a pattern. Ten sets of mixing weights reuse those patterns across the network. Change the block or add terms to see how individual coefficients emerge.</p>
<section class="card">
<div class="row"><h2>Explore the reconstruction</h2>
<div class="formula" aria-label="Each weight is the sum over r of G b r times U i r times V j r">
W<sub>bij</sub> = ∑<sub>r</sub> G<sub>br</sub> U<sub>ir</sub> V<sub>jr</sub></div></div>
<div id="tuning">
<label for="rank">Terms included <strong id="count"></strong></label><input id="rank" type="range" min="1" step="1">
<button id="reset">Full rank</button>
</div>
<p id="order">The heatmaps compare the selected law with its regularized starting target. The first six blocks use a new fit to the original ring’s preactivations. The slider adds terms in decreasing order of their Frobenius norm across the ten blocks. Partial sums illustrate the selected model. The table shows separately evaluated candidates.</p>
<p id="pattern" class="eyebrow"></p>
<div id="strip" aria-label="Weight block"></div>
<div class="row"><h3 id="title"></h3><span id="partial"></span></div>
<p id="description"></p>
<div id="maps"></div>
<p id="hint">Select a cell or use the arrow keys to inspect it across all three maps. Orange indicates negative values and teal indicates positive values. The difference map uses its own scale.</p>
<div id="inspect">
<div>
<div class="controls">
<label>Row <select id="row"></select></label>
<label>Column <select id="col"></select></label>
<button id="peak">Largest gap</button>
</div>
<p id="cell"></p>
</div>
<div>
<span class="eyebrow" id="term"></span>
<p id="values"></p>
<p>The thumbnails show the last term alone. Its row and column factors create one shared pattern. G controls the size and sign in each block. The large generated map adds every included term.</p>
</div>
</div>
</section>
<section class="card">
<div id="replication" hidden>
<h2>Five runs on the same test split</h2>
<p>The 96-term law was selected on validation data. The 80-term comparison and rescaling before 10-bit rounding were follow-up tests. Each row summarizes the original seed and four new fits. All evaluations use the same 10,000 test images.</p>
<table aria-label="Replication results">
<thead><tr><th>Variant</th><th>Terms</th><th>Bits</th><th>Bytes</th><th>Mean accuracy</th><th>Minimum</th><th>Maximum</th><th>Mean changes</th></tr></thead>
<tbody id="reps"></tbody>
</table>
<p><a href="replication.json">All repeated measurements ↗</a> · <a href="replicas/r80_0_balanced10.flw">Compact 80-term program ↗</a></p>
</div>
<div class="row"><h2>Test results</h2>
<div class="controls"><label>Stage <select id="stage"><option value="">All stages</option></select></label>
<label>Sort by <select id="sort"><option value="bytes">Smallest file</option><option value="disagreements">Fewest changes</option><option value="accuracy">Highest accuracy</option><option value="val_disagreements">Validation changes</option></select></label></div></div>
<p id="selected"></p>
<p id="summary"></p>
<table aria-label="Frequency law benchmark results">
<thead><tr><th>Candidate</th><th>Rank</th><th>Bits</th><th>Scalars</th><th>Bytes</th><th>Validation<br>changes</th><th>Test<br>changes</th><th>Accuracy</th><th>Relative<br>error</th></tr></thead>
<tbody id="results"></tbody>
</table>
</section>
<footer><span>MNIST · Experiment 23</span><a href="metrics.json">Measured values ↗</a></footer>
</main>
<script>
'use strict';
const d=__DATA__, $=id=>document.getElementById(id);
const {g,u,v,order}=d,R=order.length;
const num=x=>x==null?'—':x.toLocaleString('en-US');
const pct=x=>x==null?'—':(100*x).toFixed(2)+'%';
const sci=x=>x==null?'—':x===0?'0':x.toExponential(3).replace('e-','e−');
const fmt=x=>Math.abs(x)<.001&&x!==0?sci(x):x.toPrecision(5);
const labels=['Reference','Generated','Generated − reference'];
let block=0,rank=R,row=0,col=0,height=32,peak=0,current;
$('rank').max=R;$('rank').value=R;
for(let i=0;i<32;i++)$('col').add(new Option(String(i+1),String(i)));
for(let b=0;b<10;b++){
 const btn=document.createElement('button');btn.id='b'+b;
 btn.textContent=b<6?'DCT '+(b+1):b<9?'Hidden '+(b-5):'Output';
 const thumb=document.createElement('canvas');
 thumb.width=thumb.height=32;thumb.id='thumb'+b;thumb.setAttribute('aria-hidden','true');
 btn.prepend(thumb);btn.onclick=()=>loadBlock(b);
 $('strip').append(btn);
}
for(const [i,name] of labels.entries()){
 const fig=document.createElement('figure');
 fig.innerHTML='<figcaption><strong>'+name+'</strong><span id="value'+i+'"></span></figcaption>'+
  '<canvas id="map'+i+'" tabindex="0" role="group" aria-describedby="hint" aria-label="'+name+'"></canvas>'+
  '<div class="legend"><span id="lo'+i+'"></span><i></i><span id="hi'+i+'"></span></div>';
 $('maps').append(fig);
 const el=$('map'+i);
 el.onclick=e=>{
  const box=el.getBoundingClientRect();
  row=Math.min(height-1,Math.floor((e.clientY-box.top)/box.height*height));
  col=Math.min(31,Math.floor((e.clientX-box.left)/box.width*32));
  inspect();
 };
 el.onkeydown=e=>{
  const keys={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]};
  if(!Object.hasOwn(keys,e.key))return;
  e.preventDefault();
  const [dx,dy]=keys[e.key];col=Math.max(0,Math.min(31,col+dx));row=Math.max(0,Math.min(height-1,row+dy));
  inspect();
 };
}
function loadBlock(b){
 block=b;height=b===9?10:32;
 for(let i=0;i<10;i++)$('b'+i).setAttribute('aria-pressed',String(i===b));
 $('row').replaceChildren(...Array.from({length:height},(_,i)=>new Option(String(i+1),String(i))));
 $('title').textContent=b<6?'DCT frequencies '+(32*b+1)+'–'+(32*b+32):b<9?'Hidden map '+(b-5):'Digit readout';
 $('description').textContent=b<6?
  'The first map uses 192 discrete cosine transform coefficients in radial order. These 32 consecutive frequencies feed 32 hidden units.':
  b<9?'Columns give the 32 inputs from hidden layer '+(b-5)+'. Each row feeds one unit in layer '+(b-4)+'.':
  'Only ten rows produce logits for digits 0 through 9. The 22 padding rows are excluded from both the maps and error calculation.';
 compute(true);
}
function compute(jump=false){
 const size=height*32;
 const target=d.target[block].slice(0,height).flat(),generated=new Float64Array(size),delta=new Float64Array(size);
 for(let k=0;k<rank;k++){
  const r=order[k],w=g[block][r];
  for(let i=0;i<height;i++){
   const a=w*u[i][r];
   for(let j=0;j<32;j++)generated[i*32+j]+=a*v[j][r];
  }
 }
 let norm=0,err=0,scale=0,max=0;
 peak=0;
 for(let k=0;k<size;k++){
   const gap=generated[k]-target[k];
   delta[k]=gap;norm+=target[k]**2;err+=gap**2;
   scale=Math.max(scale,Math.abs(target[k]),Math.abs(generated[k]));
   if(Math.abs(gap)>max){max=Math.abs(gap);peak=k}
 }
 current={arrays:[target,generated,delta],scales:[scale,scale,max]};
 $('count').textContent=rank+' / '+R;patterns();
 $('partial').textContent=norm?'Relative block error '+sci(Math.sqrt(err/norm)):'Absolute block error '+sci(Math.sqrt(err));
 if(jump){row=Math.floor(peak/32);col=peak%32}
 inspect();
}
function color(x){
 const rgb=x<0?[183,68,26]:[0,105,96];
 return 'rgb('+[247,244,233].map((c,k)=>Math.round(c+(rgb[k]-c)*Math.abs(x))).join(',')+')';
}
function patterns(){
 const r=order[rank-1];
 const shape=Array.from({length:1024},(_,k)=>u[Math.floor(k/32)][r]*v[k%32][r]);
 const scale=Math.max(...g.map((weights,b)=>{
  const limit=b===9?320:1024;
  return Math.abs(weights[r])*Math.max(...shape.slice(0,limit).map(Math.abs));
 }));
 $('pattern').textContent='Last term across blocks · factor '+(r+1)+' · shared color scale';
 g.forEach((weights,b)=>{
  const el=$('thumb'+b),c=el.getContext('2d');
  el.parentElement.title='Factor '+(r+1)+' · G = '+fmt(weights[r]);
  c.clearRect(0,0,32,32);
  for(let k=0;k<(b===9?320:1024);k++){
   c.fillStyle=color(scale?weights[r]*shape[k]/scale:0);
   c.fillRect(k%32,Math.floor(k/32),1,1);
  }
 });
}
function draw(){
 for(const i of [0,1,2]){
  const el=$('map'+i),w=el.clientWidth,ratio=window.devicePixelRatio||1;
  el.style.height=w*height/32+'px';el.width=Math.round(w*ratio);el.height=Math.round(w*height/32*ratio);
  const c=el.getContext('2d'),step=el.width/32,m=current.scales[i],values=current.arrays[i];
  for(let y=0;y<height;y++)for(let x=0;x<32;x++){
   c.fillStyle=color(m?values[32*y+x]/m:0);
   c.fillRect(Math.floor(x*step),Math.floor(y*step),Math.ceil(step)+1,Math.ceil(step)+1);
  }
  c.strokeStyle='white';c.lineWidth=Math.min(4*ratio,step*.6);
  c.strokeRect(col*step,row*step,step,step);
  c.strokeStyle='#172e31';c.lineWidth=Math.min(2*ratio,step*.3);
  c.strokeRect(col*step,row*step,step,step);
  $('lo'+i).textContent=m?'−'+fmt(m):'0';$('hi'+i).textContent=fmt(m);
 }
}
function inspect(){
 $('row').value=row;$('col').value=col;
 const k=32*row+col,r=order[rank-1],a=g[block][r],b=u[row][r],c=v[col][r];
 current.arrays.forEach((v,i)=>{
  $('value'+i).textContent=fmt(v[k]);$('value'+i).title=String(v[k]);
 });
 $('term').textContent='Last term · G × U × V · factor '+(r+1);
 $('values').textContent=fmt(a)+' × '+fmt(b)+' × '+fmt(c)+' = '+fmt(a*b*c);
 const sender=block<6?'frequency '+(block*32+col+1):'unit '+(col+1);
 $('cell').textContent='From '+sender+' to '+(block===9?'digit '+row:'unit '+(row+1))+'. The largest absolute gap here is '+fmt(current.scales[2])+'.';
 draw();
}
$('row').onchange=e=>{row=Number(e.target.value);inspect()};
$('col').onchange=e=>{col=Number(e.target.value);inspect()};
$('peak').onclick=()=>{row=Math.floor(peak/32);col=peak%32;inspect()};
$('rank').oninput=e=>{rank=Number(e.target.value);compute()};
$('reset').onclick=()=>{$('rank').value=R;rank=R;compute()};
window.addEventListener('resize',draw);
const chosen=d.rows.find(o=>o.name===d.selected);
$('selected').textContent='Selected model · '+chosen.name+' · '+num(chosen.scalars)+' scalars · '+num(chosen.bytes)+' bytes';
$('summary').textContent='On '+num(d.samples)+' test images, the teacher reached '+pct(d.teacher_accuracy)+' accuracy and the 192-frequency model from Experiment 22 reached '+pct(d.reference_accuracy)+'. Changes and relative logit error are measured against the original teacher. Scalars count learned factors. File sizes also include quantizer scales and headers.';
for(const stage of new Set(d.rows.map(o=>o.stage)))$('stage').add(new Option(stage,stage));
function table(){
 const key=$('sort').value,sign=key==='accuracy'?-1:1;
 const visible=d.rows.filter(o=>!$('stage').value||o.stage===$('stage').value);
 visible.sort((a,b)=>sign*(a[key]-b[key])||a.bytes-b.bytes||a.name.localeCompare(b.name));
 $('results').replaceChildren(...visible.map(item=>{
   const tr=document.createElement('tr'),th=document.createElement('th'),tag=document.createElement('small');
   th.scope='row';th.textContent=item.name;tag.textContent=item.stage+(item===chosen?' · Selected':'');
   tr.classList.toggle('active',item===chosen);th.append(tag);tr.append(th);
   const values=[num(item.rank),num(item.bits),num(item.scalars),num(item.bytes),num(item.val_disagreements),num(item.disagreements),pct(item.accuracy),sci(item.relative)];
   ['Rank','Bits','Scalars','Bytes','Validation','Changes','Accuracy','Relative error'].forEach((label,i)=>{
     const td=tr.insertCell();td.textContent=values[i];td.dataset.label=label;
   });
   return tr;
 }));
}
$('stage').onchange=table;$('sort').onchange=table;
if(d.replications){
 $('replication').hidden=false;
 const modes={primary:'Original precision',plain10:'Plain rounding',balanced10:'Balanced rounding'};
 for(const r of d.replications){
  const tr=$('reps').insertRow();
  const values=[modes[r.mode],r.rank,r.bits,num(r.bytes),pct(r.mean),pct(r.worst),pct(r.best),num(r.mean_changes)];
  ['Variant','Terms','Bits','Bytes','Mean accuracy','Minimum','Maximum','Mean changes'].forEach((label,i)=>{
   const td=tr.insertCell();td.textContent=values[i];td.dataset.label=label;
  });
 }
}
table();loadBlock(0);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mnist_23"))
    folder = parser.parse_args().output
    (folder / "index.html").write_text(render(folder), encoding="utf-8")
