"""Build the offline MNIST compression viewer from the exported benchmark."""
import argparse
import json
import math
from pathlib import Path


def frontier(rows):
    """Minimize file size and changed predictions. Preserve ties at the same point."""
    best = {}
    for r in rows:
        size, errors = r["bytes"], r["disagreements"]
        best[size] = min(errors, best.get(size, math.inf))
    points, minimum = set(), math.inf
    for size, errors in sorted(best.items()):
        if errors < minimum:
            points.add((size, errors))
            minimum = errors
    return [r["name"] for r in rows if (r["bytes"], r["disagreements"]) in points]


def render(directory):
    raw = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    data = {k: raw[k] for k in ("baseline_bytes", "baseline_scalars", "samples",
                                "teacher_accuracy", "selected")}
    keys = ("name", "method", "inputs", "bits", "bytes", "scalars", "disagreements",
            "accuracy", "relative", "val_disagreements")
    rows = [{k: row[k] for k in keys} for row in raw["rows"]]
    names = {row["name"] for row in rows}
    if len(names) != len(rows) or data["selected"] not in names:
        raise ValueError("Expected unique names and a validation selection")
    if min(data["baseline_bytes"], data["samples"], data["baseline_scalars"]) <= 0:
        raise ValueError("Invalid baseline or sample count")
    for row in rows:
        if row["bytes"] <= 0 or not 0 <= row["disagreements"] <= data["samples"]:
            raise ValueError("Invalid size or changed prediction count")
    budgets = raw.get("budgets", {})
    if any(name not in names for name in budgets.values()):
        raise ValueError("Unknown budget selection")
    data.update(rows=rows, frontier=frontier(rows), budgets=budgets,
                validation=raw.get("validation"))
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", encoded)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MNIST compression · Initial Conditions 22</title>
<style>
:root{--ink:#172e31;--muted:#526965;--paper:#f6f4ed;--line:#d7dfd9;--teal:#007468;--rust:#ae461f;--card:#fffefa;--mint:#edf3ed}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1140px,94%);margin:24px auto 42px}
header,footer,.row,.controls,label,.legend,.legend span{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.row{justify-content:space-between}
header,footer,p,label,dt,th,.legend{font-size:14px;color:var(--muted)}
footer{margin-top:20px}
a{color:var(--teal);text-underline-offset:3px}
h1,h2,h3{font:normal clamp(38px,5vw,66px)/1.07 Georgia,serif;letter-spacing:-.036em;margin:0}
h1{margin-top:20px}
h2{font-size:clamp(27px,3vw,34px)}
h3{font-size:24px;overflow-wrap:anywhere}
p{margin:8px 0}
strong,tbody th{color:var(--ink)}
.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:750;color:var(--teal)}
#intro{max-width:895px;font-size:17px}
.card{margin-top:18px;padding:clamp(14px,2.1vw,28px);background:var(--card);border:1px solid var(--line);border-radius:20px}
select,button{background:var(--card);border:1px solid #bdccc8;border-radius:9px;padding:8px 10px;color:var(--ink);font:600 14px system-ui,sans-serif;cursor:pointer}
select:hover,button:hover{background:#e2eee8}
button:disabled{opacity:.55;cursor:default}
label{gap:7px}
:focus-visible{outline:3px solid #c77922;outline-offset:3px}
.grid{display:grid;grid-template-columns:minmax(0,2.1fr) minmax(290px,1fr);gap:clamp(16px,2.5vw,30px);margin-top:18px}
aside{background:var(--mint);border-radius:14px;padding:18px}
#name{margin:7px 0}
#method{overflow-wrap:anywhere}
#factor{font:normal 38px/1.2 Georgia,serif;color:var(--teal)}
#status{font-size:13px;font-weight:650;color:var(--rust)}
dl{margin:12px 0 0}
dl div{display:flex;align-items:center;gap:6px;justify-content:space-between;border-top:1px solid #cfddd1;padding:6px 0}
dd{font-size:15px;font-weight:625;margin:0}
.legend{gap:6px 14px;font-size:13px}
.legend span{gap:7px}
.legend i{width:11px;height:11px;border-radius:50%;background:#a6b9b3}
.legend .front{background:var(--teal)}
.legend .choice{background:transparent;border:2px solid #5b569c;border-radius:1px;transform:rotate(45deg)}
.legend .selected{background:transparent;border:2px solid var(--rust)}
#chart{display:block;width:100%;height:345px;cursor:crosshair;touch-action:manipulation}
#hint{font-size:13px}
.note{padding-left:12px;border-left:3px solid var(--teal);margin-top:14px}
table{width:100%;font-size:14px;border-collapse:collapse;margin:12px 0}
th,td{text-align:right;padding:8px 6px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}
tbody th{max-width:240px}
tbody button{padding:1px 3px;text-align:left;background:none;border:0;color:var(--teal);overflow-wrap:anywhere;max-width:100%}
tbody tr{cursor:pointer}
tbody tr:hover{background:#f3f6f2}
tbody tr.active{background:#fbeada}
tbody tr.active button{color:var(--rust)}
thead th{font-size:12px;vertical-align:bottom;line-height:1.3}
tbody small{display:block;margin-left:3px;color:var(--muted);font-weight:500}
@media(max-width:900px){.grid{grid-template-columns:minmax(0,1fr)}aside{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}dl{margin:0}}
@media(max-width:710px){
aside{display:block}
dl{margin-top:12px}
#intro{font-size:15px}
select,button{padding:7px;font-size:13px}
.controls{gap:8px}
.eyebrow{font-size:11px}
table,tbody{display:block}
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px 0;border-bottom:1px solid var(--line);padding:8px}
th,td{border:0}
tbody th{grid-column:span 3;max-width:100%}
td{text-align:left;padding:2px;font-size:13px}
td:before{content:attr(data-label);font-size:11px;display:block;color:var(--muted)}
}
</style>
</head>
<body>
<main>
<header><span class="eyebrow">Initial Conditions · 22</span><a href="../../reports/EXPERIMENT_22.md">Experiment notes ↗</a></header>
<h1>How small can the lattice get?</h1>
<p id="intro"></p>
<section class="card">
<div class="row"><h2>Size and prediction changes</h2><div class="controls"><label id="budgetLabel">Validation limit<select id="budget"></select></label><button id="reset">Show choice</button></div></div>
<p id="limit"></p>
<div class="grid">
<article>
<div class="legend">
<span><i></i>Candidate</span><span><i class="front"></i>Pareto frontier</span>
<span><i class="choice"></i>Validation choice</span><span><i class="selected"></i>Inspecting</span>
</div>
<canvas id="chart" tabindex="0" role="group" aria-describedby="hint" aria-label="Compression factor by changed predictions on MNIST"></canvas>
<p id="hint">Select a point or use the arrow keys. Click again to cycle through nearby points. Both axes use logarithmic spacing, with one added to the change count to include zero.</p>
<p class="note">Farther right means a smaller file. Lower means fewer changes from the teacher. A point lies on the frontier when no other candidate improves one of these measures without worsening the other.</p>
</article>
<aside aria-live="polite">
<div>
<div class="eyebrow">Selected candidate</div>
<h3 id="name"></h3>
<p id="method"></p>
<strong id="factor"></strong>
<p id="status"></p>
</div>
<dl>
<div><dt>File size in bytes</dt><dd id="size"></dd></div>
<div><dt>Lattice coefficients</dt><dd id="scalars"></dd></div>
<div><dt>Test changes</dt><dd id="changes"></dd></div>
<div><dt>Validation changes</dt><dd id="validation"></dd></div>
<div><dt>Test accuracy</dt><dd id="accuracy"></dd></div>
<div><dt>Relative logit error</dt><dd id="relative"></dd></div>
</dl>
</aside>
</div>
</section>
<section class="card">
<div class="row"><h2>Compare candidates</h2><div class="controls">
<label>Order by<select id="order"><option value="bytes">Smallest file</option><option value="disagreements">Fewest changes</option><option value="accuracy">Highest accuracy</option><option value="val_disagreements">Validation changes</option></select></label>
<label><input type="checkbox" id="frontier">Frontier only</label>
</div></div>
<p id="summary"></p>
<table aria-label="Compression benchmark">
<thead><tr><th>Candidate</th><th>Bytes</th><th>Factor</th><th>Scalars</th><th>Changes</th><th>Accuracy</th><th>Logit error</th></tr></thead>
<tbody id="rows"></tbody>
</table>
<p>Changes count predictions that differ from the teacher. Accuracy compares predictions with the MNIST labels. Candidates with matching test decisions may still produce different logits. Adaptive values use up to the listed precision per pixel. File sizes include scales and metadata. The coefficient count excludes metadata and scales.</p>
</section>
<footer><span>MNIST compression · Experiment 22</span><a href="metrics.json">Measured values ↗</a></footer>
</main>
<script>
'use strict';
const d=__DATA__, $=id=>document.getElementById(id);
const front=new Set(d.frontier),rows=d.rows;
let choice=rows.find(r=>r.name===d.selected);
const num=x=>x.toLocaleString('en-US'),pct=x=>(100*x).toFixed(2)+'%';
const sci=x=>x===null?'—':x===0?'0':x.toExponential(3).replace('e-','e−');
const factor=r=>d.baseline_bytes/r.bytes,ratio=r=>factor(r).toFixed(2)+'×';
const bySize=(a,b)=>a.bytes-b.bytes||a.disagreements-b.disagreements||a.name.localeCompare(b.name);
const sequence=[...rows].sort(bySize).reverse();
let current=choice,points=[],buttons=new Map();
const limits=Object.keys(d.budgets);
for(const k of limits)$('budget').add(new Option(k+' changes',k));
if(limits.length){
 $('budget').value=limits.find(k=>d.budgets[k]===d.selected)||limits[0];
 $('limit').textContent='Each validation choice is the smallest saved program within the chosen limit'+(d.validation?' across '+num(d.validation)+' validation images':'')+'. The chart shows separate test results.';
}else{
 $('budgetLabel').style.display='none';$('limit').hidden=true;
}
$('intro').textContent='The reference stores '+num(d.baseline_scalars)+' scalars in '+num(d.baseline_bytes)+' bytes. The teacher correctly labels '+pct(d.teacher_accuracy)+' of the '+num(d.samples)+' test images. Compare the validation choice with the full compression sweep.';
$('summary').textContent=num(rows.length)+' candidates · '+num(front.size)+' on the test frontier. Compression factor divides the reference file size by the candidate file size.';
function draw(){
 const canvas=$('chart'),w=canvas.clientWidth,h=canvas.clientHeight,scale=window.devicePixelRatio||1;
 canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
 const g=canvas.getContext('2d');g.scale(scale,scale);
 const l=w<380?47:57,r=w-25,t=44,b=h-56,inner=r-l-24;
 const xs=rows.map(o=>Math.log(factor(o)));
 let min=Math.min(...xs),max=Math.max(...xs);
 if(max-min<.15){min-=.1;max+=.1}
 const x=f=>l+12+inner*(Math.log(f)-min)/(max-min);
 const peak=Math.max(1,...rows.map(o=>o.disagreements));
 const y=k=>b-10-(b-t-20)*Math.log1p(k)/Math.log1p(peak);
 function line(x1,y1,x2,y2,color='#dfe6e2'){
   g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);g.strokeStyle=color;g.lineWidth=1;g.stroke();
 }
 g.font='12px system-ui, sans-serif';g.textBaseline='middle';g.fillStyle='#526965';
 g.textAlign='left';g.fillText('Changed test predictions',0,17);
 g.textAlign='right';
 let last=b+40;
 const ticks=[0,1,2,5,10,20,50,100,200,500,1000,2000,5000,10000];
 for(const k of [...ticks.filter(k=>k<peak),peak]){
   const cy=y(k);
   if(last-cy<19||k!==peak&&cy-y(peak)<19)continue;
   line(l,cy,r,cy);g.fillText(num(k),l-7,cy);last=cy;
 }
 g.textAlign='center';g.fillText('Compression factor',l+(r-l)/2,h-12);
 const divisions=Math.max(1,Math.floor(inner/68));
 for(let k=0;k<=divisions;k++){
   const f=Math.exp(min+(max-min)*k/divisions),cx=x(f);
   line(cx,t,cx,b);g.fillText(Number(f.toPrecision(3))+'×',cx,b+17);
 }
 points=sequence.map(o=>({o,x:x(factor(o)),y:y(o.disagreements)}));
 const optimal=points.filter(p=>front.has(p.o.name));
 g.beginPath();for(const p of optimal)g.lineTo(p.x,p.y);
 g.lineWidth=1.6;g.strokeStyle='#007468';g.stroke();
 function dot(p,radius,fill,stroke,width=1){
   g.beginPath();g.arc(p.x,p.y,radius,0,Math.PI*2);g.fillStyle=fill;g.fill();
   g.lineWidth=width;g.strokeStyle=stroke;g.stroke();
 }
 for(const p of points)dot(p,4.4,'#a6b9b3','#fffefa');
 for(const p of optimal)dot(p,5,'#007468','#fffefa');
 const picked=points.find(p=>p.o===choice),active=points.find(p=>p.o===current);
 g.save();g.translate(picked.x,picked.y);g.rotate(Math.PI/4);g.strokeStyle='#5b569c';g.lineWidth=2;
 g.strokeRect(-6,-6,12,12);g.restore();
 dot(active,11,'transparent','#ae461f',2.4);
}
function select(row){
 current=row;
 $('name').textContent=row.name;
 $('method').textContent=num(row.inputs)+' '+(row.method==='Cosine refit'?'cosine coefficients':'input pixels')+' · '+num(row.bits)+(row.method==='Adaptive ring'?' nominal bits':' bits');
 $('size').textContent=num(row.bytes);$('factor').textContent=ratio(row);
 $('scalars').textContent=num(row.scalars);$('accuracy').textContent=pct(row.accuracy);
 $('changes').textContent=num(row.disagreements)+' / '+num(d.samples);
 $('validation').textContent=num(row.val_disagreements);$('relative').textContent=sci(row.relative);
 $('status').textContent=(row===choice?'Validation choice · ':'')+(front.has(row.name)?'On the test frontier':'Off the test frontier');
 for(const [item,btn] of buttons){
   btn.closest('tr').classList.toggle('active',row===item);btn.setAttribute('aria-pressed',String(row===item));
 }
 draw();
}
function table(){
 const key=$('order').value,sign=key==='accuracy'?-1:1;
 const visible=rows.filter(o=>!$('frontier').checked||front.has(o.name));
 visible.sort((a,b)=>sign*(a[key]-b[key])||bySize(a,b));
 buttons.clear();
 $('rows').replaceChildren(...visible.map(item=>{
   const tr=document.createElement('tr'),th=document.createElement('th'),btn=document.createElement('button');
   th.scope='row';btn.textContent=item.name;th.append(btn);tr.append(th);buttons.set(item,btn);
   const tags=[];
   if(item===choice)tags.push('Validation choice');
   if(front.has(item.name))tags.push('Frontier');
   if(tags.length){const tag=document.createElement('small');tag.textContent=tags.join(' · ');th.append(tag)}
   const values=[num(item.bytes),ratio(item),num(item.scalars),num(item.disagreements),pct(item.accuracy),sci(item.relative)];
   ['Bytes','Factor','Scalars','Changes','Accuracy','Logit error'].forEach((label,i)=>{
     const td=tr.insertCell();td.textContent=values[i];td.dataset.label=label;
   });
   tr.onclick=()=>{select(item);$('chart').focus({preventScroll:true});$('chart').scrollIntoView({block:'center'})};
   return tr;
 }));
 select(current);
}
function near(event){
 const rect=$('chart').getBoundingClientRect();
 const dist=p=>Math.hypot(event.clientX-rect.left-p.x,event.clientY-rect.top-p.y);
 return points.filter(p=>dist(p)<=13).sort((a,b)=>dist(a)-dist(b));
}
$('chart').onclick=e=>{
 const hits=near(e);
 if(!hits.length)return;
 const i=hits.findIndex(p=>p.o===current);
 select(hits[(i+1)%hits.length].o);
};
$('chart').onmousemove=e=>{
 const hits=near(e);
 $('chart').title=hits.map(p=>p.o.name+' · '+ratio(p.o)+' · '+num(p.o.disagreements)+' changes').join('\n');
};
$('chart').onkeydown=e=>{
 const dir={ArrowLeft:-1,ArrowRight:1,ArrowUp:1,ArrowDown:-1}[e.key];
 if(!dir)return;
 e.preventDefault();select(sequence[(sequence.indexOf(current)+dir+sequence.length)%sequence.length]);
};
$('reset').onclick=()=>{$('frontier').checked=false;current=choice;table()};
$('budget').onchange=()=>{
 choice=rows.find(r=>r.name===d.budgets[$('budget').value]);
 $('reset').onclick();
};
$('order').onchange=table;$('frontier').onchange=table;
window.addEventListener('resize',draw);table();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mnist_22"))
    folder = parser.parse_args().output
    (folder / "index.html").write_text(render(folder), encoding="utf-8")
