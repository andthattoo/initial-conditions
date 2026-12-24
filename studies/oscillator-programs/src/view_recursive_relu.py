"""Build the offline three-ReLU coverage viewer from the exported measurements."""
import argparse
import json
from pathlib import Path


def load_scan(directory):
    scan = json.loads((directory / "scan.json").read_text(encoding="utf-8"))
    counts = scan["coverage"]
    n = len(counts)
    if not n or not scan["selected_patches"]:
        raise ValueError("Missing coverage or patch selection")
    seen = [[0] * n for _ in range(n)]
    patches = []
    for patch in scan["selected_patches"]:
        m2, m3 = patch["m2"], patch["m3"]
        if any(len(m) != n or any(v not in (0, 1) for v in m) for m in (m2, m3)):
            raise ValueError("Invalid activation mask")
        new = 0
        for i, active in enumerate(m3):
            if active:
                for j, value in enumerate(m2):
                    if value:
                        new += seen[i][j] == 0
                        seen[i][j] += 1
        if new != patch["new"]:
            raise ValueError("Patch gain disagrees with inferred gate pairs")
        patches.append(dict(m2=m2, m3=m3, new=new))
    if seen != counts:
        raise ValueError("Coverage counts disagree with selected patches")
    return dict(queries=scan["queries"], first_queries=scan["first_queries"],
                outer=len(scan["paths"]), inner=len(scan["inner"]), patches=patches, n=n)


def render(directory):
    raw = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    data = {"samples": raw["samples"]}
    keys = ("first_matched", "second_matched", "third_matched", "third_coefficients",
            "mismatches", "tests", "ring_ticks", "invisible")
    data["certificate"] = {k: raw["certificate"][k] for k in keys}
    for mode in ("exact", "float64"):
        data[mode] = load_scan(directory / mode)
        for k in ("relative_fp64", "relative_fp32", "scalars", "period"):
            data[mode][k] = raw[mode][k]
    if data["exact"]["n"] != data["float64"]["n"]:
        raise ValueError("Incompatible model widths")
    for edge in data["certificate"]["invisible"]:
        i, j = edge["recovered_row"], edge["recovered_col"]
        if not (0 <= i < data["exact"]["n"] and 0 <= j < data["exact"]["n"]):
            raise ValueError("Invalid certified coordinates")
        if any(p["m3"][i] and p["m2"][j] for p in data["exact"]["patches"]):
            raise ValueError("Certified cell was exposed in the exact scan")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Recovering three nonlinear layers · Initial Conditions 18</title>
<style>
:root{--ink:#172e31;--muted:#526965;--paper:#f6f4ed;--line:#d7dfd9;--teal:#007468;--rust:#ae461f;--card:#fffefa;--mint:#edf3ed;--pale:#dfe7df}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1120px,94%);margin:24px auto 42px}
header,footer,.row,.legend,.legend span,.controls,label{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.row{justify-content:space-between}
header,footer,.small,article p,aside p,label{font-size:14px}
header,footer,p,.small,th{color:var(--muted)}
footer{margin-top:20px}
a{color:var(--teal);text-underline-offset:3px}
h1,h2,h3{font:normal clamp(38px,5vw,66px)/1.07 Georgia,serif;letter-spacing:-.036em;margin:0}
h1{margin-top:20px}
h2{font-size:clamp(27px,3vw,34px)}
h3{font-size:24px}
p{margin:8px 0}
strong,tbody th{color:var(--ink)}
.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:750;color:var(--teal)}
#intro{max-width:870px;font-size:17px}
.card{margin-top:18px;padding:clamp(14px,2.1vw,28px);background:var(--card);border:1px solid var(--line);border-radius:20px}
.grid{display:grid;grid-template-columns:minmax(0,1.58fr) minmax(316px,1fr);gap:clamp(18px,3vw,36px);margin-top:16px}
.legend{margin-top:10px;font-size:13px;gap:6px 16px}
.legend span{gap:6px;color:var(--muted)}
.legend i{width:12px;height:12px;border-radius:2px}
canvas{display:block;width:100%;cursor:crosshair;touch-action:manipulation}
select,button{background:var(--card);border:1px solid #bdccc8;border-radius:9px;padding:8px 10px;color:var(--ink);font:600 14px system-ui,sans-serif;cursor:pointer}
select:hover,button:hover{background:#e2eee8}
button:disabled{opacity:.42;cursor:default}
label{gap:7px}
:focus-visible{outline:3px solid #c77922;outline-offset:2px}
aside{background:var(--mint);border-radius:14px;padding:20px}
.controls{margin:10px 0;gap:8px 15px}
#progress{height:9px;border-radius:6px;background:#d3ded5;overflow:hidden}
#progress i{display:block;background:var(--teal);height:100%}
#count{font:normal 35px/1.3 Georgia,serif;letter-spacing:-.018em;color:var(--teal)}
#gain{color:var(--rust)}
#step{width:100%;margin:12px 0 2px;accent-color:var(--teal);cursor:pointer}
#state{min-height:2.1em}
#timeline{display:flex;gap:2px;margin:9px 0}
#timeline i{height:17px;flex:1;background:#ccd8d0}
#timeline .on{background:var(--teal)}
#timeline .pick{box-shadow:0 0 0 2px var(--rust);border:1px solid var(--mint);z-index:1}
#timeline .future{opacity:.35}
hr{border:0;border-top:1px solid #cbd9ce;margin:18px 0}
.note{padding-left:12px;border-left:3px solid var(--teal);margin-top:14px}
.finding{margin:18px 0;background:#fbe9dc;border:1px solid #e8c8b3;border-radius:14px;padding:14px 20px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.finding article{flex:1;min-width:min(100%,290px)}
.finding h3,.finding p{color:#743816}
.finding p{margin:5px 0 0}
.finding button{color:#8f3518;border-color:#dbb398}
.compare{grid-template-columns:minmax(0,1.28fr) minmax(0,1fr)}
table{font-size:14px;width:100%;border-collapse:collapse;margin:15px 0 12px}
th,td{text-align:right;padding:8px 5px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}
thead th{font-size:12px;line-height:1.3;vertical-align:bottom}
tbody tr.active{background:var(--mint)}
@media(max-width:890px){
.grid{grid-template-columns:minmax(0,1fr)}
aside{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
aside hr{display:none}
}
@media(max-width:630px){
aside{padding:15px;display:block}
aside hr{display:block}
#intro{font-size:15px}
main{margin-top:15px}
.eyebrow{font-size:11px}
.legend{gap:5px 10px;font-size:12px}
th,td{font-size:12px;padding:7px 3px}
#state{min-height:0}
}
@media(max-width:460px){
table,tbody{display:block}
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px 0;border-bottom:1px solid var(--line);padding:8px}
th,td{border:0}
th{grid-column:span 3}
td{text-align:left;padding:2px}
td:before{content:attr(data-label);font-size:11px;display:block;color:var(--muted)}
}
</style>
</head>
<body>
<main>
<header><span class="eyebrow">Initial Conditions · 18</span><a href="../../reports/EXPERIMENT_18.md">Experiment notes ↗</a></header>
<h1>Recovering three nonlinear layers</h1>
<p id="intro"></p>
<div id="findings"></div>
<section class="card" aria-labelledby="heading">
<div class="row"><h2 id="heading" tabindex="-1">Which weights can we see?</h2>
<label>Observations<select id="mode"><option value="exact">Exact</option><option value="float64">FP64</option></select></label></div>
<p class="small">Each cell is one weight from a second-layer unit to a third-layer unit. A local slope reveals the weight when both gates open together. Color counts how many selected input regions expose that pair.</p>
<div class="grid">
<div>
<canvas id="matrix" tabindex="0" role="group" aria-describedby="hint" aria-label="Joint activation counts by third-layer row and second-layer column"></canvas>
<div class="legend" id="legend"></div>
<p id="hint" class="small">Select a cell or use the arrow keys to inspect a weight. Unit numbers follow the recovery order within each run.</p>
</div>
<aside>
<div>
<div class="row"><label for="step" class="eyebrow">Input regions used</label><strong id="stepLabel"></strong></div>
<input type="range" id="step" min="0" step="1">
<div class="row"><button id="prev">← Previous</button><button id="next">Next →</button></div>
<hr>
<p><strong id="count"></strong><br>weights exposed so far</p>
<div id="progress"><i id="fill"></i></div>
<p id="gain"></p>
<p id="scan"></p>
</div>
<hr>
<div>
<span class="eyebrow">Inspect one weight</span>
<div class="controls">
<label>Row<select id="row"></select></label>
<label>Column<select id="col"></select></label>
</div>
<h3 id="state" aria-live="polite"></h3>
<div id="timeline" aria-hidden="true"></div>
<p id="explain"></p>
<button id="first">Jump to first exposure</button>
</div>
</aside>
</div>
</section>
<section class="card grid compare">
<article>
<h2>How close is the oscillator?</h2>
<table aria-label="Relative errors on fresh inputs">
<thead><tr><th scope="col">Observations</th><th scope="col">I/O queries</th><th scope="col">FP64 run</th><th scope="col">FP32 run</th></tr></thead>
<tbody id="results"></tbody>
</table>
<p id="metric"></p>
<p id="runtime" class="note"></p>
</article>
<article>
<h2>Checking exact equivalence</h2>
<p id="certificate"></p>
<p id="ring" class="note"></p>
</article>
</section>
<footer><span>Three nonlinear layers · Experiment 18</span><a href="metrics.json">Measured values ↗</a></footer>
</main>
<script>
'use strict';
const data=__DATA__, $=id=>document.getElementById(id);
const {n}=data.exact, cert=data.certificate;
const num=x=>x.toLocaleString('en-US');
const sci=x=>x===null?'—':x===0?'0':x.toExponential(3).replace('e-','e−');
const palette=['#dfe7df','#94d1bb','#479b8d','#075951','#efab51'];
const invisible=cert.invisible.filter(e=>e.proof.verified);
const labels=['Unseen so far','Once','2–3 times','4+ times','First seen here'];
function addLegend(color,label,id){
  const item=document.createElement('span'),chip=document.createElement('i');
  chip.style.background=color;item.append(chip,label);item.id=id;$('legend').append(item);
}
const rust='#ac381a', purple='#6e4889';
for(const e of invisible){
  const box=document.createElement('section'),article=document.createElement('article');
  const h=document.createElement('h3'),p=document.createElement('p'),btn=document.createElement('button');
  h.textContent='A weight the output cannot reveal';
  p.textContent='The extractor set one unseen weight to zero. A separate audit used the original weights to verify '+num(e.proof.inequalities)+' rational inequalities across '+num(e.proof.subsets)+' subsets. Whenever the source unit fires, the receiving unit stays off with either weight. Every real input gives the same output.';
  btn.textContent='Inspect the certified pair ↓';
  btn.onclick=()=>{
    $('mode').value='exact';selectRun();row=e.recovered_row;col=e.recovered_col;inspect();
    $('matrix').focus({preventScroll:true});$('heading').scrollIntoView({block:'start'});
  };
  article.append(h,p);box.className='finding';box.append(article,btn);$('findings').append(box);
}
labels.forEach((text,i)=>addLegend(palette[i],text,'bin'+i));
addLegend(rust,'Certified invisible','certified');
addLegend(purple,'Never exposed in this run','never');
$('intro').textContent='The teacher has three layers of '+n+' ReLU units and no biases. The extractor reads only input and output vectors. A separate audit compares the result with the trained weights.';
$('metric').textContent='Each error is the relative Frobenius norm across all outputs on '+num(data.samples)+' fresh vectors. Even with exact observations the oscillator uses floating-point arithmetic.';
$('certificate').textContent='The exact reconstruction matched '+cert.first_matched+' first-layer directions, '+cert.second_matched+' second-layer directions and '+cert.third_matched+' output directions up to reordering and positive scaling. The audit matched '+num(cert.third_coefficients)+' of '+num(n*n)+' weights in the third map directly.';
$('ring').textContent='The rational arithmetic ring runs for '+cert.ring_ticks+' ticks. It produced '+num(cert.mismatches)+' mismatches in '+num(cert.tests)+' exact scalar checks.';
for(const mode of ['exact','float64']){
  const d=data[mode],tr=$('results').insertRow(),th=document.createElement('th');
  tr.id='run-'+mode;th.scope='row';th.textContent=mode==='exact'?'Exact':'FP64';tr.append(th);
  for(const [text,label] of [[num(d.queries),'I/O queries'],[sci(d.relative_fp64),'FP64 run'],[sci(d.relative_fp32),'FP32 run']]){
    const td=tr.insertCell();td.textContent=text;td.dataset.label=label;
  }
}
for(const id of ['row','col'])for(let i=1;i<=n;i++)$(id).add(new Option(String(i),String(i)));
let series,step,row,col,geom,counts,latest,missing;
function certified(i,j){
  return $('mode').value==='exact' && invisible.find(e=>e.recovered_row===i&&e.recovered_col===j);
}
function draw(){
  const el=$('matrix'),w=el.clientWidth,left=42,top=39,dx=(w-left-6)/n,h=Math.ceil(top+n*dx+5);
  const dpr=window.devicePixelRatio||1;
  el.style.height=h+'px';el.width=Math.round(w*dpr);el.height=Math.round(h*dpr);
  const g=el.getContext('2d');g.scale(dpr,dpr);
  geom={left,top,dx};
  g.font='12px system-ui, sans-serif';g.textAlign='center';g.textBaseline='middle';
  g.fillStyle='#526965';g.fillText('Second-layer unit',left+dx*n/2,8);
  g.save();g.translate(8,top+dx*n/2);g.rotate(-Math.PI/2);g.fillText('Third-layer unit',0,0);g.restore();
  const skipX=Math.ceil(22/dx),skipY=Math.ceil(16/dx);
  function show(i,chosen,every){
    return i===chosen || (i%every===0 && Math.abs(i-chosen)>=every);
  }
  for(let j=0;j<n;j++){
    if(!show(j,col,skipX))continue;
    g.fillStyle=j===col?'#ae461f':'#526965';
    g.fillText(String(j+1),left+dx*(j+.5),top-12);
  }
  g.textAlign='right';
  const gap=Math.max(.6,dx*.1);
  for(let i=0;i<n;i++){
    const y=top+i*dx;
    if(show(i,row,skipY)){
      g.fillStyle=i===row?'#ae461f':'#526965';
      g.fillText(String(i+1),left-6,y+dx/2);
    }
    for(let j=0;j<n;j++){
      const count=counts[i][j];
      const isNew=count===1&&latest.m3[i]&&latest.m2[j];
      g.fillStyle=missing[i][j]?(certified(i,j)?rust:purple):palette[isNew?4:count>=4?3:count>=2?2:count];
      g.fillRect(left+j*dx+gap/2,y+gap/2,dx-gap,dx-gap);
    }
  }
  g.lineWidth=1;g.strokeStyle='#ae461f';
  g.strokeRect(left+col*dx,top,dx,n*dx);
  g.strokeRect(left,top+row*dx,n*dx,dx);
  const x=left+col*dx, y=top+row*dx;
  g.lineWidth=2;g.strokeStyle='#fffefa';
  g.strokeRect(x+1.5,y+1.5,dx-3,dx-3);
  g.strokeStyle='#ae461f';g.strokeRect(x+.5,y+.5,dx-1,dx-1);
}
function inspect(){
  $('row').value=row+1;$('col').value=col+1;
  const hits=series.map(p=>p.m3[row]&&p.m2[col]),first=1+hits.findIndex(Boolean);
  const count=counts[row][col];
  $('state').textContent=count===0?'Unseen so far':count===1?'Exposed once':'Exposed '+count+' times';
  $('timeline').replaceChildren(...hits.map((v,i)=>{
    const bit=document.createElement('i');bit.className=(v?'on ':'')+(i===step-1?'pick ':'')+(i>=step?'future':'');return bit;
  }));
  $('explain').textContent=(first?'First exposed in region '+first+'. ':'No selected region exposed this pair. ')+'Each mark represents a region in order. Teal marks indicate both gates opened. Later regions are faded.';
  const e=certified(row,col);
  if(e){
    $('state').textContent='Certified invisible';
    $('explain').textContent='The teacher used '+e.teacher_value.toPrecision(6)+' at row '+(e.teacher_row+1)+', column '+(e.teacher_col+1)+' in its own ordering. The extracted map uses zero. The two gates can never open together.';
  }else if(!first){
    $('state').textContent='Never exposed in this run';
    $('explain').textContent='None of the selected regions opened both gates. This observation alone cannot establish that the weight is invisible for every input.';
  }
  $('first').hidden=!first;
  $('first').disabled=!first||step===first;
  $('first').onclick=()=>move(first);
  draw();
}
function move(value){
  step=Math.min(series.length,Math.max(0,value));
  $('step').value=step;$('stepLabel').textContent=step+' / '+series.length;
  $('prev').disabled=step===0;$('next').disabled=step===series.length;
  latest=series[step-1];
  counts=Array.from({length:n},()=>Array(n).fill(0));
  for(let k=0;k<step;k++){
    const p=series[k];
    for(let i=0;i<n;i++)if(p.m3[i])for(let j=0;j<n;j++)if(p.m2[j])counts[i][j]++;
  }
  const total=counts.flat().filter(Boolean).length;
  $('count').textContent=num(total)+' / '+num(n*n);
  $('fill').style.width=(100*total/(n*n))+'%';
  $('gain').textContent=step?'Region '+step+' adds '+num(latest.new)+' new '+(latest.new===1?'weight.':'weights.'):'Advance to the first region to see the initial coverage.';
  inspect();
}
function selectRun(){
  const mode=$('mode').value,d=data[mode];
  series=d.patches;$('step').max=series.length;
  for(const name of ['exact','float64'])$('run-'+name).classList.toggle('active',name===mode);
  $('scan').textContent='The first scan used '+num(d.first_queries)+' queries across '+d.outer+' paths. The next '+num(d.inner)+' paths explored the region where all first-layer gates open.';
  $('runtime').textContent='The selected oscillator stores '+num(d.scalars)+' scalars and advances '+num(d.period)+' ticks per input.';
  missing=Array.from({length:n},()=>Array(n).fill(false));
  row=0;col=0;
  let last=0,unverified=false;
  for(let i=0;i<n;i++)for(let j=0;j<n;j++){
    const pos=series.findIndex(p=>p.m3[i]&&p.m2[j]);
    if(pos<0){
      missing[i][j]=true;
      if(!certified(i,j))unverified=true;
    }
    const priority=certified(i,j)?series.length+1:pos<0?series.length:pos;
    if(priority>last){last=priority;row=i;col=j}
  }
  $('certified').style.display=mode==='exact'&&invisible.length?'flex':'none';
  $('never').style.display=unverified?'flex':'none';
  move(series.length);
}
$('mode').onchange=selectRun;
$('step').oninput=e=>move(Number(e.target.value));
$('prev').onclick=()=>move(step-1);$('next').onclick=()=>move(step+1);
$('row').onchange=e=>{row=Number(e.target.value)-1;inspect()};
$('col').onchange=e=>{col=Number(e.target.value)-1;inspect()};
$('matrix').onclick=e=>{
  const r=e.currentTarget.getBoundingClientRect(),{left,top,dx}=geom;
  const x=Math.floor((e.clientX-r.left-left)/dx),y=Math.floor((e.clientY-r.top-top)/dx);
  if(x>=0&&x<n)col=x;
  if(y>=0&&y<n)row=y;
  inspect();
};
$('matrix').onkeydown=e=>{
  const keys={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]};
  if(!Object.hasOwn(keys,e.key))return;
  e.preventDefault();
  const [dx,dy]=keys[e.key];col=Math.max(0,Math.min(n-1,col+dx));row=Math.max(0,Math.min(n-1,row+dy));
  inspect();
};
window.addEventListener('resize',draw);
selectRun();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/relu_18"))
    folder = parser.parse_args().output
    (folder / "index.html").write_text(render(folder), encoding="utf-8")
