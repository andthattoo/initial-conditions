"""Build the offline viewer from recorded adaptive scans and independent audits."""
import argparse
import json
from pathlib import Path


def load_run(directory):
    scan = json.loads((directory / "scan.json").read_text(encoding="utf-8"))
    report = directory / "metrics.json"
    metrics = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
    cert = metrics.get("certificate", {})
    coverage = scan["coverage"]
    n = len(coverage[0])
    dead = [r["recovered_row"] for r in cert.get("dead", []) if r["proof"].get("verified")]
    omitted = dead[0] if dead else n - 1
    if len(coverage) == n - 1:
        coverage.insert(omitted, [0] * n)
    counts = [[0] * n for _ in range(n)]
    patches = []
    for patch in scan["selected_patches"]:
        m2, m3 = patch["m2"], list(patch["m3"])
        if len(m3) == n - 1:
            m3.insert(omitted, 0)
        if any(len(m) != n or any(v not in (0, 1) for v in m) for m in (m2, m3)):
            raise ValueError("Invalid activation mask")
        new = 0
        for i, active in enumerate(m3):
            if active:
                for j, value in enumerate(m2):
                    if value:
                        new += counts[i][j] == 0
                        counts[i][j] += 1
        if new != patch.get("new", new):
            raise ValueError("Invalid coverage gain")
        patches.append(dict(m2=m2, m3=m3, new=new))
    if counts != coverage or not patches:
        raise ValueError("Selected masks and coverage disagree")
    exposed = sum(p["new"] for p in patches)
    if exposed != cert.get("third_coefficients", exposed):
        raise ValueError("Audit and exposure counts disagree")

    # A missing entry acquires a label only after an independent proof.
    replaced = []
    for row in cert.get("invisible", []):
        if row["proof"].get("verified"):
            i = row["recovered_row"]
            for k, j in enumerate(row["recovered_columns"]):
                if counts[i][j] or i in dead:
                    raise ValueError("Conflicting coverage evidence")
                edge = dict(row=i, col=j)
                if "teacher_values" in row and "replacements" in row:
                    edge.update(old=row["teacher_values"][k], new=row["replacements"][k])
                replaced.append(edge)
    if any(any(counts[i]) for i in dead):
        raise ValueError("Inactive row marked as exposed")
    verified = bool(cert and cert.get("mismatches") == 0 and
                    cert.get("first_matched") == cert.get("second_matched") == n and
                    cert.get("third_matched") == scan["output_directions"] == n - len(dead) and
                    exposed + n * len(dead) + len(replaced) == n * n)
    history = scan["discovery"]
    ablation = json.loads((directory / "ablation.json").read_text(encoding="utf-8"))
    cutoff = ablation["before"]["patches"]
    if sum(p["new"] for p in patches[:cutoff]) != ablation["before"]["covered"]:
        raise ValueError("Inconsistent early program")
    return dict(ablation=ablation, n=n, patches=patches, exposed=exposed, dead=dead, replaced=replaced,
                verified=verified, queries=scan["queries"], directions=scan["output_directions"],
                prefix=scan["prefix_queries"], direction_queries=scan["direction_queries"],
                batches=len(history), paths=sum(r["paths"] for r in history),
                gained=sum(r["gained"] for r in history),
                tests=cert.get("tests"), mismatches=cert.get("mismatches"),
                samples=metrics.get("samples"), fp64=metrics.get("relative_fp64"),
                fp32=metrics.get("relative_fp32"), linear=metrics.get("linear_error"))


def render(directory):
    data = {str(seed): load_run(directory / str(seed)) for seed in (18102, 18103)}
    if any(run["n"] != 32 for run in data.values()):
        raise ValueError("Expected the two width-32 teachers")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Adaptive recovery · Initial Conditions 19</title>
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
#count{font:normal 35px/1.3 Georgia,serif;letter-spacing:-.019em;color:var(--teal)}
#gain{color:var(--rust)}
#step{width:100%;margin:12px 0 2px;accent-color:var(--teal);cursor:pointer}
#state{min-height:2.1em}
#timeline{display:flex;gap:1px;margin:9px 0}
#timeline i{height:17px;flex:1;min-width:0;background:#ccd8d0}
#timeline .on{background:var(--teal)}
#timeline .pick{box-shadow:0 0 0 2px var(--rust);border:1px solid var(--mint);z-index:1}
#timeline .future{opacity:.35}
hr{border:0;border-top:1px solid #cbd9ce;margin:18px 0}
.note{padding-left:12px;border-left:3px solid var(--teal);margin-top:14px}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:18px}
.pair button{display:block;text-align:left;background:var(--card);border-radius:16px;border:1px solid var(--line);padding:16px 21px;font-weight:400}
.pair button:hover,.pair button[aria-pressed=true]{background:var(--mint);border-color:var(--teal)}
.pair button[aria-pressed=true]{box-shadow:inset 0 0 0 1px var(--teal)}
.pair button .row{margin-bottom:8px;line-height:1.2}
.pair .then,.pair .now{display:block;line-height:1.6}
.pair .then{color:var(--muted)}
.pair .now{font-weight:600}
.verdict{font-weight:650;font-size:13px;color:var(--teal)}
#bar{display:flex;height:12px;border-radius:4px;overflow:hidden;margin:16px 0 10px}
#budget{display:grid;grid-template-columns:auto 1fr auto;gap:6px;align-items:center;font-size:14px}
#budget i{width:11px;height:11px;border-radius:2px}
#budget span{color:var(--muted)}
#explain{overflow-wrap:anywhere}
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
.pair{grid-template-columns:1fr;gap:8px}.pair button{padding:11px 14px}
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
<header><span class="eyebrow">Initial Conditions · 19</span><a href="../../reports/EXPERIMENT_19.md">Experiment notes ↗</a></header>
<h1>Finding the missing directions</h1>
<p id="intro">The previous scan could not certify these two three-layer ReLU networks. New probes target outputs that the recovered directions cannot yet explain. Select a teacher to compare the results.</p>
<div class="pair" id="pair" aria-label="Compare teachers with Experiment 18"></div>
<section class="card" aria-labelledby="heading">
<div class="row"><h2 id="heading">Which weights can we see?</h2>
<label>Teacher seed<select id="seed"><option>18102</option><option>18103</option></select></label></div>
<p class="small">Each cell connects a second-layer unit to a third-layer unit. When both gates open together, local slopes reveal the weight. Move the slider to add one input region at a time.</p>
<div class="grid">
<div>
<canvas id="matrix" tabindex="0" role="group" aria-describedby="hint" aria-label="Joint activation counts by third-layer row and second-layer column"></canvas>
<div class="legend" id="legend"></div>
<p id="hint" class="small">Select a cell or use the arrow keys to inspect a weight. Unit numbers follow the recovery order within each run.</p>
<hr>
<h3>What random tests missed</h3>
<p id="ablation"></p>
<div class="controls"><button id="beforeProbes">Before final probes</button><button id="afterProbes">After final probes</button></div>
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
<div class="controls"><button id="first">First exposure</button><button id="omitted">Next omission →</button></div>
</div>
</aside>
</div>
</section>
<section class="card grid compare">
<article>
<h2>Where did the queries go?</h2>
<p id="search"></p>
<div id="bar" aria-hidden="true"></div>
<div id="budget"></div>
<p id="cost" class="note"></p>
</article>
<article>
<h2>Did the recovery work?</h2>
<p id="certificate"></p>
<table aria-label="Relative errors on fresh inputs">
<thead><tr><th scope="col">Teacher</th><th scope="col">FP64 run</th><th scope="col">FP32 run</th><th scope="col">Linear fit</th></tr></thead>
<tbody id="results"></tbody>
</table>
<p id="metric"></p>
</article>
</section>
<footer><span>Adaptive recovery · Experiment 19</span><a href="../relu_18/extended.json">Prior scans ↗</a><a id="raw">Selected scan ↗</a><a id="audit">Selected audit ↗</a></footer>
</main>
<script>
'use strict';
const data=__DATA__, $=id=>document.getElementById(id);
const n=32,num=x=>x.toLocaleString('en-US');
const sci=x=>x==null?'—':x===0?'0':x.toExponential(3).replace('e-','e−');
const palette=['#dfe7df','#94d1bb','#479b8d','#075951','#efab51'];
const colors={replacement:'#ac381a',dead:'#614684',unresolved:'#4c5c6e'};
const prior={'18102':[60881,'32 directions · 1,009 weights'],'18103':[113013,'31 directions · scan incomplete']};
const names={replacement:'Certified replacement',dead:'Always closed',unresolved:'Unresolved'};
function legend(color,label,id){
  const item=document.createElement('span'),chip=document.createElement('i');
  chip.style.background=color;item.append(chip,label);item.id=id;$('legend').append(item);
}
['Unseen so far','Once','2–3 times','4+ times','First seen here'].forEach((text,i)=>legend(palette[i],text,'bin'+i));
for(const [id,color] of Object.entries(colors))legend(color,names[id],id);
for(const [seed,d] of Object.entries(data)){
  const btn=document.createElement('button');btn.id='btn'+seed;
  btn.innerHTML='<span class="row"><span class="eyebrow">Seed '+seed+'</span><span class="verdict">'+(d.verified?'All-input proof verified':'Proof incomplete')+'</span></span>'+
    '<span class="then">Previous · '+prior[seed][1]+'</span>'+
    '<span class="now">Adaptive · '+d.directions+' directions · '+num(d.exposed)+' weights</span>';
  btn.onclick=()=>{$('seed').value=seed;selectRun()};
  $('pair').append(btn);
  const tr=$('results').insertRow(),th=document.createElement('th');
  tr.id='run'+seed;th.scope='row';th.textContent=seed;tr.append(th);
  for(const [text,label] of [[d.fp64,'FP64 run'],[d.fp32,'FP32 run'],[d.linear,'Linear fit']]){
    const td=tr.insertCell();td.textContent=sci(text);td.dataset.label=label;
  }
}
for(const id of ['row','col'])for(let i=1;i<=n;i++)$(id).add(new Option(String(i),String(i)));
let series,step,row,col,geom,counts,latest,missing,omissions,d;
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
      g.fillStyle=missing[i][j]?colors[missing[i][j]]:palette[isNew?4:count>=4?3:count>=2?2:count];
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
  const kind=missing[row][col];
  if(kind){
    $('state').textContent=names[kind];
    const e=d.replaced.find(v=>v.row===row&&v.col===col);
    if(kind==='replacement'){
      const change=e.old===undefined?'The extraction used zero for unseen weights. ':e.new===0?
        'The teacher weight was '+e.old.toPrecision(5)+'. The extracted program uses zero. ':
        'In teacher units the value changed from '+e.old.toPrecision(5)+' to '+e.new.toPrecision(5)+'. ';
      $('explain').textContent=change+'The audit proved that the replacements in this row together preserve its gated output for every real input.';
    }else if(kind==='dead'){
      $('explain').textContent='The teacher’s gate in this row stays closed for every input. An exact audit verified that the lattice can omit the entire row.';
    }else{
      $('explain').textContent='No selected region opened both gates. This alone leaves the effect of replacing this weight unknown.';
    }
  }
  $('timeline').style.display=kind?'none':'flex';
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
function showBudget(seed){
  const before=prior[seed][0],delta=d.queries-before;
  $('search').textContent='The first two layers revealed '+(d.directions-d.gained)+' output directions during their recovery. The adaptive search used '+num(d.batches)+' batches and '+num(d.paths)+' paths to find '+d.gained+' more.';
  $('bar').replaceChildren();$('budget').replaceChildren();
  for(const [name,count,color] of [
    ['First two layers',d.prefix,'#007468'],['Output directions',d.direction_queries-d.prefix,'#569d8b'],['Weights',d.queries-d.direction_queries,'#d39242']]){
    const part=document.createElement('i'),chip=document.createElement('i'),label=document.createElement('span'),size=document.createElement('strong');
    part.style.width=(100*count/d.queries)+'%';chip.style.background=part.style.background=color;
    label.textContent=name;size.textContent=num(count);
    $('bar').append(part);$('budget').append(chip,label,size);
  }
  $('cost').textContent='The earlier run stopped without a proof after '+num(before)+' queries. This run used '+num(d.queries)+', '+Math.abs(100*delta/before).toFixed(1)+'% '+(delta<0?'fewer.':'more.');
}
function selectRun(){
  const seed=$('seed').value;d=data[seed];
  series=d.patches;$('step').max=series.length;
  for(const name of Object.keys(data)){
    $('run'+name).classList.toggle('active',name===seed);
    $('btn'+name).setAttribute('aria-pressed',String(name===seed));
  }
  $('raw').href=seed+'/scan.json';$('audit').href=seed+'/metrics.json';$('audit').hidden=d.tests==null;
  missing=Array.from({length:n},()=>Array(n).fill(null));
  omissions=[];
  for(let i=0;i<n;i++)for(let j=0;j<n;j++){
    if(series.some(p=>p.m3[i]&&p.m2[j]))continue;
    missing[i][j]=d.dead.includes(i)?'dead':d.replaced.some(e=>e.row===i&&e.col===j)?'replacement':'unresolved';
    omissions.push([i,j]);
  }
  for(const id of Object.keys(colors))$(id).style.display=missing.some(r=>r.includes(id))?'flex':'none';
  $('omitted').hidden=!omissions.length;
  [row,col]=omissions[0]||[0,0];
  const unknown=omissions.length-d.dead.length*n-d.replaced.length;
  const fills=d.replaced.every(e=>e.new===0)?' zero-filled weights':' replacements';
  $('scan').textContent='The final scan left '+omissions.length+' cells unseen. The audit verified '+d.replaced.length+fills+(d.dead.length?' and an inactive row of '+n+' weights':'')+'.'+(unknown?' Another '+unknown+' remain unresolved.':'');
  $('certificate').textContent=d.verified?'An independent audit compared the recovered maps to the teacher up to permutations and positive scales. It proved equality for all real inputs. The exact ring also matched all '+num(d.tests)+' scalar checks.':'No complete proof is available for this run.';
  $('metric').textContent=d.samples?'The oscillator and linear baseline errors are relative Frobenius norms over all outputs on '+num(d.samples)+' fresh vectors.':'Floating-point evaluation is pending.';
  const a=d.ablation;
  $('ablation').textContent='Stopping at region '+a.before.patches+' left '+(d.exposed-a.before.covered)+' recoverable weights at zero. This early program differed from the certified ring on '+a.fresh.differing_vectors+' of '+num(a.fresh.inputs)+' random inputs and '+a.targeted.differing_vectors+' of '+a.targeted.inputs+' selected probes. The probes targeted the missing connections.';
  showBudget(seed);move(series.length);
}
$('omitted').onclick=()=>{
  const idx=omissions.findIndex(([i,j])=>i===row&&j===col);
  [row,col]=omissions[(idx+1)%omissions.length];inspect();
};
$('beforeProbes').onclick=()=>move(d.ablation.before.patches);
$('afterProbes').onclick=()=>move(series.length);
$('seed').onchange=selectRun;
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
    parser.add_argument("--output", type=Path, default=Path("results/relu_19"))
    folder = parser.parse_args().output
    (folder / "index.html").write_text(render(folder), encoding="utf-8")
