"""Build the offline four-layer discovery and audit viewer from exported results."""
import argparse
import json
from pathlib import Path


def summarize(metrics, n):
    """Report a global result only when the independent factor audit is complete."""
    cert = metrics.get("certificate") or {}
    changed = cert.get("invisible", [])
    dead = cert.get("dead", [])
    proof = all(item.get("proof", {}).get("verified") for item in changed + dead)
    for label, layer in (("third", 3), ("fourth", 4)):
        changes = sum(len(r["teacher_columns"]) for r in changed if r["layer"] == layer)
        expected = n * (n - (len(dead) if layer == 4 else 0))
        proof &= cert.get(label + "_coefficients") == expected - changes
    proof &= all(cert.get(k + "_matched") == n for k in ("first", "second", "third"))
    proof &= cert.get("fourth_matched") == n - len(dead)
    proof &= cert.get("mismatches") == 0 and cert.get("tests", 0) > 0
    proof &= all(obj.get(k, True) is not False for obj in (cert, metrics)
                 for k in ("verified", "certified"))
    # Changed columns are expressed in teacher coordinates. Convert back for the map.
    edits = []
    order = cert.get("third_order", [])
    if proof:
        for record in changed:
            if record["layer"] == 4:
                for j, k in enumerate(record["teacher_columns"]):
                    edits.append(dict(row=record["recovered_row"], col=order.index(k),
                                      old=record["teacher_values"][j], new=record["replacements"][j]))
    return dict(verified=proof, edits=edits, dead=[r["recovered_row"] for r in dead] if proof else [],
                tests=cert.get("tests"), errors=cert.get("mismatches"),
                boundaries=cert.get("boundary_cases"), changed=cert.get("replaced_coefficients"),
                fp64=metrics.get("relative_fp64"), fp32=metrics.get("relative_fp32"),
                linear=metrics.get("linear_error"), samples=metrics.get("samples"),
                ticks=cert.get("ring_ticks"), period=metrics.get("period"))


def render(directory):
    scan = json.loads((directory / "scan.json").read_text(encoding="utf-8"))
    report = directory / "metrics.json"
    metrics = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
    n = 32
    if metrics.get("queries", scan["queries"]) != scan["queries"]:
        raise ValueError("Audit and scan have different query totals")
    keys = ("queries", "prefix_queries", "full_queries", "third_initial", "third_refined",
            "third_final", "initial_rays", "output_directions", "unseen", "history")
    data = {k: scan[k] for k in keys}
    if not data["history"]:
        raise ValueError("Missing discovery history")
    for record in data["history"]:
        grid = record["counts"]
        if len(grid) != n or any(len(row) != n for row in grid):
            raise ValueError("Expected a 32 by 32 exposure matrix")
        if any(not isinstance(value, int) or value < 0 for row in grid for value in row):
            raise ValueError("Exposure counts must be nonnegative integers")
    data.update(n=n, audit=summarize(metrics, n), measured=report.exists())
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reconstructing a fourth layer · Initial Conditions 20</title>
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
#timeline{display:flex;align-items:end;gap:3px;height:40px;margin:12px 0 0;border-bottom:1px solid #bdccc8}
#timeline button{flex:1;min-width:0;background:#479b8d;border:0;border-radius:3px 3px 0 0;padding:0}
#timeline button[aria-pressed=true]{background:var(--rust)}
#timeline button:hover{background:#173f3c}
#where{font-size:14px;color:var(--rust);font-weight:600}
#stages{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:18px}
#stages article{border:1px solid var(--line);border-radius:14px;background:var(--card);padding:15px 19px}
#stages h3{margin-top:5px;font-size:clamp(23px,2.1vw,30px)}
#stages p{margin-bottom:0}
#proof{border-radius:9px;padding:8px 11px;background:var(--mint);color:var(--teal);font-weight:650;font-size:14px}
#proof.pending{background:#fae5d6;color:#894326}
#metrics{display:grid;grid-template-columns:1fr auto;gap:3px 10px;font-size:14px;margin:12px 0}
#metrics dd{font-weight:600;margin:0;text-align:right}
#metrics dt{color:var(--muted)}
hr{border:0;border-top:1px solid #cbd9ce;margin:18px 0}
.note{padding-left:12px;border-left:3px solid var(--teal);margin-top:14px}
.compare{grid-template-columns:minmax(0,1.28fr) minmax(0,1fr)}
#results{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:12px 0}
#results span{display:block;font-size:13px;color:var(--muted)}
#results strong{color:var(--teal);font-size:clamp(14px,1.5vw,19px)}
@media(max-width:890px){
.grid{grid-template-columns:minmax(0,1fr)}
aside{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
aside hr{display:none}
}
@media(max-width:630px){
#stages{grid-template-columns:1fr;gap:6px}
#stages article{padding:10px 13px}
#stages h3{display:inline;font-size:19px;margin-left:10px}
#stages p{margin-top:4px}
#results{grid-template-columns:1fr}
#results article{display:flex;align-items:center;justify-content:space-between}
aside{padding:15px;display:block}
aside hr{display:block}
#intro{font-size:15px}
main{margin-top:15px}
.eyebrow{font-size:11px}
.legend{gap:5px 10px;font-size:12px}
#state{min-height:0}
}
</style>
</head>
<body>
<main>
<header><span class="eyebrow">Initial Conditions · 20</span><a href="../../reports/EXPERIMENT_20.md">Experiment notes ↗</a></header>
<h1>Reconstructing a fourth layer</h1>
<p id="intro">Can external responses identify a network with four layers of 32 ReLU units? Each new probe uses the structure inferred from earlier inputs. An independent audit checks the result against the teacher.</p>
<div id="stages">
<article><span class="eyebrow">External queries</span><h3 id="queries"></h3><p id="prefix"></p></article>
<article><span class="eyebrow">Third map · C</span><h3 id="third"></h3><p>Coefficients exposed as the search refined the switching surfaces.</p></article>
<article><span class="eyebrow">Output directions</span><h3 id="directions"></h3><p>Initial and final counts across the fourth layer.</p></article>
</div>
<section class="card" aria-labelledby="heading">
<div class="row"><h2 id="heading">Inside the fourth map</h2><span id="proof"></span></div>
<p class="small">Each cell in D connects a third-layer unit to a fourth-layer unit. Color counts samples where the current reconstruction inferred both gates were open. Numerical rank estimates how many independent equations those observations supplied.</p>
<div class="grid">
<div>
<canvas id="matrix" tabindex="0" role="group" aria-describedby="hint" aria-label="Joint activation counts by fourth-layer row and third-layer column"></canvas>
<div class="legend" id="legend"></div>
<p id="hint" class="small">Select a cell or use the arrow keys to inspect a weight. The axes follow the recovered unit order. Each step uses all samples collected so far. The equation solver uses a relative cutoff, so its coverage can differ from the counts shown here.</p>
<article id="repair" hidden>
<hr>
<h3>Revisiting the third layer</h3>
<p id="trace"></p>
<div class="controls"><button id="before">Before repair</button><button id="after">After repair</button></div>
</article>
</div>
<aside>
<div>
<div class="row"><label for="step" class="eyebrow">Discovery stage</label><strong id="stepLabel"></strong></div>
<input type="range" id="step" min="1" step="1">
<div class="row"><button id="prev">← Previous</button><button id="next">Next →</button></div>
<p id="where"></p>
<p><strong id="count"></strong><br>weights exposed so far</p>
<div id="progress"><i id="fill"></i></div>
<p id="gain"></p>
<dl id="metrics">
<dt>Independent equations</dt><dd id="rank"></dd>
<dt>Samples for D</dt><dd id="samples"></dd>
<dt>All queries to date</dt><dd id="total"></dd>
<dt>Largest fit residual</dt><dd id="residual"></dd>
</dl>
</div>
<hr>
<div>
<span class="eyebrow">Inspect one weight</span>
<div class="controls">
<label>Row<select id="row"></select></label>
<label>Column<select id="col"></select></label>
</div>
<h3 id="state" aria-live="polite"></h3>
<div id="timeline" aria-label="Joint activation counts by stage"></div>
<p id="explain"></p>
<div class="controls"><button id="first">First exposure</button><button id="omitted">Next omission →</button></div>
</div>
</aside>
</div>
</section>
<section class="card grid compare">
<article>
<h2>What did the audit prove?</h2>
<p id="certificate"></p>
<p class="note" id="tested"></p>
</article>
<article>
<h2>Floating-point execution</h2>
<div id="results"></div>
<p id="metric"></p>
</article>
</section>
<footer><span>Four nonlinear layers · Experiment 20</span><a href="scan.json">Discovery history ↗</a><a href="metrics.json" id="audit">Measured values ↗</a></footer>
</main>
<script>
'use strict';
const data=__DATA__, $=id=>document.getElementById(id);
const {n,history:series,audit}=data,num=x=>x.toLocaleString('en-US');
const sci=x=>x==null?'—':x===0?'0':x.toExponential(3).replace('e-','e−');
const palette=['#dfe7df','#abdac3','#64b7a4','#238173','#075951','#efab51','#ac381a'];
const labels=['Unseen','1–9','10–99','100–999','1,000+','New this stage','Omitted from solve'];
for(const [i,text] of labels.entries()){
  const item=document.createElement('span'),chip=document.createElement('i');
  chip.style.background=palette[i];item.append(chip,text);$('legend').append(item);
}
$('queries').textContent=num(data.queries);
$('prefix').textContent=num(data.prefix_queries)+' through layer two and '+num(data.full_queries)+' through the scan with both first layers active.';
$('third').textContent=[data.third_initial,data.third_refined,data.third_final].map(num).join(' → ');
$('directions').textContent=data.initial_rays+' → '+data.output_directions+' of '+n;
$('proof').textContent=audit.verified?'All-input proof verified':data.measured?'Proof incomplete':'Audit pending';
$('proof').classList.toggle('pending',!audit.verified);
$('audit').hidden=!data.measured;
$('certificate').textContent=audit.verified?
  'After accounting for permutations and positive scales, the rational audit proved that the lattice and the teacher agree for every real input.'+
  (audit.changed?' It verified simultaneous changes to '+num(audit.changed)+' weights across the affected rows.':'')+
  (audit.dead.length?' It also verified '+audit.dead.length+' permanently inactive units.':''):
  'There is no complete all-input certificate in the available measurements. Coverage, numerical rank and sample tests alone cannot establish global equality.';
$('tested').textContent=audit.tests!=null?'In a separate test, the exact ring produced '+num(audit.errors)+' mismatches across '+num(audit.tests)+' scalar checks'+(audit.boundaries?' including '+num(audit.boundaries)+' inputs on switching boundaries':'')+'.':'The exact ring has no recorded sample test yet.';
for(const [name,value] of [['FP64 run',audit.fp64],['FP32 run',audit.fp32],['Linear fit',audit.linear]]){
  const block=document.createElement('article'),title=document.createElement('span'),score=document.createElement('strong');
  title.textContent=name;score.textContent=sci(value);block.append(title,score);$('results').append(block);
}
$('metric').textContent=audit.samples?'Relative Frobenius errors against the teacher on '+num(audit.samples)+' fresh vectors. The oscillator uses '+audit.period+' ticks per input. The linear fit gives a baseline.':'No floating-point evaluation has been recorded yet.';
for(const id of ['row','col'])for(let i=1;i<=n;i++)$(id).add(new Option(String(i),String(i)));
let step,row,col,geom,counts,prior;
const missing=new Set(data.unseen.map(([i,j])=>i*n+j));
const omitted=data.unseen;
const repair=series.findIndex(p=>p.stage==='prefix-repair');
if(repair>0){
  $('repair').hidden=false;
  $('trace').textContent='The fourth-layer equations tested the earlier reconstruction. Revisiting the third map changed its observed coefficient count from '+num(data.third_refined)+' to '+num(data.third_final)+'. The largest fourth-layer residual went from '+sci(series[repair-1].residual)+' to '+sci(series[repair].residual)+'.';
  $('before').onclick=()=>move(repair);$('after').onclick=()=>move(repair+1);
}
$('omitted').hidden=!omitted.length;
$('step').max=series.length;
function draw(){
  const el=$('matrix'),w=el.clientWidth,left=42,top=39,dx=(w-left-6)/n,h=Math.ceil(top+n*dx+5);
  const dpr=window.devicePixelRatio||1;
  el.style.height=h+'px';el.width=Math.round(w*dpr);el.height=Math.round(h*dpr);
  const g=el.getContext('2d');g.scale(dpr,dpr);
  geom={left,top,dx};
  g.font='12px system-ui, sans-serif';g.textAlign='center';g.textBaseline='middle';
  g.fillStyle='#526965';g.fillText('Third-layer unit',left+dx*n/2,8);
  g.save();g.translate(8,top+dx*n/2);g.rotate(-Math.PI/2);g.fillText('Fourth-layer unit',0,0);g.restore();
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
      const fresh=prior&&count>0&&!prior[i][j];
      const bin=count>=1000?4:count>=100?3:count>=10?2:count>0?1:0;
      g.fillStyle=palette[missing.has(i*n+j)?6:fresh?5:bin];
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
  const hits=series.map(p=>p.counts[row][col]),first=1+hits.findIndex(v=>v>0);
  const count=counts[row][col],max=Math.max(1,...hits);
  $('state').textContent=num(count)+(count===1?' joint activation':' joint activations');
  $('timeline').replaceChildren(...hits.map((v,i)=>{
    const bit=document.createElement('button');
    bit.title='Stage '+(i+1)+' · '+num(v);bit.setAttribute('aria-label',bit.title);
    bit.setAttribute('aria-pressed',String(i===step-1));
    bit.style.height=(3+37*v/max)+'px';bit.onclick=()=>move(i+1);return bit;
  }));
  const change=audit.edits.find(e=>e.row===row&&e.col===col);
  let caption=first?'First observed at stage '+first+'. Each bar shows this pair’s count at one stage.':'No sample cleared both activation thresholds.';
  if(change){
    caption='The teacher used '+change.old.toPrecision(5)+'. In the same units the lattice uses '+(change.new===0?'zero':change.new.toPrecision(5))+'. The audit verified this change together with the others in the row.';
  }else if(audit.dead.includes(row)){
    caption='The audit proved that this receiving unit stays closed on every input.';
  }else if(missing.has(row*n+col)){
    caption='This weight was omitted from the final solve. Joint activation counts alone cannot show whether it affects the output.';
  }
  $('explain').textContent=caption;
  $('first').hidden=!first;$('first').disabled=first===step;$('first').onclick=()=>move(first);
  draw();
}
function stageName(label){
  if(label==='prefix-repair')return 'Third-layer repair';
  if(label==='challenge')return 'Check for missed regions';
  if(label==='local')return 'Local perturbations';
  if(label.startsWith('target-'))return 'Targeted probes · round '+label.slice(7);
  if(label.startsWith('slice-'))return 'Constrained search · margin '+label.slice(6);
  return label.charAt(0).toUpperCase()+label.slice(1).replaceAll('-',' ');
}
function move(value){
  step=Math.min(series.length,Math.max(1,value));
  const d=series[step-1],prev=series[step-2];
  counts=d.counts;prior=prev?.counts;
  $('before').disabled=step===repair;$('after').disabled=step===repair+1;
  $('step').value=step;$('stepLabel').textContent=step+' / '+series.length;
  $('prev').disabled=step===1;$('next').disabled=step===series.length;
  $('where').textContent=stageName(String(d.stage));
  $('count').textContent=num(d.coverage)+' / '+num(n*n);
  $('fill').style.width=(100*d.coverage/(n*n))+'%';
  $('rank').textContent=num(d.rank);$('samples').textContent=num(d.samples);
  $('total').textContent=num(d.queries);$('residual').textContent=sci(d.residual);
  const delta=d.coverage-(prev?.coverage||0),deficit=d.coverage-d.rank;
  const gain=delta<0?num(-delta)+' fewer weights. ':num(delta)+' new weights. ';
  $('gain').textContent=(prev?gain:'Initial coverage. ')+
    (deficit>0?'The rank falls short by '+num(deficit)+'.':'The rank matches the exposed weight count.');
  inspect();
}
$('omitted').onclick=()=>{
  const idx=omitted.findIndex(([i,j])=>i===row&&j===col);
  [row,col]=omitted[(idx+1)%omitted.length];inspect();
};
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
[row,col]=omitted[0]||[0,0];
move(series.length);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/relu_20"))
    folder = parser.parse_args().output
    (folder / "index.html").write_text(render(folder), encoding="utf-8")
