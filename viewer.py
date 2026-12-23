"""Offline layer survey. The output contains aggregate metrics only."""
import json
import math
from pathlib import Path


# Restrict the export to public fields. A column list avoids repeating keys in every row.
_FIELDS = (
    "source stream layer rank dim n_sites status spd_excluded input_pr input_rank predictive_rank "
    "val_r2 test_r2 null_energy null_gap val_null test_null eig_spread eig_gap "
    "val_radius test_radius test_now_r2 test_next_r2 test_four_r2"
).split()


def _clean(value):
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_viewer(rows, meta, path):
    """Write an offline report for a sequence of layer score dictionaries."""
    payload = {
        "fields": _FIELDS,
        "rows": [[_clean(row.get(k)) for k in _FIELDS] for row in rows],
        "meta": {k: _clean(meta.get(k)) for k in ("model", "tokens", "generated", "induction_accuracy",
                  "validation_survivors", "n_candidates", "ablation")},
    }
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_PAGE.replace("DATA_HERE", encoded), encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Layer survey · Lattice Brain</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e35;--muted:#526772;--line:#d5e0e0;--faint:#e8eeee;
 --teal:#006d65;--ochre:#994517;--tint:#f5f8f7}
body{margin:0;background:#f1f5f4;color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{width:min(1190px,94%);margin:30px auto 44px}
header,.stats,.controls,.legend,.current,.figures{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:16px}
.kicker,label,.stats small{font-size:11px;letter-spacing:.08em;text-transform:uppercase;font-weight:700;color:var(--muted)}
.kicker{color:var(--teal)}
h1{font:normal clamp(30px,4vw,43px)/1.15 Georgia,serif;letter-spacing:-.03em;margin:4px 0}
h2{font-size:16px;margin:0 0 4px;line-height:1.3}
.stats{gap:25px}.stats small,.stats b{display:block}.stats b{font-weight:550;font-size:19px}
b,.figures,td,output,svg{font-variant-numeric:tabular-nums}
p{margin:0;color:var(--muted);font-size:13px}
section,details{border:1px solid var(--line);border-radius:12px;background:white;overflow:hidden}
.controls{padding:16px 22px;background:var(--tint);border-bottom:1px solid var(--line)}
label{flex:1;min-width:150px}
select{display:block;width:100%;margin-top:5px;font:500 14px system-ui;color:var(--ink);background:white;
 border:1px solid #aebfbf;border-radius:6px;padding:8px;cursor:pointer}
:focus-visible{outline:3px solid #3684bd;outline-offset:3px}
.legend{padding:12px 22px 4px;justify-content:space-between;font-size:13px}
.a{color:var(--teal)}.b{color:var(--ochre)}
.a:before,.b:before{content:"";display:inline-block;width:19px;margin-right:6px;border-top:2px solid;vertical-align:middle}
.b:before{border-top-style:dashed}
.current{padding:9px 22px 12px;border-bottom:1px solid var(--line)}
.current label{min-width:auto;flex:none}
input{accent-color:var(--teal);flex:1;min-width:125px;cursor:pointer}
output{font:bold 14px/1.4 ui-monospace,monospace}
#status{font-size:13px;color:var(--muted)}
article{display:grid;grid-template-columns:230px minmax(0,1fr);align-items:center;gap:18px;padding:10px 22px}
article+article{border-top:1px solid var(--faint)}
.figures{font-size:16px;font-weight:600;gap:14px;margin-top:8px}
.plot{position:relative;cursor:crosshair}
svg{display:block;width:100%;height:144px;touch-action:pan-y}
svg text{font:11px system-ui;fill:var(--muted)}
.notes{border-top:1px solid var(--line);background:var(--tint);padding:13px 22px}
#summary{display:flex;align-items:center;gap:14px;padding:15px 20px;margin:0 0 16px}
#summary b{color:var(--teal);font-size:22px;white-space:nowrap}
#cue{padding:18px 22px;margin-top:16px}
#cue table{margin:12px 0}
#cue th,#cue td{text-align:center}
#cue th:first-child,#cue td:first-child{text-align:left}
#cue td{background:linear-gradient(to right,#cfebe5 var(--rate,0%),transparent var(--rate,0%))}
#cue tr:nth-child(3) td{background:linear-gradient(to right,#f5dbc6 var(--rate,0%),transparent var(--rate,0%))}
details{margin-top:14px}
summary{font-size:14px;font-weight:650;cursor:pointer;padding:14px 22px}
.scroll{overflow:auto;max-height:58vh}
table{border-collapse:separate;border-spacing:0;font:13px/1.45 system-ui;width:100%;white-space:nowrap}
th,td{text-align:right;border-top:1px solid var(--faint);padding:7px 12px}
th{position:sticky;top:0;background:var(--tint);z-index:1}td:nth-child(2),td:nth-child(3){text-align:left}
tbody tr:hover{background:#edf6f5}
[hidden]{display:none}
@media(max-width:750px){
 main{margin:18px auto}.stats{gap:16px}.stats b{font-size:16px}
 .controls,.legend,.current,.notes,summary{padding-left:12px;padding-right:12px}
 .controls{gap:10px}label{min-width:135px}
 article{grid-template-columns:minmax(0,1fr);gap:4px;padding:12px}
 .figures{margin-top:4px}.current{gap:8px}#status{width:100%}
}
</style>
</head>
<body>
<main>
<header>
<div><div class="kicker">Lattice Brain &nbsp; / &nbsp; Experiment 01</div>
<h1>Hidden lattice survey</h1><p id="model"></p></div>
<div class="stats" id="stats"></div>
</header>
<noscript>Enable JavaScript to inspect the embedded measurements.</noscript>
<section id="summary" hidden><b id="passed"></b><p id="interpretation"></p></section>
<p id="empty" hidden>No layer scores were recorded.</p>
<section id="report" hidden aria-label="Layer comparison">
<div class="controls">
<label>Activation<select id="stream"></select></label>
<label>Rank / site width<select id="candidate"></select></label>
<label>Compare with<select id="control"></select></label>
<label>Metrics<select id="view"><option value="screen">Screening</option><option value="horizon">By time horizon</option><option value="sites">Site geometry</option></select></label>
</div>
<div class="legend"><b class="a" id="legendA"></b><b class="b" id="legendB"></b>
<p>Inspect a layer with the slider or point at a chart.</p></div>
<div class="current"><label for="layer">Layer</label><output id="number" for="layer"></output>
<input id="layer" type="range" min="0" step="1" value="0">
<span id="status" role="status"></span></div>
<div id="charts"></div>
<p class="notes">Layers and heads are zero-based. In the individual-head report the activation name encodes the layer and head, with a single chart position. Each chart scales to the visible measurements. Gaps indicate missing values.
A fitted site requires a positive definite combination of the estimated quadratic forms.
A fit alone does not demonstrate a spin lattice. Compare held-out errors with controls.</p>
</section>
<details id="details" hidden><summary>Inspect all values for this comparison</summary>
<div class="scroll" tabindex="0" role="region" aria-label="Layer score table">
<table aria-label="Selected candidate by layer and source"><thead id="head"></thead><tbody id="body"></tbody></table>
</div></details>
<section id="cue" hidden>
<h2>Which heads help copy a sequence?</h2>
<p>Correct next tokens by repeated cue length. Each column uses the same held-out pairs. The four selected heads paid the most attention to the earlier successor on six-token training cues. We zeroed their final-position outputs.</p>
<div class="scroll"><table><thead id="cueHeader"></thead><tbody id="cueBody"></tbody></table></div>
<p>Comparison heads come from the same layers and have near-median attention to the earlier successor. This follow-up tests the effect of those heads on copying. It leaves oscillator structure an open question.</p>
</section>
</main>
<script type="application/json" id="data">DATA_HERE</script>
<script>
'use strict';
const byId=id=>document.getElementById(id);
const {fields,rows,meta}=JSON.parse(byId('data').textContent);
const scores=rows.map(row=>Object.fromEntries(fields.map((f,i)=>[f,row[i]])));
const element=(tag,parent,text,cls)=>{
  const e=document.createElement(tag);
  if(text!=null)e.textContent=text;
  if(cls)e.className=cls;
  parent.append(e);
  return e;
};
const finite=Number.isFinite;
const fmt=x=>!finite(x)?'—':Math.abs(x)>=1000||(x!==0&&Math.abs(x)<0.001)?x.toExponential(2):String(+x.toPrecision(4));
const names={residual:'Pre-RMSNorm',norm:'Post-RMSNorm',head:'Attention outputs',mlp:'MLP',key:'Key',value:'Value',
 qwen:'Qwen',random_init:'Random weights',gaussian:'Gaussian',shuffle:'Time shuffle',phase_random:'Phase randomized'};
const labels={ok:'Fit available',no_spd:'No positive definite form found',rank_deficient:'Rank deficient',
 under_sampled:'Insufficient samples',degenerate:'Degenerate fit',no_candidate:'No candidate'};
const label=s=>names[s]||s;
const metrics={
  screen:[
    ['test_r2','Readout R²','A mix of same-token and future hidden-state projections. See By time horizon for the split.'],
    ['test_null','Constraint residual','Held-out mean squared residual. Independent standard Gaussian reference ≈ 1. Lower is better.'],
    ['null_gap','Quadratic gap','Singular-value ratio across the proposed nullspace boundary. Larger is better.']
  ],
  horizon:[
    ['test_now_r2','Current position','R² for 16 projections of the final normalized hidden state at the same token.'],
    ['test_next_r2','One token ahead','R² for 8 final-state projections one position later.'],
    ['test_four_r2','Four tokens ahead','R² for 8 final-state projections four positions later.']
  ],
  sites:[
    ['test_radius','Radius error','Held-out RMS deviation from training radius before normalization. Lower is better.'],
    ['eig_spread','Within-group spread','Width of eigenvalue groups relative to the spectral range. Lower is better.'],
    ['eig_gap','Between-group gap','Separation of adjacent groups relative to the spectral range. Larger is better.']
  ]
};
byId('model').textContent=(meta.model||'Qwen3-0.6B')+'  ·  Exploratory measurements';
if(finite(meta.n_candidates)){
  byId('summary').hidden=false;
  byId('passed').textContent=meta.validation_survivors+' / '+meta.n_candidates.toLocaleString('en-US');
  byId('interpretation').textContent=meta.validation_survivors
    ? 'Candidates passed the validation screen. Check held-out site errors and controls before interpreting the dynamics.'
    : 'No candidate passed the validation screen for an affine mixture of spheres. The geometry did not support fitting spin dynamics at the tested ranks.';
}
if(meta.ablation){
  byId('cue').hidden=false;
  const header=element('tr',byId('cueHeader'));
  element('th',header,'Condition');
  for(const s of meta.ablation.intact)element('th',header,s.width+(s.width===1?' token':' tokens'));
  for(const [key,name] of [['intact','Intact'],['top_one','Top head removed'],['top_four','Selected four removed'],['control_four','Comparison four removed']]){
    const r=element('tr',byId('cueBody'));
    element('td',r,name);
    for(const s of meta.ablation[key]){
      const e=element('td',r,s.hits+' / '+s.n);
      e.style.setProperty('--rate',100*s.hits/s.n+'%');
      e.title='Mean target log probability '+fmt(s.mean_logp);
    }
  }
}
for(const [name,value] of [['Token steps',meta.tokens],['Generated',meta.generated],['Induction accuracy',meta.induction_accuracy]]){
  if(!finite(value))continue;
  const item=element('div',byId('stats'));
  element('small',item,name);
  element('b',item,name==='Induction accuracy'?(value*100).toFixed(1)+'%':value.toLocaleString('en-US'));
}
const stream=byId('stream'),candidate=byId('candidate'),control=byId('control'),view=byId('view'),slider=byId('layer');
const unique=xs=>Array.from(new Set(xs));
const key=r=>r.rank+'/'+r.dim;
const base=scores.some(r=>r.source==='qwen')?'qwen':scores[0]?.source;
function options(select,values,display,preferred){
  const next=values.includes(select.value)?select.value:values.includes(preferred)?preferred:values[0];
  select.replaceChildren(...values.map(v=>new Option(display(v),v)));
  select.value=next||'';
  select.disabled=!values.length;
}
function chooseActivation(){
  const subset=scores.filter(r=>r.source===base&&r.stream===stream.value);
  const keys=unique(subset.sort((a,b)=>a.rank-b.rank||a.dim-b.dim).map(key));
  options(candidate,keys,v=>v.replace('/','  /  '),'9/3');
  chooseCandidate();
}
function chooseCandidate(){
  const sources=unique(scores.filter(r=>r.stream===stream.value&&key(r)===candidate.value&&r.source!==base).map(r=>r.source));
  options(control,sources,label,'random_init');
  render();
}
let selected=[], first=0, last=0, markers=[];
function makeChart([field,title,description]){
  const panel=element('article',byId('charts'));
  const info=element('div',panel);
  element('h2',info,title);
  element('p',info,description);
  const figures=element('div',info,null,'figures');
  const box=element('div',panel,null,'plot');
  const W=Math.max(210,box.clientWidth),X=57, end=W-16, top=13, bottom=117;
  const x=i=>X+(end-X)*(last===first?0.5:(i-first)/(last-first));
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('role','img');
  svg.setAttribute('aria-label',title+' by layer. Exact values are in the table below.');
  svg.setAttribute('viewBox','0 0 '+W+' 144');
  box.append(svg);
  function shape(tag,attrs,content){
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
    if(content!=null)node.textContent=content;
    svg.append(node);
    return node;
  }
  const colors=['var(--teal)','var(--ochre)'];
  const values=selected.flatMap(s=>Array.from(s.values(),r=>r[field])).filter(finite);
  const count=Math.max(1,Math.floor((end-X)/46));
  const step=Math.ceil((last-first)/count)||1;
  for(let i=first;i<=last;i+=step){
    if(i===first||x(last)-x(i)>26)shape('text',{x:x(i),y:137,'text-anchor':'middle'},i);
  }
  if(last!==first)shape('text',{x:x(last),y:137,'text-anchor':'middle'},last);
  if(!values.length){
    shape('text',{x:W/2,y:69,'text-anchor':'middle'},'No measurements for this metric');
    return;
  }
  let lo=Math.min(...values),hi=Math.max(...values);
  const pad=lo===hi?Math.max(.02,Math.abs(lo)*.05):(hi-lo)*.08;
  lo-=pad;hi+=pad;
  if(field!=='test_r2'&&Math.min(...values)>=0)lo=Math.max(0,lo);
  const y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
  for(const v of [lo,(hi+lo)/2,hi]){
    shape('line',{x1:X,x2:end,y1:y(v),y2:y(v),stroke:'#dfe8e8'});
    shape('text',{x:X-8,y:y(v)+4,'text-anchor':'end'},fmt(v));
  }
  const cursor=shape('line',{y1:top,y2:bottom,stroke:'#819896','stroke-dasharray':'3 3'});
  const indicators=selected.map((series,index)=>{
    const color=colors[index];
    let path='',prior=false;
    for(let i=first;i<=last;i++){
      const v=series.get(i)?.[field];
      if(finite(v)){
        path+=(prior?'L':'M')+x(i)+' '+y(v);
        shape('circle',{cx:x(i),cy:y(v),r:2.1,fill:color});
      }
      prior=finite(v);
    }
    if(path)shape('path',{d:path,stroke:color,'stroke-width':1.9,'stroke-dasharray':index?'6 4':'none',fill:'none'});
    const dot=shape('circle',{r:4.7,fill:color,stroke:'white','stroke-width':1.5});
    const text=element('span',figures,'—',index?'b':'a');
    return i=>{
      const v=series.get(i)?.[field];
      dot.setAttribute('visibility',finite(v)?'visible':'hidden');
      if(finite(v)){dot.setAttribute('cx',x(i));dot.setAttribute('cy',y(v));}
      text.textContent=fmt(v);
      text.title=label(index?control.value:base)+' · '+fmt(v);
    };
  });
  markers.push(i=>{
    cursor.setAttribute('x1',x(i));cursor.setAttribute('x2',x(i));
    for(const mark of indicators)mark(i);
  });
  function inspect(e){
    const bounds=svg.getBoundingClientRect();
    const frac=((e.clientX-bounds.left)*W/bounds.width-X)/(end-X);
    slider.value=Math.round(first+Math.max(0,Math.min(1,frac))*(last-first));
    move();
  }
  svg.addEventListener('pointermove',inspect);
  svg.addEventListener('pointerdown',inspect);
}
function status(row){
  if(!row)return 'Missing';
  if(row.spd_excluded&&row.status==='no_spd')return 'Positive definite form excluded';
  return labels[row.status]||row.status||'Unknown';
}
function move(){
  const i=+slider.value;
  byId('number').textContent=String(i).padStart(2,'0');
  byId('status').textContent=selected.map((map,k)=>label(k?control.value:base)+' · '+status(map.get(i))).join('   /   ');
  for(const mark of markers)mark(i);
}
function charts(){
  markers=[];
  byId('charts').replaceChildren();
  for(const metric of metrics[view.value])makeChart(metric);
  move();
}
function render(){
  const data=scores.filter(r=>r.stream===stream.value&&key(r)===candidate.value);
  const sources=[base,control.value].filter(Boolean);
  selected=sources.map(s=>new Map(data.filter(r=>r.source===s).map(r=>[r.layer,r])));
  const layers=unique(selected.flatMap(s=>Array.from(s.keys()))).sort((a,b)=>a-b);
  first=layers[0];last=layers[layers.length-1];
  slider.min=first;slider.max=last;
  slider.disabled=first===last;
  byId('legendB').hidden=sources.length===1;
  sources.forEach((s,i)=>{
    const n=Array.from(selected[i].values()).filter(r=>r.status==='ok').length;
    byId(i?'legendB':'legendA').textContent=label(s)+' · '+n+'/'+selected[i].size+' layers fitted';
  });
  const cols=['layer','source','status','test_r2','test_now_r2','test_next_r2','test_four_r2','test_null','null_gap','test_radius','eig_spread','eig_gap',
              'val_r2','val_null','val_radius','null_energy','input_pr','input_rank','predictive_rank','n_sites'];
  byId('head').replaceChildren();
  const header=element('tr',byId('head'));
  cols.forEach(k=>element('th',header,k.replaceAll('_',' ')).scope='col');
  byId('body').replaceChildren();
  for(const layer of layers)for(const map of selected){
    const r=map.get(layer);
    if(!r)continue;
    const tr=element('tr',byId('body'));
    for(const k of cols)element('td',tr,k==='source'?label(r.source):k==='status'?status(r):fmt(r[k]));
  }
  charts();
}
if(scores.length){
  byId('report').hidden=byId('details').hidden=false;
  options(stream,unique(scores.filter(r=>r.source===base).map(r=>r.stream)),label,'residual');
  stream.onchange=chooseActivation;candidate.onchange=chooseCandidate;control.onchange=render;
  slider.oninput=move;view.onchange=charts;
  chooseActivation();
  window.addEventListener('resize',charts);
}else byId('empty').hidden=false;
</script>
</body>
</html>
"""
