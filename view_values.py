"""Build the offline Experiment 05 report from measured results."""

import argparse
import json
from pathlib import Path


def load(directory):
    data = {}
    for key in ("plan", "energy", "symbol_holdout", "new", "previous", "test", "validation", "fresh", "exact_fourier"):
        path = directory / (key + ".json")
        if path.is_file():
            data[key] = json.loads(path.read_text(encoding="utf-8"))
    data["files"] = [p.stem for p in directory.glob("*.npz")]
    return data


def render(directory):
    data = load(directory)
    data["calibration"] = load(directory / "calibration")
    data["task"] = load(directory / "task")
    data["controls"] = load(directory / "controls")
    data["stored_file"] = (directory.parent / "qwen3_04/poly31.npz").is_file()
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return HTML.replace("__DATA__", encoded)


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Generating token values · Lattice Brain 05</title>
<style>
:root{--ink:#112f40;--muted:#486173;--teal:#00776f;--orange:#ac4819;--line:#d5e0df;--ice:#e8f4f1}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f1f5f3;font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1080px,93%);margin:38px auto 64px}
h1,h2,p{margin:0}
h1{font:normal clamp(38px,5vw,60px)/1.07 Georgia,serif;letter-spacing:-.04em;margin:12px 0}
h2{font-size:19px;letter-spacing:-.02em}
p{color:var(--muted);max-width:90ch}
small,.eyebrow{font:600 12px/1.5 ui-monospace,Consolas,monospace;text-transform:uppercase;letter-spacing:.06em;color:var(--teal)}
.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
section,.stats{padding:21px;border:1px solid var(--line);border-radius:15px;background:white;margin-top:16px}
.stats{background:var(--ink);color:#fff;display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
.stats small{color:#92e0d1}
.stats p{color:#d5e3eb;font-size:13px;margin-top:4px}
.stats strong{display:block;font:normal 35px/1.2 Georgia,serif;margin:5px 0}
select{font:inherit;font-weight:600;background:white;color:var(--ink);border:1px solid #8da7a9;padding:7px 10px;border-radius:7px}
label,.hint,.note,footer{font-size:13px;color:var(--muted)}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:14px;margin:14px 0;white-space:nowrap}
td,th{padding:9px 8px;text-align:right;border-bottom:1px solid var(--line)}
th{font-size:12px;color:var(--muted);font-weight:600}
td:first-child,th:first-child{text-align:left}
tbody tr:last-child td{border-bottom:0}
tr.focus{background:var(--ice);color:#005d58;font-weight:650}
.hint{margin-top:7px}
.note{padding:12px 15px;border-left:3px solid var(--teal);background:#f1f8f6;margin-top:12px;max-width:none}
.plot{display:grid;grid-template-columns:minmax(0,1fr) 250px;align-items:center;gap:20px;margin-top:12px}
#curve{display:block;width:100%;height:auto}
.inspect{background:#f1f5f3;border-radius:10px;padding:15px;font-size:13px}
.inspect p{display:flex;justify-content:space-between;border-top:1px solid var(--line);padding-top:6px;margin-top:6px}
.inspect b{color:var(--ink)}
a{color:var(--teal)}
footer{padding:20px 4px;line-height:1.75}
@media(max-width:740px){
  main{margin-top:18px}
  .stats,.plot{grid-template-columns:1fr}
  .stats>div{display:grid;grid-template-columns:1fr auto;align-items:center;gap:0 10px}
  .stats strong{font-size:25px;grid-area:1/2/3/3}
  .stats p{margin-top:1px}
  section,.stats{padding:14px}
  td,th{padding:7px 6px;font-size:12px}
  .eyebrow{font-size:11px;gap:4px}
}

select{max-width:100%}
[hidden]{display:none}
#curve{min-width:470px}
#curve circle{cursor:pointer;stroke:white;stroke-width:1.6}
#curve circle:focus,#curve circle:hover{stroke:var(--ink);outline:none}
.inspect select{width:100%;margin-bottom:5px}
</style>
<main>
<header>
  <div class="row eyebrow"><span>Lattice Brain / Experiment 05</span><span>Qwen3-0.6B · Four heads</span></div>
  <h1>Can a formula replace token values?</h1>
  <p>The lattice retrieves a symbol. A shared function then generates the vectors that four attention heads write into Qwen. We tested two objectives. How closely can a formula reproduce the stored values? How small can it be if we optimize only for copying?</p>
</header>
<section id="task" hidden>
  <div class="row">
    <h2>Optimizing for correct answers</h2>
    <label>Copy task <select id="taskSplit"></select></label>
  </div>
  <p class="hint">Here we use training gradients to raise the retrieved word’s log odds. The fresh test uses separate addresses from all the probes below. A gain in correct answers can come with large changes to the head vectors.</p>
  <div id="taskScores"></div>
  <p class="note" id="taskNote"></p>
  <div id="controls" hidden>
    <h2 style="margin-top:16px">What do the gradients contribute?</h2>
    <p class="hint">Each generator uses 48 frequency pairs and two bits per coefficient. Compare the projected table alone, the blend and the gradient direction alone. All three use the same head norms before quantization.</p>
    <div id="matched"></div>
  </div>
  <p class="hint"><a href="task/plan.json">Selection plan</a> · <a href="task/fresh.json">Independent test</a> · <a href="../../EXPERIMENT_05.md">Methods and findings</a></p>
</section>
<section>
  <div class="row">
    <h2>Reconstructing the stored values</h2>
    <label>Probe set <select id="split"></select></label>
  </div>
  <div id="stats" class="stats" aria-live="polite"></div>
  <p class="hint">All models share the same retrieval dynamics. Each probe tests Qwen’s top prediction over its full vocabulary after replacing the four heads’ outputs.</p>
  <div id="scores"></div>
  <div id="calibrated" hidden>
    <h2>Gradient-calibrated Fourier laws</h2>
    <p class="hint" id="selected"></p>
    <div id="calScores"></div>
  </div>
  <p class="note">Δ and its paired 95% bootstrap interval measure the accuracy difference in percentage points against stored values. We resample groups of four probes. Changed counts all top predictions that differ, including switches between wrong answers. Gains and losses count switches in correctness.</p>
  <p class="hint">Model bytes include the complete lattice file. Value bytes count the table or the parameters that generate it. Linked names open the corresponding model files when served with the results directory.</p>
  <p id="exact" class="note" hidden></p>
</section>
<section>
  <div class="row">
    <h2>Frequency count and accuracy</h2>
    <label>Validation sweep <select id="family"></select></label>
  </div>
  <p class="hint">Each frequency contributes a sine and a cosine. The dashed line marks Qwen’s accuracy with stored values. R² measures the fit to those vectors, averaged across heads.</p>
  <div class="plot">
    <div class="scroll"><svg id="curve" role="group" aria-label="Validation accuracy and mean R squared by number of frequency pairs" viewBox="0 0 640 365"></svg></div>
    <div class="inspect">
      <label for="point">Inspect a validation model</label>
      <select id="point"></select>
      <div id="details" aria-live="polite"></div>
    </div>
  </div>
  <p class="note" id="power"></p>
</section>
<section>
  <h2>Can the law predict unseen symbols?</h2>
  <p class="hint" id="folds"></p>
  <div class="scroll"><table id="holdout"></table></div>
  <p class="hint">Each column scores a head’s vectors. R² of zero matches the training mean. A negative score means larger squared errors. The Qwen probes above hold out addresses while reusing the symbol alphabet.</p>
</section>
<footer>Source data · <a href="plan.json">Selection plan</a> · <a href="validation.json">Validation</a> · <a href="energy.json">Spectral energy</a> · <a href="symbol_holdout.json">Held-out symbols</a> <span id="extra"></span></footer>
</main>
<script>
const data=__DATA__, cal=data.calibration, task=data.task;
const el=id=>document.getElementById(id);
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const pct=x=>(100*x).toFixed(2)+'%';
const signed=x=>(x>0?'+':'')+(100*x).toFixed(2);
const count=x=>x.toLocaleString('en-US');
const text=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const labels={new:'Fresh addresses',previous:'Previous probes',test:'Original test',validation:'Validation'};
const selected=cal.plan?.selected || [];
const choices=Object.entries(data.plan.choices);
const modelNames={stored:'Stored Q5',lift2_32:'32 pairs · 2 bits',lift_80:'80 pairs · 3 bits',lift2_48:'48 pairs',norm2_48:'Projection only',grad2_48:'Gradient only',analytic:'Polynomial cosine',poly31:'Phase features',full_q4:'Full Fourier · 4 bits'};
const titleRow=cols=>'<thead><tr>'+cols.map(c=>'<th scope="col">'+text(c)+'</th>').join('')+'</tr></thead>';
function file(name,group){
  const href=name==='stored' ? data.stored_file && '../qwen3_04/poly31.npz' :
    (group?data[group]:data).files.includes(name) && (group?group+'/':'')+encodeURIComponent(name)+'.npz';
  const label=text(modelNames[name]||name);
  return href?'<a href="'+href+'" title="'+text(name)+'">'+label+'</a>':label;
}
function scores(rows,group){
  let html='<div class="scroll"><table>'+titleRow(['Model','Value B','Model B','Hits','Accuracy','Δ (pp)','95% interval','Changed','Gains','Losses'])+'<tbody>';
  for (const [name,r] of Object.entries(rows)){
    const role=group==='controls' ? name==='lift2_48' && 'blend' :
       group==='task' ? Object.entries(task.plan.choices).find(([,v])=>v===name)?.[0] :
       group==='calibration' ? selected.includes(name) && 'selected' : choices.find(([,value])=>value===name)?.[0];
    html+='<tr'+(role?' class="focus"':'')+'><td>'+file(name,group)+(role?' · '+text(role==='best_logp'?'best log probability':role):'')+'</td>'+
      [count(r.table_bytes),count(r.model_bytes),count(r.hits),pct(r.accuracy),signed(r.delta),
       r.paired_95.map(signed).join(' to '),count(r.changed),count(r.gained),count(r.lost)].map(v=>'<td>'+v+'</td>').join('')+'</tr>';
  }
  return html+'</tbody></table></div>';
}
function showSplit(){
  const key=el('split').value, d=data[key], ref=d.rows.stored;
  const stat=(label,value,note)=>'<div><small>'+label+'</small><strong>'+value+'</strong><p>'+note+'</p></div>';
  el('stats').innerHTML=stat('Probes',count(d.n),count(d.groups)+' address groups')+
    stat('Lattice recall',pct(d.standalone/d.n),count(d.standalone)+' correct retrievals')+
    stat('Qwen with stored values',pct(ref.accuracy),count(ref.hits)+' correct predictions');
  el('scores').innerHTML=scores(d.rows,false);
  el('calibrated').hidden=!cal[key];
  if(cal[key]){
    el('selected').textContent=selected.length?'Selected on validation · '+selected.join(', '):'Measured against the stored baseline.';
    el('calScores').innerHTML=scores(cal[key].rows,'calibration');
  }
}
for(const [key,label] of Object.entries(labels)){
  if(data[key]) el('split').add(new Option(label,key));
}
el('split').onchange=showSplit;
showSplit();
if(task.plan && task.fresh){
  el('task').hidden=false;
  for(const [key,label] of Object.entries({fresh:'Independent addresses',test:'Original test',validation:'Validation'})){
    if(task[key]) el('taskSplit').add(new Option(label,key));
  }
  const showTask=()=>{
    const d=task[el('taskSplit').value];
    const controls=data.controls[el('taskSplit').value];
    el('controls').hidden=!controls;
    if(controls) el('matched').innerHTML=scores(controls.rows,'controls');
    el('taskScores').innerHTML=scores(d.rows,'task');
    const k=task.plan.choices.best_logp, r=d.rows[k];
    const saved=1-r.table_bytes/d.rows.stored.table_bytes;
    el('taskNote').textContent='The '+task.plan.specs[k].pairs+'-pair blend uses '+pct(saved)+' fewer value bytes. Qwen got '+count(r.hits)+' of '+count(d.n)+
      ' right, compared with '+count(d.rows.stored.hits)+' using stored values. Mean value R² was '+mean(r.value_r2).toFixed(3)+
      '. The lattice itself retrieved '+count(d.standalone)+' words correctly with either readout.';
  };
  el('taskSplit').onchange=showTask;
  showTask();
}
const exact=data.exact_fourier;
if(exact?.values_bitwise && exact.writes_bitwise && exact.top_equal && exact.logp_equal){
  el('exact').hidden=false;
  el('exact').innerHTML='The <a href="exact_fourier.json">full Fourier expansion</a> reproduced all '+
    count(exact.coefficient_count)+' values bit for bit. Qwen’s top predictions and target log probabilities matched on all '+
    count(exact.n)+' original test probes. Its <a href="exact_fourier.npz">coefficient payload</a> took '+
    count(exact.table_bytes)+' bytes, '+(exact.table_bytes/exact.stored_table_bytes).toFixed(1)+' times the stored values.';
}
const rows=data.validation.rows, sweeps=new Map();
for(const [name,[family,pairs,bits,scaled]] of Object.entries(data.plan.specs)){
  const order={energy:'Highest energy',spread:'Fixed stride',low:'Low frequencies'}[family];
  if(!order || !rows[name]) continue;
  const label=order+' · '+bits+' bit'+(scaled?' · rescaled':'');
  if(!sweeps.has(label)) sweeps.set(label,[]);
  const r=rows[name];
  sweeps.get(label).push({name,pairs,accuracy:r.accuracy,r2:mean(r.value_r2)});
}
for(const [label,series] of sweeps){
  series.sort((a,b)=>a.pairs-b.pairs);
  el('family').add(new Option(label,label));
}
function inspect(){
  const name=el('point').value, row=rows[name];
  const series=sweeps.get(el('family').value);
  const item=(k,v)=>'<p>'+k+'<b>'+v+'</b></p>';
  el('details').innerHTML=item('Frequency pairs',data.plan.specs[name][1])+item('Features',row.features)+
    item('Qwen accuracy',pct(row.accuracy))+item('Mean R²',mean(row.value_r2).toFixed(4))+
    item('Changed',count(row.changed)+' / '+count(row.n))+item('Value bytes',count(row.table_bytes))+
    item('Model bytes',count(row.model_bytes));
  el('curve').querySelectorAll('circle').forEach(c=>c.setAttribute('r',series[c.dataset.i].name===name?7:4.5));
}
function plot(){
  const series=sweeps.get(el('family').value);
  const first=series[0].pairs, last=series.at(-1).pairs;
  const x=p=>70+550*(p-first)/Math.max(1,last-first);
  const label=(x,y,s,anchor='start')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="13" fill="#486173">'+s+'</text>';
  const line=(y,dashed=false)=>'<path d="M60 '+y+'H630" stroke="'+(dashed?'#112f40':'#d5e0df')+'" '+(dashed?'stroke-dasharray="4 4"':'')+'/>';
  function panel(top,key,title,color,format){
    const vals=series.map(p=>p[key]), acc=key==='accuracy';
    const min=Math.floor(10*Math.min(...vals,acc?rows.stored.accuracy:0))/10;
    const max=Math.max(min+0.1,Math.ceil(10*Math.max(...vals,acc?rows.stored.accuracy:1))/10);
    const y=v=>top+112*(max-v)/(max-min);
    let s=label(60,top-16,title);
    for(let i=0;i<=4;i++){
      const v=min+(max-min)*i/4;
      s+=line(y(v))+label(51,y(v)+4,format(v),'end');
    }
    if(acc) s+=line(y(rows.stored.accuracy),true);
    s+='<polyline stroke="'+color+'" stroke-width="2.5" fill="none" points="'+series.map(p=>x(p.pairs)+','+y(p[key])).join(' ')+'"/>';
    return s+series.map((p,i)=>{
      const caption=p.pairs+' pairs · '+format(p[key]);
      return '<circle role="button" aria-label="'+caption+'" tabindex="0" data-i="'+i+'" cx="'+x(p.pairs)+'" cy="'+y(p[key])+'" fill="'+color+'"><title>'+caption+'</title></circle>';
    }).join('');
  }
  const ticks=Array.from({length:6},(_,i)=>Math.round(first+(last-first)*i/5));
  el('curve').innerHTML=panel(35,'accuracy','Qwen accuracy','#00776f',v=>(v*100).toFixed(1)+'%')+
    panel(195,'r2','Mean value R²','#ac4819',v=>v.toFixed(2))+
    ticks.map(t=>label(x(t),331,t,'middle')).join('')+label(345,355,'Frequency pairs','middle');
  el('point').replaceChildren(...series.map(p=>new Option(p.name,p.name)));
  el('point').selectedIndex=series.findIndex(p=>data.plan.selected.includes(p.name));
  if(el('point').selectedIndex<0) el('point').selectedIndex=0;
  el('curve').querySelectorAll('circle').forEach(c=>{
    c.onclick=()=>{el('point').selectedIndex=Number(c.dataset.i);inspect()};
    c.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();c.onclick()}};
  });
  inspect();
}
el('point').onchange=inspect;
el('family').onchange=plot;
plot();
const power=Object.entries(data.energy), [k,energy]=power[Math.floor(power.length/2)];
el('power').textContent='The first '+k+' frequency pairs capture '+pct(mean(energy))+' of the stored value energy on average across the four heads, before quantization.';
const hold=data.symbol_holdout;
el('folds').textContent=hold.folds+' folds · '+hold.held_out_per_fold+' symbols held out per fold. '+hold.fit+'.';
el('holdout').innerHTML=titleRow(['Ridge features','Width',...data.plan.heads,'Mean R²'])+
  '<tbody>'+Object.entries(hold.methods).map(([name,m])=>'<tr><td>'+text(name.replaceAll('_',' '))+'</td><td>'+m.features+'</td>'+
    [...m.r2,m.mean_r2].map(v=>'<td>'+v.toFixed(5)+'</td>').join('')+'</tr>').join('')+'</tbody>';
if(cal.plan) el('extra').innerHTML=' · <a href="calibration/plan.json">Calibration plan</a>';
</script>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/qwen3_05"))
    args = parser.parse_args()
    (args.output / "index.html").write_text(render(args.output), encoding="utf-8")
