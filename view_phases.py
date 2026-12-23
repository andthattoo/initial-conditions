"""Build the offline report for Experiment 04 from its measured results."""
import argparse
import json
from pathlib import Path


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Generating phases on demand · Lattice Brain</title>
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

.controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;margin-top:18px}
input[type=range]{width:100%;margin:7px 0;accent-color:var(--teal)}
#cue{accent-color:var(--orange)}
output{float:right;font-weight:650;color:var(--ink)}
#strip{display:grid;grid-template-columns:1fr 1fr;gap:4px;margin:12px 0}
#strip svg{display:block;width:100%;height:auto}
.angles{font:13px/1.7 Consolas,monospace;color:var(--ink);margin-top:5px}
button{color:var(--ink);font:inherit;font-weight:600;background:white;border:1px solid #8da7a9;border-radius:7px;padding:7px 12px;cursor:pointer}
button:hover{background:var(--ice)}
@media(max-width:840px){#strip{grid-template-columns:1fr}.row select{max-width:100%}}
</style></head>
<body><main>
<div class="row eyebrow"><span>Lattice Brain &nbsp; / &nbsp; Experiment 04</span><span>Qwen/Qwen3-0.6B</span></div>
<h1>Generating phases on demand</h1>
<p>Can a formula replace the two phase tables used to store and retrieve words? We kept the five-bit value table, readout and ring dynamics fixed, then replaced the same four final attention head outputs in Qwen.</p>
<div class="row" style="margin-top:20px"><small id="selection"></small><label>Evaluation &nbsp;<select id="split"><option value="new">New queries</option><option value="previous">Experiment 03 queries</option><option value="test">Original test</option><option value="validation">Validation</option></select></label></div>
<div class="stats" id="stats"></div>
<section>
<h2>01 &nbsp; Does the answer change?</h2>
<p class="hint">The ring retrieves a word from 192 symbols. Patched Qwen chooses its next token over the full vocabulary. Each row uses the same queries. Select a model name to open its file.</p>
<div class="scroll"><table><thead><tr><th>Phase source</th><th>Ring correct</th><th>Qwen correct</th><th>Qwen Δ points</th><th>95% interval</th><th>Changed</th><th>Gained / lost</th><th>Phase bytes</th><th>File bytes</th></tr></thead><tbody id="results"></tbody></table></div>
<p class="hint">Changes are relative to the stored codebook. Changed counts all top-token switches inside Qwen. Gains and losses count switches across the correct answer. Intervals use a paired bootstrap over groups of four related queries.</p>
<p class="note" id="effect"></p>
</section>
<section>
<div class="row"><h2>02 &nbsp; Build a phase pattern</h2><label>Formula &nbsp;<select id="rule"></select></label></div>
<p class="hint">Each circle is one channel. The tip marks its angle, measured counterclockwise from the right. Multiplying the cue and value adds their angles. Swap the symbols to see whether the product remembers their roles.</p>
<div class="controls">
<label>First cue word <output for="cue" id="cueN"></output><input id="cue" type="range" min="0" max="191" value="43"></label>
<label>Successor word <output for="value" id="valueN"></output><input id="value" type="range" min="0" max="191" value="117"></label>
</div>
<div id="strip"></div>
<div class="row"><small id="unique"></small><button id="swap">Swap symbols</button></div>
<p class="angles" id="formula"></p>
<p class="hint">Symbols are indices in the 192-word alphabet. Each formula produces a fraction of a turn in channel k. The count above checks every ordered pair. Even distinct patterns can interfere when several occupy the same site.</p>
</section>
<section>
<h2>03 &nbsp; How much fits at one site?</h2>
<p class="hint">In the shared-ending portion of the original test, extra cues compete for the same site. Each entry counts successful standalone retrievals. This stress test uses the convolution form of the ring update.</p>
<div class="scroll"><table><thead id="loads"></thead><tbody id="capacity"></tbody></table></div>
</section>
<footer><strong>Scope</strong> &nbsp; The rule was chosen on validation. The two larger evaluations compare only that choice with the stored codebook. A formula descriptor replaces phase data in the saved lattice. The running ring state still occupies 96 KiB per sequence. These synthetic copying tests leave general language performance and end-to-end speed open.<br>
<a id="artifact">Selected lattice</a> &nbsp; · &nbsp; <a id="raw">Split measurements</a> &nbsp; · &nbsp; <a href="models.json">Phase data</a> &nbsp; · &nbsp; <a href="plan.json">Selection</a> &nbsp; · &nbsp; <a href="load.json">Load test</a> &nbsp; · &nbsp; <a href="../qwen3_03/index.html">Experiment 03</a></footer>
</main>
<script type="application/json" id="payload">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('payload').textContent);
const $=id=>document.getElementById(id);
const m=data.models, best=data.plan.selected;
const names={stored:'Stored phases',fourier:'Fourier',poly31:'Polynomial 31',perm31:'Permutation 31',cubic37:'Cubic 37',seeded:'Seed replay'};
const path=k=>k==='stored'?'../qwen3_03/q5.npz':k+'.npz';
const fmt=x=>x.toLocaleString('en-US'), pct=x=>(100*x).toFixed(2)+'%';
const points=x=>(x>0?'+':'')+(100*x).toFixed(2).replace('-','−');
const share=(x,d)=>fmt(x)+' / '+fmt(d);
const stat=(key,v,note)=>'<div><small>'+key+'</small><strong>'+v+'</strong><p>'+note+'</p></div>';
const row=(k,cells)=>'<tr class="'+(k===best?'focus':'')+'">'+cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
function report(){
 const split=$('split').value, {n,groups,rows}=data[split], winner=rows[best], ref=rows.stored;
 $('selection').textContent=names[best]+' selected on validation · '+fmt(n)+' queries';
 $('stats').innerHTML=stat('Patched Qwen',pct(winner.hits/n),pct(ref.hits/n)+' with stored phases')+
 stat('Standalone ring',pct(winner.standalone/n),share(winner.standalone,n)+' correct')+
 stat('Lattice file',(m.stored.bytes/m[best].bytes).toFixed(2)+'× smaller',fmt(m.stored.bytes)+' → '+fmt(m[best].bytes)+' bytes');
 $('results').innerHTML=Object.entries(rows).map(([k,r])=>row(k,['<a href="'+path(k)+'">'+names[k]+'</a>',fmt(r.standalone),fmt(r.hits),points(r.delta),r.paired_95.map(points).join(' to '),fmt(r.changed),r.gained+' / '+r.lost,fmt(m[k].phase_bytes),fmt(m[k].bytes)])).join('');
 $('effect').textContent='Across '+fmt(groups)+' groups, '+names[best]+' changed '+fmt(winner.changed_recall)+' standalone '+(winner.changed_recall===1?'choice':'choices')+' and '+fmt(winner.changed)+' final Qwen '+(winner.changed===1?'prediction':'predictions')+'. Mean absolute error in the estimated storage age was '+winner.age_mae.toFixed(3)+' tokens, compared with '+ref.age_mae.toFixed(3)+' for the stored codebook.';
 $('raw').href=split+'.json';
}
$('artifact').href=path(best);
$('split').onchange=report;
report();
const load=Object.entries(data.load);
$('loads').innerHTML='<tr><th>Phase source</th>'+load.map(([n])=>'<th>'+n+' entries</th>').join('')+'</tr>';
$('capacity').innerHTML=Object.keys(data.test.rows).map(k=>row(k,[names[k],...load.map(([,r])=>share(r[k],r.n))])).join('');
data.plan.law_candidates.forEach(k=>$('rule').add(new Option(names[k],k)));
$('rule').value=best;
function phase(rule,t,k,cue){
 if(rule==='fourier')return (t*k%192)/192;
 if(rule==='cubic37'){
  const a=t%32,b=Math.floor(t/32);
  return ((cue?a*k**3+6*b*k*k:a*k+b*k*k)%37)/37;
 }
 const a=t%31,b=Math.floor(t/31);
 if(cue && rule==='poly31')return ((a*k**3+b*k**4)%31)/31;
 const u=cue?k**7%31:k;
 return ((a*u+b*u*u)%31)/31;
}
function draw(){
 const rule=$('rule').value,q=+$('cue').value,v=+$('value').value;
 $('cueN').textContent=q;
 $('valueN').textContent=v;
 const turns=Array.from({length:32},(_,k)=>{
  const a=phase(rule,q,k,true), b=phase(rule,v,k,false);
  return [a,b,(a+b)%1];
 });
 const labels=['Cue','Value','Product'],colors=['#ac4819','#00776f','#112f40'];
 $('strip').innerHTML=[0,16].map(start=>{
   let svg='<svg viewBox="0 0 504 151" role="img" aria-label="Cue, value and product phases for channels '+start+' to '+(start+15)+'">';
   for(let j=0;j<16;j++){
     const x=77+j*27,k=start+j;
     svg+='<text x="'+x+'" y="17" font-size="11" text-anchor="middle" fill="#486173">'+k+'</text>';
     for(let r=0;r<3;r++){
       const y=43+r*42,a=turns[k][r]*2*Math.PI,dx=10.4*Math.cos(a),dy=-10.4*Math.sin(a);
       if(!j)svg+='<text x="0" y="'+(y+4)+'" fill="'+colors[r]+'" font-size="12" font-weight="600">'+labels[r]+'</text>';
       svg+='<g transform="translate('+x+' '+y+')"><title>'+labels[r]+' · channel '+k+' · '+((turns[k][r]*360)%360).toFixed(1)+'°</title><circle r="10.4" fill="#f3f6f5" stroke="#cad8da"/><path d="M0 0L'+dx+' '+dy+'" stroke="'+colors[r]+'" stroke-width="1.7"/><circle cx="'+dx+'" cy="'+dy+'" r="2.65" fill="'+colors[r]+'"/></g>';
     }
   }
   return svg+'</svg>';
 }).join('');
 const equations={fourier:'Both roles use tk / 192.',poly31:'t = 31b + a. Cue (ak³ + bk⁴) / 31. Value (ak + bk²) / 31.',perm31:'t = 31b + a. Both roles use (au + bu²) / 31. Cue u = k⁷ mod 31. Value u = k.',cubic37:'t = 32b + a. Cue (ak³ + 6bk²) / 37. Value (ak + bk²) / 37.'};
 $('formula').textContent=equations[rule];
 $('unique').textContent=fmt(m[rule].geometry.distinct_products)+' distinct products for 36,864 pairs';
}
$('cue').oninput=$('value').oninput=$('rule').onchange=draw;
$('swap').onclick=()=>{const tmp=$('cue').value;$('cue').value=$('value').value;$('value').value=tmp;draw()};
draw();
</script></body></html>"""


def render(data):
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/qwen3_04"))
    output = parser.parse_args().output
    keys = ("models", "plan", "validation", "test", "new", "previous", "load")
    data = {k: json.loads((output/(k+".json")).read_text(encoding="utf-8")) for k in keys}
    (output/"index.html").write_text(render(data), encoding="utf-8")
