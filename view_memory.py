"""Build the offline Experiment 02 viewer from an evaluated run."""
import argparse
import json
from pathlib import Path


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Four heads, one ring · Lattice Brain</title>
<style>
:root{--ink:#112f40;--muted:#486173;--teal:#00776f;--orange:#ac4819;--line:#d5e0df;--ice:#e8f4f1}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f1f5f3;font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1060px,93%);margin:38px auto 64px}
header{margin-bottom:20px}
h1,h2,p{margin:0}
h1{font:normal clamp(38px,5vw,60px)/1.07 Georgia,serif;letter-spacing:-.04em;margin:12px 0}
h2{font-size:19px;letter-spacing:-.02em}
p{color:var(--muted);max-width:86ch}
small,.eyebrow{font:600 12px/1.5 ui-monospace,Consolas,monospace;text-transform:uppercase;letter-spacing:.06em;color:var(--teal)}
.eyebrow,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
section,.stats{padding:22px;border:1px solid var(--line);border-radius:15px;background:white;margin-top:16px}
.stats{background:var(--ink);color:#fff;display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
.stats small{color:#92e0d1}
.stats p{color:#d5e3eb;font-size:13px;margin-top:4px}
.stats strong{display:block;font:normal 37px/1.2 Georgia,serif;margin:5px 0}
.stats span{font-size:18px;color:#c3d6e0}
select{font:inherit;font-weight:600;background:white;color:var(--ink);border:1px solid #8da7a9;padding:7px 10px;border-radius:7px}
label{color:var(--muted);font-size:13px}
table{width:100%;border-collapse:collapse;font-size:14px;margin:14px 0}
td,th{padding:8px 10px;text-align:right;border-bottom:1px solid var(--line)}
th{font-size:12px;color:var(--muted);font-weight:600}
td:first-child,th:first-child{text-align:left}
tbody tr:last-child td{border-bottom:0}
tr.focus{background:var(--ice);color:#005d58;font-weight:650}
.ratio{display:grid;grid-template-columns:minmax(24px, 1fr) 62px;align-items:center;gap:8px}
.track{height:8px;background:#e4ebec;border-radius:5px}
.track i{border-radius:5px;background:#748d9c;display:block;height:100%}
.focus i{background:var(--teal)}
.hint,.note,footer{font-size:13px;color:var(--muted)}
.hint{margin-top:7px}
.note{padding:12px 15px;border-left:3px solid var(--teal);background:#f1f8f6;margin-top:12px}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0;font-size:13px;font-weight:600}
#curve{display:block;width:100%;height:auto}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:25px;margin-top:20px}
.cols>div{min-width:0}
.cols table{margin-top:5px}
.inspector .row{margin-bottom:6px}
.inspector .focus{background:#fff1e8;color:var(--orange)}
.inspector .focus i{background:var(--orange)}
strong{font-weight:650}
footer{padding:20px 4px;line-height:1.75}
a{color:var(--teal)}
@media(max-width:700px){
  main{margin-top:20px}
  .stats,.cols{grid-template-columns:1fr}
  .stats>div{display:grid;grid-template-columns:1fr auto;align-items:center;gap:0 10px}
  .stats strong{font-size:26px;grid-area:1/2/3/3}
  .stats p{margin-top:1px}
  section,.stats{padding:15px}
  td,th{padding:7px 4px;font-size:12px}
  .ratio{display:block}
  .track{display:none}
  .cols{gap:10px}
  .eyebrow{font-size:11px;gap:4px}
  select{max-width:100%}
}
</style></head>
<body><main>
<header>
<div class="eyebrow"><span>Lattice Brain &nbsp; / &nbsp; Experiment 02</span><span id="model"></span></div>
<h1>Four heads, one ring</h1>
<p>Can a ring of coupled oscillators recall a stored word and reproduce what four attention heads write into Qwen? Each sequence contains two cues, A and B. Repeating one cue asks for its earlier successor.</p>
</header>
<div id="stats" class="stats"></div>

<section>
<div class="row"><h2>01 &nbsp; Copying accuracy</h2>
<label> Cue endings &nbsp; <select id="subset"><option value="all">All cases</option><option value="distinct">Different last words</option><option value="shared">Same last word</option></select></label></div>
<p class="hint">A shared last word forces the memory to distinguish the first words of the two cues. Each result counts correct top choices.</p>
<table><thead><tr><th>System</th><th style="width:29%">Standalone</th><th style="width:29%">Inside Qwen</th><th>Correct in Qwen</th></tr></thead><tbody id="accuracy"></tbody></table>
<p class="hint">Standalone accuracy measures retrieval from token IDs over the task alphabet. Inside Qwen we replace the four final-position outputs just before their projections and score Qwen’s next token across its full vocabulary. A dash marks a condition without a standalone decoder.</p>
<div class="note" id="compare"></div>
</section>

<section class="inspector">
<div class="row"><h2>02 &nbsp; Inspect a head</h2>
<label> Head &nbsp; <select id="head"></select></label></div>
<p class="hint">Layer and head indices start at zero. Try each head to compare its attention pattern with the quality of its reconstructed output.</p>
<div class="cols" aria-live="polite">
<div><small>Qwen attention at the final token</small>
<table><thead><tr><th>Earlier position</th><th>Different endings</th><th>Shared ending</th></tr></thead><tbody id="attention"></tbody></table>
<p class="hint">Mean attention mass. Remaining attention falls on other positions.</p></div>
<div><small>Reconstruction of head outputs</small>
<table><thead><tr><th>Memory</th><th>Output R²</th><th>Edit R²</th></tr></thead><tbody id="fit"></tbody></table>
<p class="hint">Output R² uses the training mean as its baseline. Edit R² compares the change after replacing A’s successor against a baseline of zero change. A score of 1 means exact agreement.</p></div>
</div>
</section>

<section>
<h2>03 &nbsp; Change a stored value</h2>
<p class="hint">The input stays fixed. At A’s storage step we substitute the alternate successor’s value for one lattice write. We then query A to check the edit and B to check for spillover.</p>
<div id="edit" class="note"></div>
<table><thead><tr><th>Inside Qwen</th><th>Original A</th><th>Alternate A</th><th>Correct B</th></tr></thead><tbody id="swaps"></tbody></table>
<p class="hint" id="counts"></p>
<p id="effects" class="note"></p>
</section>
<section id="stress" hidden>
<h2>04 &nbsp; What happens when a site fills up?</h2>
<p class="hint">Extra cues share the same final word at a single site. We kept both original queries intact and reused the frozen memory. Select a point to see the number of correct predictions.</p>
<div class="legend" id="legend"></div>
<svg viewBox="0 0 640 224" id="curve" role="img" aria-label="Retrieval and full vocabulary prediction accuracy by entries at one ring site"></svg>
<label>Entries per site &nbsp;<select id="entries"></select></label>
<p id="loadLine" class="note" aria-live="polite"></p>
</section>
<footer><strong>Scope</strong> &nbsp; <span id="scope"></span> The task uses synthetic two-word cues. Qwen still processes the prefix and all other heads. This probes a designed memory on a copying task. It leaves open whether the original model contains coupled oscillators.<br>
<a href="summary.json">Run data</a> &nbsp; · &nbsp; <a href="validation.json">Validation grid</a> &nbsp; · &nbsp; <a href="memory.npz">Saved lattice</a></footer>
</main>
<script type="application/json" id="report">__REPORT__</script>
<script>
const R=JSON.parse(document.getElementById('report').textContent);
const $=id=>document.getElementById(id);
const M=R.memory, P=R.patches, L=M.lattice, n=R.test_rows, g=R.groups;
const pct=v=>(v*100).toFixed(1)+'%';
const share=(x,d=n)=>x+' / '+d;
const names={intact:'Intact Qwen',lattice:'Coupled ring',static:'Static memory',independent:'Uncoupled oscillators',no_rotation:'Ring without rotation',last_word:'Last cue word only',direct:'Two-word lookup',mean:'Mean head outputs',zero:'Zero head outputs'};
const systems=Object.keys(names);
function stat(name,x,note){
 return '<div><small>'+name+'</small><strong>'+pct(x/n)+' <span>'+share(x)+'</span></strong><p>'+note+'</p></div>';
}
$('model').textContent=R.capture.model;
$('stats').innerHTML=stat('Ring alone',L.hits,'Recalls the requested successor')+
stat('Ring inside Qwen',P.lattice.hits,'Replaces four final outputs')+
stat('Intact Qwen',P.intact.hits,'Predicts with the original heads');
function row(key,cells){
 return '<tr class="'+(key==='lattice'||key==='impulse_swap'?'focus':'')+'">'+cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
}
function bar(x,d){
 if(x===undefined)return '—';
 return '<div class="ratio"><div class="track"><i style="width:'+pct(x/d)+'"></i></div>'+pct(x/d)+'</div>';
}
function accuracy(){
 const s=$('subset').value;
 const k=s==='all'?'hits':s+'_hits';
 const d=s==='all'?n:s==='shared'?R.shared:n-R.shared;
 $('accuracy').innerHTML=systems.map(t=>row(t,[names[t],bar(M[t]?.[k],d),bar(P[t][k],d),share(P[t][k],d)])).join('');
}
$('subset').onchange=accuracy;
accuracy();
const points=v=>(v>0?'+':'')+(100*v).toFixed(1).replace('-','−');
const [diff,lo,hi]=R.paired_95['lattice-static'];
$('compare').textContent='Across all cases, the coupled ring changed Qwen accuracy by '+points(diff)+' percentage points versus static memory. The paired 95% bootstrap interval runs from '+points(lo)+' to '+points(hi)+' points, resampling whole groups of four related sequences.';
R.capture.heads.forEach((head,i)=>$('head').add(new Option(head,i)));
function inspect(){
 const h=Number($('head').value), a=R.attention;
 $('attention').innerHTML=[['correct','Queried successor'],['other','Other successor'],['initial','First token']].map(([key,title])=>row(key==='correct'?'lattice':'',[title,pct(a.distinct[key][h]),pct(a.shared[key][h])])).join('');
 $('fit').innerHTML=systems.filter(t=>M[t]).map(t=>row(t,[names[t],M[t].r2[h].toFixed(3),M[t].edit_r2[h].toFixed(3)])).join('');
}
$('head').onchange=inspect;
inspect();
$('edit').textContent='The standalone ring returned the alternate A in '+share(L.impulse_A_alternate,2*g)+' queries. It returned the correct B in '+share(L.impulse_B_correct,2*g)+' queries.';
$('swaps').innerHTML=[['lattice','Ring before edit'],['impulse_swap','Ring value edit'],['intact','Intact Qwen'],['key_swap','Qwen key edit'],['value_swap','Qwen value edit'],['kv_swap','Qwen key + value edit'],['teacher_swap','All four outputs exchanged']].map(([k,title])=>row(k,[title,...['a_hits','a_alternate','b_hits'].map(field=>pct(P[k][field]/(2*g)))])).join('');
$('counts').textContent='Each column covers '+2*g+' queries. Original A and alternate A exclude other predicted tokens. Qwen key and value edits hold the original final queries fixed and recompute each selected head’s output. The last row uses complete head outputs from the paired sequence.';
$('scope').textContent=g+' held-out groups, '+n+' sequences and '+L.state_complex.toLocaleString('en-US')+' complex state variables.';
const E=R.edit_effect;
if(E) $('effects').textContent='The edit reduced the original answer’s log odds against the alternate by '+E.lattice_drop.toFixed(2)+' on average in the patched model and '+E.teacher_drop.toFixed(2)+' after the Qwen value edit. Across '+E.groups+' paired contexts the two effects correlated at r = '+E.pearson.toFixed(2)+'.';
if (R.load) {
 $('stress').hidden=false;
 const lines=[['exact','Two-word lookup','#65788a'],['token_only','Ring alone','#00776f'],['intact','Intact Qwen','#19364e'],['lattice','Ring in Qwen','#ac4819'],['zero','Zeroed heads','#856da3']];
 $('legend').innerHTML=lines.map(([,label,color])=>'<span style="color:'+color+'">● '+label+'</span>').join('');
 const X=n=>50+(n-2)*70, Y=r=>184-r*164;
 R.load.forEach((v,i)=>$('entries').add(new Option(v.entries,i)));
 function chart(){
   const chosen=R.load[Number($('entries').value)];
   let svg='<g font-size="12" fill="#486173">';
   for(let y=0;y<=1;y+=.25) svg+='<path stroke="#d7e5e4" d="M50 '+Y(y)+' H615"/><text x="42" y="'+(Y(y)+4)+'" text-anchor="end">'+Math.round(100*y)+'%</text>';
   svg+='<path stroke="#bfcacc" stroke-dasharray="3 4" d="M'+X(chosen.entries)+' 16 V187"/>';
   for(const v of R.load)svg+='<text x="'+X(v.entries)+'" y="207" text-anchor="middle">'+v.entries+'</text>';
   for (const [k,label,color] of lines){
     const pts=R.load.map(v=>X(v.entries)+','+Y(v[k]/v.rows)).join(' ');
     svg+='<polyline stroke="'+color+'" stroke-width="2.4" points="'+pts+'" fill="none"/>';
     R.load.forEach((v,i)=>svg+='<circle style="cursor:pointer" data-i="'+i+'" cx="'+X(v.entries)+'" cy="'+Y(v[k]/v.rows)+'" r="'+(v===chosen?5:3.5)+'" fill="'+color+'"><title>'+label+' · '+share(v[k],v.rows)+'</title></circle>');
   }
   $('curve').innerHTML=svg+'</g>';
   $('loadLine').textContent=lines.map(([k,label])=>label+' '+share(chosen[k],chosen.rows)).join('  ·  ');
 }
 $('curve').onclick=e=>{if(e.target.dataset.i!==undefined){$('entries').value=e.target.dataset.i;chart()}};
 $('entries').onchange=chart;
 $('entries').selectedIndex=R.load.length-1;
 chart();
}
</script></body></html>"""


def render(data):
    if "patches" not in data:
        raise ValueError("Complete the Qwen patch evaluation before generating the report.")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__REPORT__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if (output/"load.json").exists():
        report["load"] = json.loads((output/"load.json").read_text(encoding="utf-8"))
    (output / "index.html").write_text(render(report), encoding="utf-8")
