"""Build the standalone Experiment 06 viewer from measured layer results."""

import argparse
import json
from pathlib import Path


def render(directory):
    data = {key: json.loads((directory / (key + ".json")).read_text(encoding="utf-8"))
            for key in ("plan", "fresh", "test", "interior", "dense", "causality", "onset")}
    data["files"] = [key for key in data["plan"]["chosen"]
                     if (directory / (key + ".npz")).is_file()]
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return HTML.replace("__DATA__", encoded)


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Replacing attention in layer 16 · Lattice Brain 06</title>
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
  .stats{grid-template-columns:1fr}
  .stats>div{display:grid;grid-template-columns:1fr auto;align-items:center;gap:0 10px}
  .stats strong{font-size:25px;grid-area:1/2/3/3}
  .stats p{margin-top:1px}
  section,.stats{padding:14px}
  td,th{padding:7px 6px;font-size:12px}
  .eyebrow{font-size:11px;gap:4px}
}


#slots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:15px;margin-top:16px}
article{padding:14px;background:#f4f7f6;border-radius:10px}
.bar{display:grid;grid-template-columns:85px 1fr 64px;gap:8px;align-items:center;margin-top:8px;font-size:13px}
.track{background:#dfe8e6;border-radius:4px;height:12px;overflow:hidden}
.track i{display:block;height:100%;background:var(--ink)}
.selected i{background:var(--teal)}
.no_binding i{background:var(--orange)}
.zero i{background:#708696}
.bar b{text-align:right}
summary{cursor:pointer;font-weight:600}
details{margin-top:16px}
td small{display:block;text-transform:none;font-weight:500;letter-spacing:0}
select{max-width:100%}
</style>
<main>
<header>
  <div class="row eyebrow"><span>Lattice Brain / Experiment 06</span><span>Qwen3-0.6B · Synthetic copy task</span></div>
  <h1>Replacing attention in layer 16</h1>
  <p>A ring of coupled oscillators reads token IDs and replaces all 16 attention heads and their output projection at every token position. The rest of Qwen stays fixed. These tests cover copying within a 192-word alphabet.</p>
  <div id="stats" class="stats"></div>
  <p class="hint"><span id="summary"></span> <a href="#followup">See the follow-up</a>. Sizes exclude the rest of Qwen and runtime memory.</p>
</header>
<section>
  <div class="row">
    <h2>First comparison · Next-token predictions</h2>
    <label>Probe set <select id="split">
      <option value="fresh">Fresh addresses</option>
      <option value="test">Original test</option>
      <option value="interior">Interior queries</option>
    </select></label>
  </div>
  <div aria-live="polite">
    <p class="hint" id="sample"></p>
    <div class="scroll"><table id="scores"></table></div>
  </div>
  <p class="hint">Δ and its paired 95% bootstrap interval show the accuracy difference from intact Qwen in percentage points. Changed counts all top predictions that differ. Gains and losses count switches in correctness. Log p is the mean log probability of the target.</p>
  <p class="note">Distilled uses the fitted readout without the task gradient. No binding removes the explicit match and successor features. No ring also removes the oscillator features. Zero sets the whole attention output to zero.</p>
  <details>
    <summary>Validation and model selection</summary>
    <p class="hint" id="selection"></p>
    <div class="scroll"><table id="validation"></table></div>
  </details>
</section>
<section>
  <h2>Does the replacement work inside a sequence?</h2>
  <p class="hint" id="queried"></p>
  <div id="slots"></div>
  <p class="hint">Each query comes from a different quarter of a 128-token sequence. Predictions use only the prefix through that query. Later queries can see the earlier answers.</p>
</section>
<section>
  <h2>Every known next token</h2>
  <p class="hint">Scoring all 127 known transitions per sequence includes random distractors. The original rule kept copying after the cue’s answer. Lower negative log probability (NLL) is better.</p>
  <div class="scroll"><table id="dense"></table></div>
  <p class="note" id="causal"></p>
</section>
<section>
  <h2 id="followup">Follow-up on a separate set of cues</h2>
  <p class="hint">The revised rule can predict the second cue word as soon as the first repeats. It suppresses another copy immediately after a two-word match. The compact weights are unchanged.</p>
  <div class="scroll"><table id="revision"></table></div>
  <p class="hint">Counts below cover all known next tokens in the new interior sequences. The cue row scores the answer. The next row scores what comes after that answer.</p>
  <div class="scroll"><table id="positions"></table></div>
  <p class="note" id="replay"></p>
</section>
<footer><a href="../../EXPERIMENT_06.md">Methods and findings</a> · <a href="plan.json">Selection plan</a> · <a href="fresh.json">Fresh data</a> · <a href="test.json">Test data</a> · <a href="interior.json">Interior data</a> · <a href="dense.json">All positions</a> · <a href="onset.json">Follow-up data</a> · <a href="onset.npz">Revised model</a></footer>
</main>
<script>
const data=__DATA__, {capture,validation,chosen}=data.plan;
const el=id=>document.getElementById(id);
const count=x=>x.toLocaleString('en-US');
const pct=x=>(100*x).toFixed(2)+'%';
const pp=x=>(x>0?'+':'')+(100*x).toFixed(2);
const text=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const labels={intact:'Intact',selected:'Selected',distilled:'Distilled',compact:'Compact',no_binding:'No binding',no_ring:'No ring',zero:'Zero',onset:'Revised compact'};
const heading=cols=>'<thead><tr>'+cols.map(c=>'<th scope="col">'+c+'</th>').join('')+'</tr></thead>';
const row=(cols,focus)=>'<tr'+(focus?' class="focus"':'')+'>'+cols.map(c=>'<td>'+c+'</td>').join('')+'</tr>';
function name(key){
  const label=text(labels[key]||key);
  const title=data.files.includes(key)?'<a href="'+encodeURIComponent(key)+'.npz">'+label+'</a>':label;
  const c=validation[chosen[key]];
  return title+(c?'<small>'+count(c.bytes)+' B</small>':'');
}
const original=2*capture.attention_parameters, saved=data.onset.bytes;
const stat=(label,value,note)=>'<div><small>'+label+'</small><strong>'+value+'</strong><p>'+note+'</p></div>';
el('stats').innerHTML=stat('Intact attention',count(original)+' B',count(capture.attention_parameters)+' parameters')+
  stat('Revised compact ring',count(saved)+' B','Rank 128 · follow-up')+
  stat('Size ratio',(original/saved).toFixed(2)+'×','Attention bytes / ring bytes');
function compare(){
  const split=data[el('split').value];
  el('sample').textContent=count(split.n)+' queries · '+count(split.groups)+' groups · '+count(split.positions)+' token positions';
  el('scores').innerHTML=heading(['Condition','Hits','Accuracy','Δ (pp)','95% interval','Changed','Gains','Losses','Log p'])+
    '<tbody>'+Object.entries(split.rows).map(([key,r])=>row([name(key),count(r.hits),pct(r.accuracy),
      pp(r.delta),r.paired_95.map(pp).join(' to '),count(r.changed),count(r.gained),count(r.lost),
      r.logp.toFixed(3)],key==='selected')).join('')+'</tbody>';
}
el('split').onchange=compare;
compare();
el('selection').textContent=data.plan.selection;
el('validation').innerHTML=heading(['Candidate','Hits','Queries','Accuracy','Log p','File bytes'])+
  '<tbody>'+Object.entries(validation).map(([key,r])=>row([text(key),count(r.hits),count(r.n),
    pct(r.hits/r.n),r.logp.toFixed(3),r.bytes?count(r.bytes):'—'],key===chosen.selected)).join('')+'</tbody>';
const {rows,n}=data.interior;
const perSlot=n/rows.intact.by_slot.length;
el('queried').textContent='Correct next-token predictions out of '+count(perSlot)+' queries per slot. This chart always uses the interior probes.';
el('slots').innerHTML=rows.intact.by_slot.map((_,i)=>{
  const bars=['intact','selected','no_binding','zero'].map(key=>{
    const hits=rows[key].by_slot[i];
    return '<div class="bar '+key+'"><span>'+labels[key]+'</span><div class="track" aria-hidden="true">'+
      '<i style="width:'+pct(hits/perSlot)+'"></i></div><b>'+count(hits)+'</b></div>';
  });
  return '<article><small>Query '+(i+1)+'</small>'+bars.join('')+'</article>';
}).join('');
const dense=data.dense, next=data.onset;
el('summary').textContent='Across all known next tokens in follow-up sequences, intact Qwen scored '+
  pct(next.dense.intact.all.accuracy)+' and the revised compact ring scored '+pct(next.dense.onset.all.accuracy)+'.';
el('dense').innerHTML=heading(['Condition','Hits','Total','Accuracy','NLL','Agreement with Qwen'])+
  '<tbody>'+Object.entries(dense).map(([k,v])=>row([labels[k],count(v.all.hits),count(v.all.n),
  pct(v.all.accuracy),v.all.nll.toFixed(3),pct(v.all.agreement)],k==='selected')).join('')+'</tbody>';
function audit(c){
  return 'Truncating each sequence immediately before the answer changed '+count(c.trimmed_top_changed)+' of '+
    count(c.trimmed_queries)+' query predictions. One-token cached decoding changed '+count(c.cache_top_changed)+' of '+
    count(c.cache_queries)+' checked predictions.';
}
el('causal').textContent=audit(data.causality);
el('revision').innerHTML=heading(['Condition','Final hits','Final accuracy','Interior hits','Interior accuracy'])+
  '<tbody>'+Object.entries(next.fresh).map(([k,v])=>row([labels[k],count(v.hits),pct(v.accuracy),
    count(next.interior[k].hits),pct(next.interior[k].accuracy)],k==='onset')).join('')+'</tbody>';
const groups={all:'All positions',cue_first:'First cue word',query:'Full cue',after_answer:'After answer',elsewhere:'Other positions'};
el('positions').innerHTML=heading(['Position','Total','Intact hits','Revised hits','Intact NLL','Revised NLL'])+
  '<tbody>'+Object.entries(next.detail).map(([k,v])=>row([groups[k],count(v.n),count(v.native),
    count(v.ring),v.native_nll.toFixed(3),v.ring_nll.toFixed(3)],k==='all')).join('')+'</tbody>';
el('replay').textContent=audit(next.causality);
</script>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/qwen3_06"))
    args = parser.parse_args()
    (args.output / "index.html").write_text(render(args.output), encoding="utf-8")
