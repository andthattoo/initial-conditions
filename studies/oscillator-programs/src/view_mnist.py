"""Build the offline MNIST explorer from held-out images and saved evaluation data."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from mnist_teacher import OUT, load_data


def gallery(predictions, images, labels, report):
    """Use a fixed, label-balanced selection that includes teacher errors."""
    n = len(labels)
    if images.shape != (n, 784) or images.dtype != np.uint8 or report["samples"] != n:
        raise ValueError("Expected flattened MNIST test images")
    if not np.array_equal(predictions["labels"], labels):
        raise ValueError("Prediction labels do not match the test split")
    models = ("teacher", "lattice", "fp64", "fp32")
    for model in models:
        pred = predictions[model]
        if pred.shape != (n,) or not np.isin(pred, np.arange(10)).all():
            raise ValueError("Invalid prediction array")
        if np.mean(pred == labels) != report[model + "_accuracy"]:
            raise ValueError(f"{model} accuracy disagrees with saved labels")
        if model != "teacher":
            field = "disagreements" if model == "lattice" else model + "_disagreements"
            if np.count_nonzero(pred != predictions["teacher"]) != report[field]:
                raise ValueError(f"Inconsistent {model} disagreement count")
    for name in ("teacher_logits", "lattice_logits"):
        logits = predictions[name]
        if logits.shape != (n, 10) or not np.isfinite(logits).all():
            raise ValueError("Invalid logit array")
    indices = set()
    correct = predictions["teacher"] == labels
    for digit in range(10):
        for mask in (correct, ~correct):
            indices.update(np.flatnonzero(mask & (labels == digit))[:3])
    for name in models[1:]:
        indices.update(np.flatnonzero(predictions[name] != predictions["teacher"])[:5])
    return [dict(index=int(i), pixels=b64encode(images[i].tobytes()).decode("ascii"),
                 label=int(labels[i]), teacher_logits=predictions["teacher_logits"][i].tolist(),
                 lattice_logits=predictions["lattice_logits"][i].tolist(),
                 **{name: int(predictions[name][i]) for name in models}) for i in sorted(indices)]


def render(directory):
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    scan = json.loads((directory / "scan.json").read_text(encoding="utf-8"))
    if report["queries"] != scan["queries"] or report["outputs"] != 10:
        raise ValueError("Mismatched scan and MNIST audit")
    _, _, images, labels = load_data()
    with np.load(directory / "test_predictions.npz", allow_pickle=False) as archive:
        pred = dict(archive)
        examples = gallery(pred, images, labels, report)
        report['shared_errors'] = int(np.sum((pred['teacher'] != labels) &
                                            (pred['lattice'] == pred['teacher'])))
    cert = report.pop("certificate", {}) or {}
    n = report["width"]
    changed, dead = cert.get("invisible", []), cert.get("dead", [])
    verified = (
        all(cert.get(layer + "_matched") == n for layer in ("first", "second", "third"))
        and cert.get("fourth_matched") == n - len(dead)
        and all(row.get("proof", {}).get("verified") for row in changed + dead)
        and cert.get("mismatches") == 0 and cert.get("tests") == 10 * len(labels)
        and all(d.get(k, True) is not False for d in (cert, report) for k in ("verified", "certified"))
    )
    keys = ("tests", "mismatches", "ring_ticks", "tick_tests", "replaced_coefficients")
    audit = {k: cert.get(k) for k in keys}
    extra = {k: scan[k] for k in ("prefix_queries", "third", "initial_rays", "output_directions")
             if isinstance(scan.get(k), int)}
    payload = dict(report=report, audit=audit, verified=verified, scan=extra, examples=examples)
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", encoded)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Handwritten digits · Initial Conditions 21</title>
<style>
:root{--ink:#172e31;--muted:#526965;--paper:#f6f4ed;--line:#d7dfd9;--teal:#007468;--rust:#ae461f;--card:#fffefa;--mint:#edf3ed}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1100px,94%);margin:24px auto 42px}
header,footer,.row,.controls,label{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.row{justify-content:space-between}
header,footer,p,label,dt,th,#position{font-size:14px;color:var(--muted)}
footer{margin-top:20px}
a{color:var(--teal);text-underline-offset:3px}
h1,h2,h3{font:normal clamp(38px,5vw,66px)/1.07 Georgia,serif;letter-spacing:-.036em;margin:0}
h1{margin-top:20px}
h2{font-size:clamp(27px,3vw,34px)}
h3{font-size:24px}
p{margin:8px 0}
strong,tbody th{color:var(--ink)}
.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:750;color:var(--teal)}
#intro{max-width:875px;font-size:17px}
.card{margin-top:18px;padding:clamp(14px,2.1vw,28px);background:var(--card);border:1px solid var(--line);border-radius:20px}
.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-top:18px}
.stats article{border-left:2px solid #9dbbb0;padding:2px 0 2px 15px}
.stats strong{display:block;color:var(--teal);font:normal clamp(29px,3vw,37px)/1.2 Georgia,serif;letter-spacing:-.02em}
.stats span{font-size:14px;color:var(--muted)}
select,button{background:var(--card);border:1px solid #bdccc8;border-radius:9px;padding:8px 10px;color:var(--ink);font:600 14px system-ui,sans-serif;cursor:pointer}
select:hover,button:hover{background:#e2eee8}
button:disabled{opacity:.42;cursor:default}
label{gap:7px}
:focus-visible{outline:3px solid #c77922;outline-offset:3px}
#examples{display:grid;grid-template-columns:minmax(315px,.95fr) minmax(0,1.34fr);gap:clamp(16px,3vw,38px);margin-top:18px}
aside{background:var(--mint);border-radius:14px;padding:18px}
#picture{display:flex;gap:20px;align-items:center;margin-top:14px}
#digit{width:47%;max-width:170px;height:auto;display:block;border-radius:10px;background:var(--ink);image-rendering:pixelated}
dl{margin:0;flex:1}
dl div{display:flex;align-items:center;gap:6px;justify-content:space-between;border-bottom:1px solid #cfddd1;padding:2px 0}
dd{font:normal 24px/1.3 Georgia,serif;margin:0}
#decision{font-size:13px;font-weight:700;color:var(--teal)}
#decision.error{color:var(--rust)}
#story{min-height:3em}
#gallery{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:4px;margin:12px 0}
#gallery button{padding:0;border:0;border-radius:4px;background:var(--ink)}
#gallery button[aria-pressed=true]{outline:3px solid var(--rust);outline-offset:1px;z-index:1}
#gallery canvas{display:block;width:100%;height:auto;border-radius:4px}
#scores{margin:12px 0;font-size:14px}
.score{display:grid;grid-template-columns:30px minmax(0,1fr) 80px 80px;gap:10px;align-items:center;min-height:34px;padding:4px 7px;border-radius:5px;text-align:right}
.score:first-child{color:var(--muted);font-size:13px}
.score span:first-child,.score strong{text-align:center}
.score.top{background:var(--mint);font-weight:700}
.score.true strong{color:var(--rust);outline:1px solid var(--rust);border-radius:5px}
.track{height:20px;position:relative}
.track:before{content:'';position:absolute;left:50%;height:100%;width:1px;background:#a4b9b2}
.track i{position:absolute;height:7px;border-radius:2px;top:2px;background:var(--teal)}
.track i+i{top:11px;background:#506fa7}
#scores .score span:nth-child(3){color:var(--teal)}
#scores .score span:nth-child(4){color:#435f92}
.note{padding-left:12px;border-left:3px solid var(--teal);margin-top:14px}
.compare{display:grid;grid-template-columns:minmax(0,.92fr) minmax(0,1.25fr);gap:26px}
table{width:100%;font-size:14px;border-collapse:collapse;margin:12px 0}
th,td{text-align:right;padding:8px 5px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}
thead th{font-size:12px;vertical-align:bottom;line-height:1.3}
#proof{margin:8px 0;color:var(--teal);font-weight:700}
@media(max-width:850px){
#examples,.compare{grid-template-columns:minmax(0,1fr)}
#gallery{grid-template-columns:repeat(12,minmax(0,1fr))}
.stats{grid-template-columns:repeat(2,minmax(0,1fr))}
}
@media(max-width:540px){
main{margin-top:15px}
#intro{font-size:15px}
.stats span{font-size:13px}
.stats article{padding-left:9px}
aside{padding:12px}
#gallery{grid-template-columns:repeat(8,minmax(0,1fr))}
#picture{gap:12px}
#picture dt{font-size:12px}
#digit{width:43%}
.score{grid-template-columns:22px minmax(0,1fr) 62px 62px;gap:4px;padding:3px;font-size:12px}
.score:first-child{font-size:11px}
th,td{font-size:12px;padding:7px 3px}
select,button{padding:7px;font-size:13px}
.controls{gap:8px}
.eyebrow{font-size:11px}
}
@media(max-width:390px){
#position{order:-1;width:100%;text-align:center}
.stats strong{font-size:25px}
table,tbody{display:block}
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px 0;border-bottom:1px solid var(--line);padding:8px}
th,td{border:0}
th{grid-column:span 3}
td{text-align:left;padding:2px}
td:before{content:attr(data-label);font-size:11px;display:block;color:var(--muted)}
}
</style>
</head>
<body>
<main>
<header><span class="eyebrow">Initial Conditions · 21</span><a href="../../reports/EXPERIMENT_21.md">Experiment notes ↗</a></header>
<h1>Reading handwritten digits</h1>
<p id="intro"></p>
<div class="stats">
<article><strong id="samples"></strong><span>MNIST test images</span></article>
<article><strong id="accuracy"></strong><span>Teacher accuracy</span></article>
<article><strong id="agreement"></strong><span>Exact lattice agreement</span></article>
<article><strong id="mistakes"></strong><span>Shared mistakes</span></article>
</div>
<section class="card" aria-labelledby="heading">
<div class="row"><h2 id="heading">Inspect a test image</h2>
<div class="controls">
<label>Teacher<select id="filter"><option value="all">All examples</option><option value="wrong">Mistakes</option><option value="right">Correct</option></select></label>
<label>Label<select id="label"><option value="all">All digits</option></select></label>
</div></div>
<div id="examples">
<aside>
<div class="row"><span class="eyebrow" id="sample"></span><span id="decision"></span></div>
<div id="picture">
<canvas id="digit" width="28" height="28" role="img"></canvas>
<dl>
<div><dt>True label</dt><dd id="truth"></dd></div>
<div><dt>Teacher</dt><dd id="teacher"></dd></div>
<div><dt>Exact lattice</dt><dd id="lattice"></dd></div>
<div><dt>FP64</dt><dd id="fp64"></dd></div>
<div><dt>FP32</dt><dd id="fp32"></dd></div>
</dl>
</div>
<p id="story" aria-live="polite"></p>
<div class="row"><button id="prev">← Previous</button><span id="position"></span><button id="next">Next →</button></div>
<div id="gallery" aria-label="Sample images"></div>
<p id="sampling"></p>
</aside>
<article>
<h3>Scores for all ten digits</h3>
<p>Each bar shows a raw score, or logit. Positive scores extend right from zero. The shaded row marks the teacher’s prediction and the outline marks the true label.</p>
<div id="scores" role="table" aria-label="Raw scores by digit">
<div role="row" class="score"><span role="columnheader">Digit</span><span role="columnheader">0</span><span role="columnheader">Teacher</span><span role="columnheader">Lattice</span></div>
</div>
<p class="note">The exact ring and teacher choose digits before rounding the displayed scores. The blue bars show the exact ring. The green bars show the teacher.</p>
</article>
</div>
</section>
<section class="card compare">
<article>
<h2>Did the extraction work?</h2>
<p id="proof"></p>
<p id="certificate"></p>
<p id="probes" class="note"></p>
</article>
<article>
<h2>How accurate is each run?</h2>
<table aria-label="Agreement, classification accuracy and relative logit error">
<thead><tr><th scope="col">Run</th><th scope="col">Accuracy</th><th scope="col">Agreement</th><th scope="col">Logit error</th></tr></thead>
<tbody id="results"></tbody>
</table>
<p>Accuracy compares predictions with MNIST labels. Agreement compares them with the teacher. Logit error is relative Frobenius error over the full test split.</p>
</article>
</section>
<footer><span>MNIST · Experiment 21</span><a href="scan.json">Discovery history ↗</a><a href="metrics.json">Measured values ↗</a></footer>
</main>
<script>
'use strict';
const {report:r,audit:a,verified,examples,scan}=__DATA__;
const $=id=>document.getElementById(id),num=x=>x.toLocaleString('en-US');
const pct=x=>x===1?'100%':(x*100).toFixed(2)+'%';
$('intro').textContent='A classifier with four layers of '+r.width+' ReLU units reads 28 × 28 pixel images. Can a lattice reconstructed from input and output vectors reproduce its decisions, including its mistakes?';
$('samples').textContent=num(r.samples);$('accuracy').textContent=pct(r.teacher_accuracy);
$('agreement').textContent=pct(r.agreement);$('mistakes').textContent=num(r.shared_errors);
$('sampling').textContent='The gallery includes up to three correct and three mistaken teacher predictions per label, in test order, plus up to five disagreements per run. Summary figures use the full test split.';
$('proof').textContent=verified?'Exact equivalence verified for every real input.':'No complete all-input proof recorded.';
$('certificate').textContent=(verified?'An independent audit checked the reconstructed maps against the teacher, accounting for permutation and positive scaling. ':'')+
 (a.tests!=null?'The test split yielded '+num(a.mismatches)+' mismatches across '+num(a.tests)+' exact logit comparisons.':'');
$('probes').textContent='Extraction used '+num(r.queries)+' synthetic probes with exact logits'+(scan.prefix_queries?', including '+num(scan.prefix_queries)+' to recover the first two layers':'')+'. '+(r.protocol?.in_unit_cube===0?'Every probe fell outside the normal pixel range. ':'')+'The exact ring takes '+num(a.ring_ticks)+' ticks. The floating-point oscillator takes '+num(r.period)+' ticks and stores '+num(r.scalars)+' scalars, matching the network’s weight count.';
for(const [name,acc,agreement,error] of [
  ['Teacher',r.teacher_accuracy,1,'—'],['Exact ring',r.lattice_accuracy,r.agreement,a.mismatches===0?'0':'—'],
  ['FP64',r.fp64_accuracy,r.fp64_agreement,r.relative_fp64.toExponential(3)],
  ['FP32',r.fp32_accuracy,r.fp32_agreement,r.relative_fp32.toExponential(3)]]){
 const tr=$('results').insertRow(),th=document.createElement('th');
 th.scope='row';th.textContent=name;tr.append(th);
 for(const [text,label] of [[pct(acc),'Accuracy'],[pct(agreement),'Agreement'],[error,'Logit error']]){
   const td=tr.insertCell();td.textContent=text;td.dataset.label=label;
 }
}
function draw(el,s){
 const pixels=atob(s.pixels),g=el.getContext('2d'),im=g.createImageData(28,28);
 for(let i=0;i<784;i++){
   const k=pixels.charCodeAt(i);im.data.set([k,k,k,255],4*i);
 }
 g.putImageData(im,0,0);
}
for(let i=0;i<10;i++){
 $('label').add(new Option(String(i),String(i)));
 const row=document.createElement('div');row.setAttribute('role','row');row.className='score';row.id='digit'+i;
 row.innerHTML='<strong role="rowheader">'+i+'</strong><div class="track" aria-hidden="true"><i></i><i></i></div><span role="cell"></span><span role="cell"></span>';
 $('scores').append(row);
}
let list,pos;
function show(k){
 pos=(k+list.length)%list.length;
 const s=list[pos],correct=s.teacher===s.label;
 $('digit').setAttribute('aria-label','MNIST image '+s.index+' labeled '+s.label);draw($('digit'),s);
 $('sample').textContent='Test index '+s.index;
 $('decision').textContent=correct?'Correct':'Teacher mistake';
 $('decision').classList.toggle('error',!correct);
 $('truth').textContent=s.label;
 for(const id of ['teacher','lattice','fp64','fp32'])$(id).textContent=s[id];
 $('story').textContent=s.teacher===s.lattice?
  (correct?'Both models correctly read this digit as '+s.label+'.':'Both models chose '+s.teacher+'. The MNIST label is '+s.label+'.'):
  'The teacher chose '+s.teacher+' and the exact lattice chose '+s.lattice+'.';
 $('position').textContent=(pos+1)+' / '+list.length;
 Array.from($('gallery').children).forEach((el,i)=>el.setAttribute('aria-pressed',String(i===pos)));
 const limit=Math.max(1,...s.teacher_logits.map(Math.abs),...s.lattice_logits.map(Math.abs));
 for(let i=0;i<10;i++){
  const row=$('digit'+i);row.classList.toggle('top',s.teacher===i);row.classList.toggle('true',s.label===i);
  [s.teacher_logits[i],s.lattice_logits[i]].forEach((v,j)=>{
   const bar=row.querySelectorAll('i')[j],text=row.querySelectorAll('span')[j],len=50*Math.abs(v)/limit;
   bar.style.width=len+'%';bar.style.left=(v<0?50-len:50)+'%';
   text.textContent=v.toFixed(3);text.title=String(v);
  });
 }
}
function filter(){
 const mode=$('filter').value;
 const subset=examples.filter(s=>mode==='all'||(s.teacher===s.label)===(mode==='right'));
 for(const opt of $('label').options)opt.disabled=opt.value!=='all'&&!subset.some(s=>s.label===Number(opt.value));
 if($('label').selectedOptions[0].disabled)$('label').value='all';
 list=subset.filter(s=>$('label').value==='all'||s.label===Number($('label').value));
 $('gallery').replaceChildren(...list.map((s,i)=>{
   const btn=document.createElement('button'),c=document.createElement('canvas');
   btn.title='Test index '+s.index+' · label '+s.label;btn.setAttribute('aria-label',btn.title);
   c.width=c.height=28;draw(c,s);btn.append(c);btn.onclick=()=>show(i);return btn;
 }));
 $('prev').disabled=$('next').disabled=list.length===1;
 show(0);
}
$('filter').options[1].disabled=!examples.some(s=>s.teacher!==s.label);
$('filter').options[2].disabled=!examples.some(s=>s.teacher===s.label);
$('filter').onchange=$('label').onchange=filter;
$('prev').onclick=()=>show(pos-1);$('next').onclick=()=>show(pos+1);
filter();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    folder = parser.parse_args().output
    (folder / "index.html").write_text(render(folder), encoding="utf-8")
