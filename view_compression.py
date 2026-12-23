"""Offline Experiment 03 report. Run after compress_values.py and verify_values.py."""
import argparse
import json
from pathlib import Path


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Compressing the value table · Lattice Brain</title>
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
</style></head>
<body><main>
<div class="row eyebrow"><span>Lattice Brain &nbsp; / &nbsp; Experiment 03</span><span>Qwen/Qwen3-0.6B</span></div>
<h1>Compressing the value table</h1>
<p>How small can we make the table that converts retrieved words into four attention head outputs? We kept the lattice dynamics and phase codes fixed. Accuracy measures Qwen’s most likely next token across its full vocabulary after replacing those four outputs.</p>
<div class="row" style="margin-top:20px"><small id="selection"></small><label>Evaluation &nbsp;<select id="split"><option value="fresh">New queries</option><option value="test">Original test</option><option value="validation">Validation</option></select></label></div>
<div class="stats" id="stats"></div>
<section>
<h2>01 &nbsp; Streaming comparison</h2>
<p class="hint">These finalists use the step-by-step lattice. Select a format name to open its saved model. Table sizes include all decoding data. The NPZ also includes the unchanged phase codes, alphabet and readout parameters.</p>
<div class="scroll"><table><thead><tr><th>Table format</th><th>Table KiB</th><th>NPZ KiB</th><th>Correct</th><th>Accuracy</th><th>Δ points</th><th>95% interval</th><th>Changed</th><th>Gained / lost</th></tr></thead><tbody id="finals"></tbody></table></div>
<p class="hint">Changes are relative to the FP32 table. “Changed” counts any switch in top prediction. Gains and losses count switches across the correct answer. The paired 95% interval measures accuracy change in percentage points, resampling whole groups of four related queries.</p>
<p class="note" id="detail"></p>
<p class="hint" id="follow"></p>
</section>
<section>
<div class="row"><h2>02 &nbsp; One precision for all four heads</h2><label>Inspect &nbsp;<select id="format"></select></label></div>
<p class="hint">Select a point to inspect the initial sweep. The dashed line marks FP32 accuracy. Equal horizontal steps double the packed table size. This sweep used the convolution form of the recurrence, so rounding can differ from streaming.</p>
<div class="plot">
<svg viewBox="0 0 640 252" role="img" aria-label="Full-vocabulary accuracy versus table size in KiB" id="curve"></svg>
<div class="inspect" id="inspect" aria-live="polite"></div></div>
<p class="hint">Integer formats use a separate codebook per head and an FP16 scale per word and head. A lower bit count can preserve aggregate accuracy while changing individual answers.</p>
</section>
<section id="extra" hidden>
<h2>03 &nbsp; Can we recover the signal lost to rounding?</h2>
<p class="hint">The projection correction adjusts the stored scale so the reconstructed vector has the same component along the original vector. It adds no bytes. This exploratory comparison reuses the initial sweep’s inputs and convolution method.</p>
<div class="scroll"><table><thead><tr><th>Precision</th><th>Table KiB</th><th>Uncorrected</th><th>Corrected</th><th>Corrected Δ vs FP32</th><th>Changed</th></tr></thead><tbody id="corr"></tbody></table></div>
<p class="hint">The <a href="projection_q3.npz">corrected 3-bit lattice</a> is available for further tests. <a href="projection.json">See all correction scores</a>.</p>
</section>
<footer><strong>Scope</strong> &nbsp;<span id="scope"></span> This synthetic task uses 192 words and two stored cue pairs. Compression applies to the lattice’s table. Qwen still computes the prefix and all other heads. The comparison leaves overall model memory and speed unmeasured.<br>
<a id="stream" href="#">Streaming data</a> &nbsp; · &nbsp; <a id="raw" href="#">Sweep data</a> &nbsp; · &nbsp; <a href="plan.json">Selection plan</a> &nbsp; · &nbsp; <a href="scale_plan.json">Scale follow-up</a> &nbsp; · &nbsp; <a href="../qwen3_02/index.html">Experiment 02</a></footer>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const compact=data.plan.selected.compact;
const f=(x,n=2)=>x.toFixed(n);
const pct=x=>f(100*x)+'%';
const pp=x=>(x>0?'+':'')+f(x*100).replace('-','−');
const scale=(a,b)=>f(a/b)+'×';
const kib=x=>f(x/1024,1);
const name=k=>{
 if(k==='lossless')return 'Lossless';
 if(k.startsWith('fp'))return k.toUpperCase();
 if(k.startsWith('q'))return k.slice(1)+'-bit';
 return k.replace('projection_','Projection · ').replace('norm_','Norm · ').replace('mix_','').replaceAll('_','/').replace(/q([0-9]+)/,'$1-bit');
};
const stat=(key,v,note)=>'<div><small>'+key+'</small><strong>'+v+'</strong><p>'+note+'</p></div>';
const uniform=Object.keys(data.fresh.rows).filter(k=>/^(fp32|fp16|q[1-8])$/.test(k)).sort((a,b)=>data.fresh.rows[a].table_bytes-data.fresh.rows[b].table_bytes);
uniform.forEach(k=>$('format').add(new Option(name(k),k)));
$('format').value=uniform.includes(compact)?compact:'fp32';
function chart(){
 const rows=data[$('split').value].rows;
 const key=$('format').value,cur=rows[key],base=rows.fp32;
 const X=k=>52+Math.log2(rows[k].table_bytes/12288)*110;
 const acc=uniform.map(k=>rows[k].accuracy);
 const lo=Math.floor(Math.min(...acc)*20)/20,hi=Math.ceil(Math.max(...acc)*20)/20;
 const Y=y=>210-178*(y-lo)/(hi-lo||1);
 let s='<g font-size="12" fill="#486173">';
 for(let i=0;i<=4;i++){
   const a=lo+(hi-lo)*i/4;
   s+='<path d="M51 '+Y(a)+' H610" stroke="#d7e5e4"/><text x="44" y="'+(Y(a)+4)+'" text-anchor="end">'+f(a*100,1)+'%</text>';
 }
 for(let i=0;i<=5;i++)s+='<text x="'+(52+i*110)+'" y="231" text-anchor="middle">'+(12*2**i)+' KiB</text>';
 s+='<path d="M51 '+Y(base.accuracy)+' H610" stroke="#ac4819" stroke-dasharray="4 4"/>';
 s+='<polyline fill="none" stroke="#00776f" stroke-width="2.4" points="'+uniform.map(k=>X(k)+','+Y(rows[k].accuracy)).join(' ')+'"/>';
 for(const k of uniform){
   const selected=k===key;
   s+='<circle data-key="'+k+'" style="cursor:pointer" cx="'+X(k)+'" cy="'+Y(rows[k].accuracy)+'" r="'+(selected?7:4.7)+'" fill="'+(selected?'#ac4819':'#00776f')+'" stroke="white" stroke-width="1.5"><title>'+name(k)+' · '+pct(rows[k].accuracy)+'</title></circle>';
 }
 $('curve').innerHTML=s+'</g>';
 const fields=[['Table',cur.table_bytes.toLocaleString('en-US')+' B'],['Compression',scale(base.table_bytes,cur.table_bytes)],['Top choice',pct(cur.accuracy)],['Correct',cur.hits+' / '+cur.n],['Gained / lost',cur.gained+' / '+cur.lost],['Log probability Δ',f(cur.delta_logp,4)]];
 $('inspect').innerHTML='<small>'+name(key)+' sweep</small>'+fields.map(([l,v])=>'<p>'+l+'<b>'+v+'</b></p>').join('');
}
function show(){
 const split=$('split').value;
 const stream=data['stream_'+split],rows=stream.rows,base=rows.fp32,c=rows[compact];
 $('selection').textContent='Initial validation choice · '+name(compact)+' · '+stream.n.toLocaleString('en-US')+' queries';
 $('stats').innerHTML=stat('Table compression',scale(base.table_bytes,c.table_bytes),kib(base.table_bytes)+' → '+kib(c.table_bytes)+' KiB')+
 stat('Whole lattice file',scale(base.artifact_bytes,c.artifact_bytes),kib(base.artifact_bytes)+' → '+kib(c.artifact_bytes)+' KiB')+
 stat('Patched Qwen',pct(c.accuracy),pp(c.delta)+' percentage points vs FP32');
 $('finals').innerHTML=data.scale_plan.formats.map(k=>{
   const r=rows[k],file=k==='fp32'?'../qwen3_02/memory.npz':k+'.npz';
   return '<tr class="'+(k===compact?'focus':'')+'">'+['<a href="'+file+'">'+name(k)+'</a>',kib(r.table_bytes),kib(r.artifact_bytes),r.hits+' / '+r.n,pct(r.accuracy),pp(r.delta),r.paired_95.map(pp).join(' to '),r.changed,r.gained+' / '+r.lost].map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 }).join('');
 $('detail').textContent='The initial validation rule selected '+name(compact)+'. It required no decrease in correct answers, at least 98% agreement on top choices and at most 0.02 nat of mean target log probability loss. Only the lossless format guarantees exact reconstruction of every original value.';
 $('follow').textContent='The exploratory follow-up adjusted the scales to preserve each vector’s length (Norm) or its component along the original direction (Projection). It reused the evaluation sets and allowed 96.5% validation agreement. Mixed bit counts follow the order '+data.plan.heads.join(', ')+'.';
 $('scope').textContent='The unchanged standalone memory recovered '+stream.standalone+' of '+stream.n+' words.';
 $('stream').href='stream_'+split+'.json';
 $('raw').href=split+'.json';
 if(data.projection) {
   $('extra').hidden=false;
   $('corr').innerHTML=[2,3,4,5].map(b=>{
     const r=data.projection[split]['projection_q'+b],u=data[split].rows['q'+b];
     return '<tr>'+[b+' bits',kib(r.table_bytes),u.hits+' / '+u.n,r.hits+' / '+r.n,pp(r.delta)+' points',r.changed].map(v=>'<td>'+v+'</td>').join('')+'</tr>';
   }).join('');
 }
 chart();
}
$('curve').onclick=e=>{if(e.target.dataset.key){$('format').value=e.target.dataset.key;chart()}};
$('format').onchange=chart;
$('split').onchange=show;
show();
</script></body></html>"""


def render(data):
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/qwen3_03"))
    output = parser.parse_args().output
    keys = ("plan", "scale_plan", "validation", "test", "fresh",
            "stream_validation", "stream_test", "stream_fresh")
    data = {k: json.loads((output/(k+".json")).read_text(encoding="utf-8")) for k in keys}
    if (output/"projection.json").is_file():
        data["projection"] = json.loads((output/"projection.json").read_text(encoding="utf-8"))
    (output/"index.html").write_text(render(data), encoding="utf-8")
