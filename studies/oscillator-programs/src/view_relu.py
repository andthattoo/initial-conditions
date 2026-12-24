"""Build the offline viewer from recorded line scans and recovery metrics."""
import argparse
import json
import math
from pathlib import Path


def render(directory):
    raw = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    data = {k: raw[k] for k in ("width", "samples", "linear_error")}
    data["exact"] = {k: raw["exact"][k] for k in
                     ("queries", "matched_units", "mismatches", "tests")}
    for mode in ("float32", "float64"):
        data[mode] = {k: raw[mode][k] for k in ("queries", "error")}
    width = data["width"]
    segments = data["segments"] = []
    units = []
    for sample in raw["segments"]:
        values = sample["values"]
        if len(values) < 2 or any(len(row) != width or not all(map(math.isfinite, row))
                                  for row in values):
            raise ValueError("Invalid line scan")
        knots = []
        for knot in sorted(sample["knots"], key=lambda k: k["t"]):
            if not 0 <= knot["lo"] <= knot["t"] <= knot["hi"] <= 1:
                raise ValueError("Kink outside its bracket")
            units.append(knot["unit"])
            knots.append({k: knot[k] for k in ("lo", "hi", "t", "unit")})
        segments.append(dict(name=sample["name"], values=values, knots=knots))
    if len(segments) != 2 or sorted(units) != list(range(1, width + 1)):
        raise ValueError("Expected one kink per recovered unit across two segments")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recovering a hidden ReLU layer · Initial Conditions 16</title>
<style>
:root{--ink:#172e31;--muted:#526965;--paper:#f6f4ed;--line:#d7dfd9;--teal:#007468;--rust:#ae461f;--card:#fffefa;--mint:#edf3ed}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1150px,94%);margin:24px auto 42px}
header,footer,.row,.controls,.legend,.legend span,.buttons{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.row,.controls{justify-content:space-between}
header,footer,.small,article p,aside p{font-size:14px}
header,footer,p,.small,dt,th{color:var(--muted)}
footer{margin-top:20px}
a{color:var(--teal);text-underline-offset:3px}
h1,h2,h3{font:normal clamp(38px,5vw,66px)/1.07 Georgia,serif;letter-spacing:-.036em;margin:0}
h1{margin-top:20px}
h2{font-size:clamp(27px,3vw,34px)}
h3{font-size:24px}
p{margin:8px 0}
strong,tbody th{color:var(--ink)}
.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:750;color:var(--teal)}
#intro{max-width:860px;font-size:17px}
.card{margin-top:18px;padding:clamp(14px,2.1vw,28px);background:var(--card);border:1px solid var(--line);border-radius:20px}
.scan,.compare{display:grid;grid-template-columns:minmax(0,2.4fr) minmax(270px,1fr);gap:clamp(18px,3vw,36px)}
.legend{margin:13px 0;font-size:13px;gap:6px 16px}
.legend span{gap:6px}
.legend i{width:17px;height:3px;background:var(--teal)}
.legend .dash{height:0;border-top:2px dashed #829791;background:none}
.legend .kink{width:9px;height:9px;border-radius:50%;background:var(--rust)}
.legend .area{height:12px;background:#f8dfc7}
.chart{margin-top:9px;border-top:1px solid var(--line);padding-top:10px}
.chart strong{font-size:15px}
.chart.selected strong{color:var(--rust)}
.chart:first-child{margin-top:0}
.chart svg{display:block;width:100%;height:173px;cursor:crosshair}
.chart svg text{fill:var(--muted);font:12px system-ui,sans-serif}
.chart .grid{stroke:#dbe4de}
.chart .zero{stroke:#96aba4}
.chart .curve{stroke:var(--teal);stroke-width:2.5;stroke-linejoin:round;fill:none}
.chart .secant{stroke:#829791;stroke-dasharray:5 4;stroke-width:1.6}
.chart .guide{stroke:var(--rust);stroke-width:1.3}
.chart .mark{stroke:var(--rust);stroke-width:1.5}
.chart .dot{fill:var(--rust);stroke:white;stroke-width:1.3}
.chart .active{fill:var(--card);stroke:var(--rust);stroke-width:3}
#hint{margin:12px 0 0}
select,button{background:var(--card);border:1px solid #bdccc8;border-radius:9px;padding:8px 10px;color:var(--ink);font:600 14px system-ui,sans-serif;cursor:pointer}
select:hover,button:hover{background:#e2eee8}
label{font-size:14px}
label select{margin-left:4px}
:focus-visible{outline:3px solid #c77922;outline-offset:2px}
aside{background:var(--mint);border-radius:14px;padding:20px}
#unit{margin:10px 0}
.buttons{gap:6px}
.buttons button{flex:1}
dl{margin:14px 0}
dl div{padding:10px 0;border-top:1px solid #cbd9ce}
dt{font-size:13px}
dd{font:normal 25px/1.23 Georgia,serif;letter-spacing:-.018em;margin:2px 0 0;color:var(--teal);overflow-wrap:anywhere}
#bounds{font:600 15px/1.45 system-ui,sans-serif}
.formula{text-align:center;background:var(--card);padding:10px 4px;border-radius:8px;font:18px/1.35 Georgia,serif;color:var(--ink)}
.note{padding-left:12px;border-left:3px solid var(--teal);margin-top:14px}
.compare{grid-template-columns:minmax(0,1.56fr) minmax(260px,1fr)}
table{font-size:14px;width:100%;border-collapse:collapse;margin:15px 0 12px}
th,td{text-align:right;padding:8px 5px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}
thead th{font-size:12px;line-height:1.3;vertical-align:bottom}
tbody tr:first-child{background:var(--mint)}
#certificate{margin-top:12px}
#program{margin-top:15px}
@media(max-width:930px){
.scan,.compare{grid-template-columns:minmax(0,1fr)}
aside{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px 24px}
dl{margin:6px 0 0}
dl div{padding:2px 0 6px;border-top:0}
dd{font-size:24px}
}
@media(max-width:640px){
aside{padding:15px;display:block}
.chart svg{height:158px}
#intro{font-size:15px}
button{font-size:13px}
main{margin-top:15px}
.eyebrow{font-size:11px}
.legend{gap:5px 10px;font-size:12px}
th,td{font-size:13px;padding:7px 3px}
}
@media(max-width:460px){
table,tbody{display:block}
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:1fr 1.4fr;gap:4px 0;border-bottom:1px solid var(--line);padding:8px}
th,td{border:0}
th{grid-column:span 2}
td{text-align:left;padding:2px}
td:before{content:attr(data-label);font-size:11px;display:block;color:var(--muted)}
}
</style>
</head>
<body>
<main>
<header><span class="eyebrow">Initial Conditions · 16</span><a href="../../reports/EXPERIMENT_16.md">Experiment notes ↗</a></header>
<h1>Recovering a hidden ReLU layer</h1>
<p id="intro"></p>
<section class="card scan" aria-labelledby="heading">
<div>
<div class="row"><h2 id="heading">Two cuts through input space</h2>
<label>Output coordinate <select id="coordinate"></select></label></div>
<div class="legend"><span><i></i>Teacher output</span><span><i class="dash"></i>Line between endpoints</span><span><i class="kink"></i>Recovered kink</span><span><i class="area"></i>Selected interval</span></div>
<div id="plots"></div>
<p class="small" id="hint"></p>
</div>
<aside>
<div>
<span class="eyebrow">Inspect a change of slope</span>
<div class="controls"><h3 id="unit"></h3><select id="pick" aria-label="Select a recovered unit"></select></div>
<div class="buttons"><button id="prev" type="button">← Previous</button><button id="next" type="button">Next →</button></div>
<dl aria-live="polite">
<div><dt>Position on the segment</dt><dd id="position"></dd></div>
<div><dt>Interval containing the kink</dt><dd id="bounds"></dd></div>
</dl>
</div>
<div>
<h3>How to find a kink</h3>
<p>On a straight interval the teacher’s midpoint equals the average of both ends. Test the entire output vector using</p>
<p class="formula">f(a) + f(b) − 2f((a + b) / 2)</p>
<p>If the difference is nonzero, split the interval. Keep refining until each active interval contains a single change of slope.</p>
<p class="note">Different output coordinates can show very different bends at the same input. Select another coordinate to see what changes.</p>
</div>
</aside>
</section>
<section class="card compare">
<div>
<h2>How close was the recovery?</h2>
<p id="certificate"></p>
<table aria-label="Measurement precision and recovery">
<thead><tr><th scope="col">Observations</th><th scope="col">Input queries</th><th scope="col">Result</th></tr></thead>
<tbody id="results"></tbody>
</table>
<p class="small" id="metric"></p>
</div>
<article>
<h3>From bends to a program</h3>
<p>The teacher computes <strong>f(x) = B ReLU(Ax)</strong> with no biases. Each isolated bend reveals one column direction of B. We can reorder hidden units and rescale each by a positive factor if we compensate in the other matrix.</p>
<p>The identity <strong>f(x) − f(−x) = BAx</strong> recovers the product on a basis. For an invertible recovered B we solve for A.</p>
<p id="program" class="note">The lattice uses 123 ticks of local rotations and gains, clips negative values to zero at each site, then executes another 123 ticks. A separate ring checks the computation in exact arithmetic.</p>
</article>
</section>
<footer><span>Single nonlinear layer · Experiment 16</span><a href="evaluation.json">Measured values ↗</a></footer>
</main>
<script>
'use strict';
const data=__DATA__, $=id=>document.getElementById(id);
const {width,segments,exact}=data;
const num=n=>n.toLocaleString('en-US');
const sci=x=>x===0?'0':x.toExponential(3).replace('e-','e−');
const fmt=x=>x!==0&&(Math.abs(x)<.001||Math.abs(x)>=1000)?x.toExponential(1).replace('e-','e−'):Number(x.toPrecision(3)).toString();
const knots=segments.flatMap((s,seg)=>s.knots.map(k=>({...k,seg})));
const shapes=segments.map((s,seg)=>{
  const panel=document.createElement('div');
  panel.className='chart';panel.id='panel'+seg;
  const label=document.createElement('div');
  label.className='row';
  const name=document.createElement('strong');name.textContent=s.name;
  const size=document.createElement('span');size.className='small';size.textContent=s.knots.length+' kinks';
  label.append(name,size);
  const el=document.createElementNS('http://www.w3.org/2000/svg','svg');
  el.id='scan'+seg;el.setAttribute('role','img');
  panel.append(label,el);$('plots').append(panel);
  return el;
});
$('intro').textContent='The teacher has '+width+' hidden units and one nonlinear layer. Along two straight paths, a hidden unit switching on or off creates a bend in the output. We used those bends to reconstruct a local lattice program from inputs and outputs alone.';
$('hint').textContent='Select a spot on either plot to inspect the nearest kink. The horizontal axis runs from 0 to 1 on each segment. Curves use '+num(segments[0].values.length)+' evenly spaced samples each for display only. Markers use the recovered kink positions and interpolate their heights on the curve.';
$('certificate').textContent='The exact comparison matched '+num(exact.matched_units)+' of '+width+' hidden units. The independent replay check found '+num(exact.mismatches)+' mismatched scalar outputs in '+num(exact.tests)+' comparisons.';
$('metric').textContent='FP64 and FP32 describe observation precision. The rotation programs run in FP64. Errors are relative Frobenius norms over all outputs on '+num(data.samples)+' fresh vectors. The linear baseline uses separate random training inputs.';
const measurement=e=>e===null?'Recovery failed':sci(e)+' error';
for(const [name,q,value] of [
  ['Exact arithmetic',exact.queries,exact.matched_units+' / '+width+' units'],
  ['FP64',data.float64.queries,measurement(data.float64.error)],
  ['FP32',data.float32.queries,measurement(data.float32.error)],
  ['Linear baseline',null,measurement(data.linear_error)]]){
  const tr=$('results').insertRow(), th=document.createElement('th');
  th.scope='row';th.textContent=name;tr.append(th);
  for(const [text,label] of [[q===null?'—':num(q),'Input queries'],[value,'Result']]){
    const td=tr.insertCell();td.textContent=text;td.dataset.label=label;
  }
}
// Choose an initial output with a visible departure from its endpoint lines.
let coordinate=0, selected=0, best=-1;
for(let k=0;k<width;k++){
  $('coordinate').add(new Option(String(k+1),String(k+1)));
  const score=segments.reduce((sum,s)=>{
    const y=s.values.map(v=>v[k]), last=y.length-1;
    const spread=Math.max(...y)-Math.min(...y)||1;
    return sum+Math.max(...y.map((v,i)=>Math.abs(v-y[0]-(y[last]-y[0])*i/last)))/spread;
  },0);
  if(score>best){best=score;coordinate=k}
}
$('coordinate').value=coordinate+1;
for(const knot of knots)$('pick').add(new Option('Unit '+knot.unit,String(knot.unit)));
const point=(seg,t)=>{
  const rows=segments[seg].values, z=t*(rows.length-1), i=Math.floor(z);
  return rows[i][coordinate]+(rows[Math.min(i+1,rows.length-1)][coordinate]-rows[i][coordinate])*(z-i);
};
best=-1;
knots.forEach(({seg,t},idx)=>{
  const score=Math.abs(point(seg,t)-point(seg,0)*(1-t)-point(seg,1)*t);
  if(score>best){best=score;selected=idx}
});
function draw(el,seg){
  const s=segments[seg], pick=knots[selected], active=pick.seg===seg;
  $('panel'+seg).classList.toggle('selected',active);
  const w=el.clientWidth,h=el.clientHeight;
  const left=w<360?53:61,right=w-12,top=13,base=h-29;
  const values=s.values.map(row=>row[coordinate]);
  let low=Math.min(...values), high=Math.max(...values);
  if(low===high){low--;high++}
  const x=t=>left+(right-left)*t,y=v=>top+(base-top)*(high-v)/(high-low);
  let svg='';
  if(active){
    const lo=x(pick.lo), hi=x(pick.hi);
    svg+='<rect x="'+lo+'" y="'+(top-6)+'" width="'+(hi-lo)+'" height="'+(base-top+12)+'" fill="#f8dfc7"/>';
  }
  for(const ratio of [0,.5,1]){
    const v=low+(high-low)*ratio;
    svg+='<line class="grid" x1="'+left+'" y1="'+y(v)+'" x2="'+right+'" y2="'+y(v)+'"/>'+
        '<text x="'+(left-7)+'" y="'+(y(v)+4)+'" text-anchor="end">'+fmt(v)+'</text>';
  }
  if(low<0&&high>0)svg+='<line class="zero" x1="'+left+'" x2="'+right+'" y1="'+y(0)+'" y2="'+y(0)+'"/>';
  for(const t of [0,.25,.5,.75,1]){
    svg+='<text x="'+x(t)+'" y="'+(h-5)+'" text-anchor="middle">'+t+'</text>';
  }
  svg+='<line class="secant" x1="'+left+'" y1="'+y(values[0])+'" x2="'+right+'" y2="'+y(values[values.length-1])+'"/>';
  svg+='<polyline class="curve" points="'+values.map((v,i)=>x(i/(values.length-1))+','+y(v)).join(' ')+'"/>';
  for(const k of s.knots){
    const xx=x(k.t), yy=y(point(seg,k.t));
    svg+='<line class="mark" x1="'+xx+'" x2="'+xx+'" y1="'+(base+2)+'" y2="'+(base+8)+'"/>'+
        '<circle class="dot" data-unit="'+k.unit+'" cx="'+xx+'" cy="'+yy+'" r="3.5"/>';
  }
  if(active){
    const xx=x(pick.t), yy=y(point(seg,pick.t));
    svg+='<line class="guide" x1="'+xx+'" x2="'+xx+'" y1="'+(top-6)+'" y2="'+(base+8)+'"/>'+
        '<circle class="active" cx="'+xx+'" cy="'+yy+'" r="5.5"/>';
  }
  el.innerHTML=svg;
  el.setAttribute('aria-label',s.name+', output '+(coordinate+1)+', '+s.knots.length+' changes in slope');
  el.onclick=e=>{
    if(!s.knots.length)return;
    const t=(e.clientX-el.getBoundingClientRect().left-left)/(right-left);
    const k=s.knots.reduce((a,b)=>Math.abs(a.t-t)<=Math.abs(b.t-t)?a:b);
    selectUnit(k.unit);
  };
}
function render(){
  const k=knots[selected];
  $('pick').value=k.unit;
  $('unit').textContent=segments[k.seg].name;
  const digits=Math.min(15,Math.max(6,Math.ceil(-Math.log10(k.hi-k.lo))+2));
  $('position').textContent='t = '+k.t.toFixed(digits);
  $('bounds').textContent=k.lo.toFixed(digits)+' – '+k.hi.toFixed(digits);
  shapes.forEach(draw);
}
function selectUnit(value){
  selected=knots.findIndex(k=>k.unit===Number(value));render();
}
$('coordinate').onchange=e=>{coordinate=Number(e.target.value)-1;render()};
$('pick').onchange=e=>selectUnit(e.target.value);
$('prev').onclick=()=>{selected=(selected+knots.length-1)%knots.length;render()};
$('next').onclick=()=>{selected=(selected+1)%knots.length;render()};
window.addEventListener('resize',render);
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/relu_16"))
    folder = parser.parse_args().output
    (folder / "index.html").write_text(render(folder), encoding="utf-8")
