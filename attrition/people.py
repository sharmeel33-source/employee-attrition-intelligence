"""The "people field": one dot per record, regrouped in the browser. Display only."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from . import config, data

AGE_BANDS = ([0, 29, 39, 49, 200], ["Under 30", "30-39", "40-49", "50+"])
TENURE_BANDS = ([-1, 1, 4, 9, 200], ["0-1 years", "2-4 years", "5-9 years", "10+ years"])


def _groups(frame: pd.DataFrame) -> list[dict]:
    """Each way of grouping: its name, the group labels and each record's group number."""
    out = [{"name": "Everyone", "labels": ["All records"], "of": [0] * len(frame)}]
    columns = [("Department", "Department", None), ("Age", "Age", AGE_BANDS),
               ("Time at company", "YearsAtCompany", TENURE_BANDS), ("Overtime", "OverTime", None)]
    for name, column, bands in columns:
        if column not in frame.columns:
            continue
        values = frame[column]
        if bands:
            values = pd.cut(values, bands[0], labels=bands[1])
        elif column == "OverTime":
            values = values.map({"Yes": "Works overtime", "No": "No overtime"}).fillna(values)
        codes, labels = pd.factorize(values.astype("string").fillna("Not stated"), sort=not bands)
        if bands:
            order = [label for label in bands[1] if label in set(labels)]
            order += [label for label in labels if label not in order]
            codes = [order.index(labels[c]) for c in codes]
            labels = order
        out.append({"name": name, "labels": [str(label) for label in labels],
                    "of": [int(c) for c in codes]})
    return out


def field(frame: pd.DataFrame, height: int = 600) -> None:
    known = config.TARGET in frame.columns
    left = [int(v) for v in data.target_vector(frame)] if known else [0] * len(frame)
    payload = json.dumps({"left": left, "groups": _groups(frame), "known": known})
    # "<" is escaped so that text from an uploaded file cannot close the script tag.
    st.iframe(_HTML.replace("__DATA__", payload.replace("<", "\\u003c")), height=height)


_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="color-scheme" content="dark"><style>
@font-face{font-family:Nunito;src:url(app/static/nunito-sans-400.woff2)}
@font-face{font-family:Nunito;font-weight:700;src:url(app/static/nunito-sans-700.woff2)}
html,body{margin:0;background:#3d2147;color:#eeded7;font:15px Nunito,sans-serif;overflow:hidden}
body{border-radius:32px}
#bar{display:flex;flex-wrap:wrap;gap:8px;padding:16px 18px 4px;align-items:center}
button{font:700 14px Nunito,sans-serif;color:#eeded7;background:#4a2a55;border:1px solid #8a6295;
  border-radius:99px;padding:8px 15px;cursor:pointer}
button[aria-pressed=true]{background:#ffa96b;border-color:#ffa96b;color:#2a1430}
button:focus-visible{outline:3px solid #fff0d9}
#key{display:flex;gap:18px;padding:6px 20px;font-size:14px;flex-wrap:wrap}
.d{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px}
.l{background:#ffa96b}.s{border:2px solid #c4718d;width:7px;height:7px}
canvas{display:block;width:100%}
#say{position:absolute;left:-9999px}
#tip{position:absolute;pointer-events:none;background:#2a1430;border:1px solid #ffa96b;
  border-radius:12px;padding:6px 10px;font-size:13px;display:none;white-space:nowrap}
</style></head><body>
<div id="bar" role="group" aria-label="Group the dots by"></div>
<div id="key"></div><canvas role="img"></canvas><div id="tip"></div><p id="say" aria-live="polite"></p>
<script>
const D=__DATA__, N=D.left.length, cv=document.querySelector("canvas"), g=cv.getContext("2d");
const still=matchMedia("(prefers-reduced-motion: reduce)").matches;
let current=Math.min(1,D.groups.length-1), now=null, target=[], labels=[], r=2, W=0, H=0, started=0, from=null;
document.getElementById("key").innerHTML = D.known
  ? '<span><i class="d l"></i>Left (filled, at the centre)</span><span><i class="d s"></i>Stayed (ring)</span><span>One dot is one fictional record</span>'
  : '<span>This file has no Attrition column, so all dots look the same</span>';
D.groups.forEach((grp,i)=>{const b=document.createElement("button");b.textContent=grp.name;
  b.onclick=()=>{current=i;layout(true)};document.getElementById("bar").append(b)});
function layout(move){
  W=cv.clientWidth; H=innerHeight-cv.offsetTop-6;
  cv.width=W*devicePixelRatio; cv.height=H*devicePixelRatio; cv.style.height=H+"px";
  g.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);
  [...document.querySelectorAll("button")].forEach((b,i)=>b.setAttribute("aria-pressed",i==current));
  const grp=D.groups[current], n=grp.labels.length;
  const members=grp.labels.map(()=>[]);
  for(let i=0;i<N;i++) members[grp.of[i]].push(i);
  members.forEach(m=>m.sort((a,b)=>D.left[b]-D.left[a]));
  const cols=Math.min(n, W<560?2:4), rows=Math.ceil(n/cols), cw=W/cols, ch=H/rows;
  const big=Math.max(...members.map(m=>m.length));
  const room=Math.max(20, Math.min(cw/2-8, (ch-46)/2));
  const step=Math.min(room/Math.sqrt(big+1), 9);
  r=Math.max(1.1, step*.46); labels=[]; target=new Array(N);
  members.forEach((m,k)=>{
    const cx=cw*(k%cols+.5), cy=ch*Math.floor(k/cols)+(ch-46)/2+4;
    m.forEach((i,j)=>{const a=j*2.399963, d=step*Math.sqrt(j+.5); target[i]=[cx+d*Math.cos(a), cy+d*Math.sin(a)]});
    const out=m.filter(i=>D.left[i]).length;
    labels.push({x:cx, y:ch*Math.floor(k/cols)+ch-26, name:grp.labels[k],
      text:D.known? out+" of "+m.length+" left ("+Math.round(100*out/m.length)+"%)" : m.length+" records"});
  });
  document.getElementById("say").textContent="Grouped by "+grp.name+". "+labels.map(l=>l.name+": "+l.text).join(". ");
  cv.setAttribute("aria-label", document.getElementById("say").textContent);
  from = now ? now.map(p=>p.slice()) : target.map(p=>[W/2+(Math.random()-.5)*W, H/2+(Math.random()-.5)*H]);
  started=performance.now(); if(still||!move){from=target} requestAnimationFrame(draw);
}
function draw(t){
  const q=still?1:Math.min(1,(t-started)/900), e=1-Math.pow(1-q,3);
  now=target.map((p,i)=>[from[i][0]+(p[0]-from[i][0])*e, from[i][1]+(p[1]-from[i][1])*e]);
  g.clearRect(0,0,W,H);
  for(let i=0;i<N;i++){g.beginPath(); const out=D.known&&D.left[i];
    g.arc(now[i][0],now[i][1],out?r*1.12:r*.8,0,7);
    if(out){g.fillStyle="#ffa96b";g.fill()} else {g.strokeStyle="#c4718d";g.lineWidth=Math.max(.9,r*.45);g.stroke()}}
  g.textAlign="center"; g.globalAlpha=e;
  labels.forEach(l=>{g.fillStyle="#fbeee8"; g.font="700 14px Nunito,sans-serif"; g.fillText(l.name,l.x,l.y);
    g.fillStyle="#d0b9c8"; g.font="13px Nunito,sans-serif"; g.fillText(l.text,l.x,l.y+17)});
  g.globalAlpha=1; if(q<1) requestAnimationFrame(draw);
}
const tip=document.getElementById("tip");
cv.onpointermove=e=>{const x=e.offsetX,y=e.offsetY; let best=-1,d=80;
  for(let i=0;i<N;i++){const q=(now[i][0]-x)**2+(now[i][1]-y)**2; if(q<d){d=q;best=i}}
  if(best<0){tip.style.display="none";return}
  tip.textContent=(D.known?(D.left[best]?"Left":"Stayed"):"Record")+" · "+D.groups.slice(1).map(v=>v.labels[v.of[best]]).join(" · ");
  tip.style.display="block"; tip.style.left=Math.max(4,Math.min(x+12, W-tip.offsetWidth-4))+"px"; tip.style.top=(cv.offsetTop+y+12)+"px"};
cv.onpointerleave=()=>tip.style.display="none";
let width=innerWidth; addEventListener("resize",()=>{if(innerWidth!==width){width=innerWidth;layout(false)}});
document.fonts.ready.then(()=>layout(true));
</script></body></html>"""
