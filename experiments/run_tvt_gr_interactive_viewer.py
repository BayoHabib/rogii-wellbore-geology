#!/usr/bin/env python3
"""Serve an interactive TVT(MD) / raw GR viewer for every training well."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument(
        "--stability-csv",
        type=Path,
        default=Path("outputs/anchor_baseline_gr_stable_wells/per_well_anchor_gr_stability.csv"),
    )
    parser.add_argument(
        "--delta-json",
        type=Path,
        default=Path("outputs/delta_steering/delta_pred_per_well.json"),
        help="predictions hors-echantillon de delta (erreur de pilotage) par puits",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def _load_well(path: Path, stability: float | None, delta: dict | None = None) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as archive:
        md = np.asarray(archive["h_MD"], dtype=np.float32)
        gr = np.asarray(archive["h_GR"], dtype=np.float32)
        tvt = np.asarray(archive["h_TVT"], dtype=np.float32)
        z = np.asarray(archive["h_Z"], dtype=np.float32)
        tvt_input = np.asarray(archive["h_TVT_input"], dtype=np.float32)
        visible = np.asarray(archive["h_visible_mask"], dtype=bool)
        well_id = str(archive["well_id"].item())
        t_tvt = np.asarray(archive["t_TVT"], dtype=np.float32)
        t_gr = np.asarray(archive["t_GR"], dtype=np.float32)
    # Typewell : GR de reference en fonction de TVT, trie par TVT (meme echelle que h_TVT).
    t_ok = np.isfinite(t_tvt) & np.isfinite(t_gr)
    t_tvt, t_gr = t_tvt[t_ok], t_gr[t_ok]
    order = np.argsort(t_tvt)
    t_tvt, t_gr = t_tvt[order], t_gr[order]
    # sigma du modele de composition, estime sur la section visible ou TVT est connu (realisable).
    # Il fixe la precision atteignable : precision(TVT) = sigma / |dTW_GR/dTVT|.
    sigma = float("nan")
    known = visible & np.isfinite(tvt_input) & np.isfinite(gr)
    if known.sum() >= 50 and t_tvt.size >= 8:
        resid = gr[known] - np.interp(tvt_input[known], t_tvt, t_gr)
        sigma = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
    valid = np.isfinite(md) & np.isfinite(gr) & np.isfinite(tvt) & np.isfinite(z)
    md, gr, tvt, tvt_input, visible, z = (
        md[valid], gr[valid], tvt[valid], tvt_input[valid], visible[valid], z[valid])
    anchor = np.flatnonzero(visible)
    if not anchor.size:
        raise ValueError("well has no visible anchor")

    # Courbe predite par le modele a un parametre : le toit est une droite,
    # top(MD) = top(a0) + (b_hold + delta) * dMD, et TVT = top - Z.
    # b_hold (pente qui maintient le TVT constant) est recalcule ici pour rester coherent
    # avec le masque de ce fichier ; seul delta vient de l'estimation hors-echantillon.
    tvt_pred: list[float | None] | None = None
    if delta is not None:
        a0 = int(anchor[-1])
        ev = np.arange(a0 + 1, md.size)
        if ev.size > 10:
            dmd = md[ev] - md[a0]
            denom = float(np.sum(dmd * dmd))
            if denom > 0:
                b_hold = float(np.sum(dmd * (z[ev] - z[a0])) / denom)
                pred = np.full(md.size, np.nan, dtype=np.float64)
                pred[ev] = (tvt[a0] + z[a0]) + (b_hold + delta["delta"]) * dmd - z[ev]
                pred[: a0 + 1] = tvt[: a0 + 1]
                tvt_pred = [float(v) if np.isfinite(v) else None for v in pred]
    return {
        "well_id": well_id,
        "stability": stability,
        "md": md.tolist(),
        "gr": gr.tolist(),
        "tvt": tvt.tolist(),
        # h_TVT_input est NaN sur la section masquee (par construction). json.dumps ecrirait un
        # NaN nu, que JSON.parse du navigateur refuse -> on serialise en null.
        "tvt_input": [float(v) if np.isfinite(v) else None for v in tvt_input],
        "visible": visible.tolist(),
        "anchor_index": int(anchor[-1]),
        "t_tvt": t_tvt.tolist(),
        "t_gr": t_gr.tolist(),
        "sigma": sigma if np.isfinite(sigma) else None,
        "tvt_pred": tvt_pred,
        "delta": delta,
    }


def _field_gr_reference(paths: dict[str, Path]) -> tuple[float, float]:
    """Echelle GR commune au champ: mediane des medianes par puits, et MAD intra-puits typique."""
    medians, mads = [], []
    for path in paths.values():
        with np.load(path, allow_pickle=False) as archive:
            gr = np.asarray(archive["h_GR"], dtype=np.float32)
        gr = gr[np.isfinite(gr)]
        if not gr.size:
            continue
        centre = float(np.median(gr))
        medians.append(centre)
        mads.append(1.4826 * float(np.median(np.abs(gr - centre))))
    if not medians:
        return 86.8, 14.5
    return float(np.median(medians)), float(max(np.median(mads), 1e-3))


def _html(gr_ref: float, gr_mad: float) -> str:
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>TVT / GR viewer</title>
<style>
* {{ box-sizing: border-box; }} body {{ margin:0; color:#172033; background:#f8fafc; font:14px Arial,sans-serif; }}
header {{ height:60px; display:flex; align-items:center; gap:16px; padding:0 18px; background:#fff; border-bottom:1px solid #cbd5e1; }}
h1 {{ margin:0 8px 0 0; font-size:17px; font-weight:600; }} .control {{ display:flex; gap:7px; align-items:center; white-space:nowrap; }}
input,select {{ height:30px; accent-color:#2563eb; }} #search {{ width:140px; }} #well {{ width:110px; }} #mode {{ width:155px; }} input[type=range] {{ width:115px; }}
#plot {{ width:100vw; height:calc(100vh - 60px); }} #meta {{ margin-left:auto; color:#475569; font-variant-numeric:tabular-nums; }}
</style></head><body><header><h1>TVT(MD) avec GR_h brut porte par la trajectoire</h1>
<label class="control">Chercher <input id="search" placeholder="ID puits"></label>
<label class="control">Puits <select id="well"></select></label>
<label class="control">Contexte <input id="context" type="range" min="128" max="2048" step="64" value="512"><output id="contextValue">512 ft</output></label>
<label class="control">Echelle GR <select id="mode"><option value="abs">absolue (champ)</option><option value="mad">normalisee (puits)</option></select></label>
<label class="control">Amplitude GR <input id="wiggle" type="range" min="2" max="30" step="1" value="10"><output id="wiggleValue">10 ft</output></label>
<label class="control">Tendance <input id="trend" type="range" min="0" max="800" step="50" value="400"><output id="trendValue">400 ft</output></label>
<label class="control"><input id="center" type="checkbox" checked> TVT relatif a l'ancre</label>
<label class="control"><input id="overlay" type="checkbox"> GR porte par la trajectoire</label><span id="meta"></span></header>
<div id="plot"></div><script>{get_plotlyjs()}</script><script>
const q=id=>document.getElementById(id); let wells=[], current=null; const cache=new Map();
// scattergl est invisible sans WebGL (RDP / VM sans GPU) : on retombe sur le rendu SVG.
const TRACE=(()=>{{ try {{ const c=document.createElement('canvas'); return (c.getContext('webgl')||c.getContext('experimental-webgl'))?'scattergl':'scatter'; }} catch(e) {{ return 'scatter'; }} }})();
// Reference du champ, calculee sur les 773 puits d'entrainement : mediane et MAD de h_GR.
const GR_REF={gr_ref:.1f}, GR_MAD={gr_mad:.1f};
const median=v=>{{ const s=[...v].sort((a,b)=>a-b); return s[Math.floor(s.length/2)]; }};
function grStats(gr) {{ const m=median(gr); return {{med:m, mad:Math.max(1.4826*median(gr.map(v=>Math.abs(v-m))),1e-3)}}; }}
// Deport du GR, en pieds de TVT. Mode absolu : centre sur la mediane du puits (le ruban reste sur
// la trajectoire) mais mis a l'echelle par le MAD du CHAMP, sans saturation -> l'epaisseur du ruban
// est comparable d'un puits a l'autre et un puits calme reste visiblement calme. Le decalage de
// base du puits n'est pas dessine (il ejecterait le ruban), il est chiffre dans le titre.
// Mode normalise : ancien rendu, MAD du puits + saturation a 3 -> toute echelle est effacee.
function grOffsets(gr,width,mode,ref) {{
  const s=grStats(gr);
  if (mode==='mad') return gr.map(v=>width*Math.max(-3,Math.min(3,(v-ref)/s.mad)));
  return gr.map(v=>width*(v-ref)/GR_MAD);
}}
// Niveau GR de reference : mediane du GR sur les REF_WIN derniers pieds avant l'ancre. Fixe,
// independant du lissage et du contexte affiche, pour que le zero ne bouge pas sous les curseurs.
const REF_WIN=400;
function anchorGr(gr,md,ai) {{
  let i0=ai; while (i0>0 && md[ai]-md[i0-1]<=REF_WIN) i0--;
  return median(gr.slice(i0,ai+1));
}}
const extent=v=>{{ let lo=Infinity,hi=-Infinity; for(const x of v) {{ if(x<lo)lo=x; if(x>hi)hi=x; }} return [lo,hi]; }};
// Moyenne glissante O(n) sur un GR ecrete a 4 MAD (les pics ne doivent pas tirer la tendance).
function rollMean(v,k) {{
  if (k<3) return v.slice();
  const n=v.length, c=new Float64Array(n+1);
  for (let i=0;i<n;i++) c[i+1]=c[i]+v[i];
  const h=k>>1, o=new Array(n);
  for (let i=0;i<n;i++) {{ const a=Math.max(0,i-h), b=Math.min(n,i+h+1); o[i]=(c[b]-c[a])/(b-a); }}
  return o;
}}
// Tendance GR : moyenne glissante du GR ecrete. Le niveau de reference est celui de l'ancre
// (anchorGr), commun au GR brut et a la tendance, pour qu'ils partagent le meme zero.
function grTrend(gr,md,winFt) {{
  const s=grStats(gr), lo=s.med-4*s.mad, hi=s.med+4*s.mad;
  const step=Math.max((md[md.length-1]-md[0])/Math.max(md.length-1,1),1e-6);
  const k=Math.max(Math.round(winFt/step),3);
  return {{tr:rollMean(gr.map(v=>Math.max(lo,Math.min(hi,v))),k),k}};
}}
// Deport perpendiculaire a la trajectoire *telle qu'elle apparait a l'ecran* : la normale est
// calculee en pixels, pas en unites de donnees (x en milliers de ft, y en dizaines de ft).
function wiggle(md,tvt,offs) {{
  const el=q('plot'), pw=Math.max(el.clientWidth-96,50), ph=Math.max(el.clientHeight-114,50);
  const xr=extent(md), tr=extent(tvt);
  let amax=0; for(const o of offs) amax=Math.max(amax,extent(o.map(Math.abs))[1]);
  let yr=[tr[0]-amax,tr[1]+amax], curves=[];
  for (let pass=0; pass<2; pass++) {{                     // 2 passes : l'echelle y depend du deport
    const sx=pw/Math.max(xr[1]-xr[0],1e-6), sy=ph/Math.max(yr[1]-yr[0],1e-6);
    curves=offs.map(()=>({{gx:[],gy:[]}}));
    let lo=tr[0], hi=tr[1];
    for (let i=0; i<md.length; i++) {{
      const l=Math.max(0,i-1), r=Math.min(md.length-1,i+1);
      const tx=(md[r]-md[l])*sx, ty=(tvt[r]-tvt[l])*sy, n=Math.max(Math.hypot(tx,ty),1e-9);
      for (let c=0; c<offs.length; c++) {{
        const X=md[i]+offs[c][i]*sy*(-ty/n)/sx, Y=tvt[i]+offs[c][i]*sy*(tx/n)/sy;  // pixels -> donnees
        curves[c].gx.push(X); curves[c].gy.push(Y);
        if(Y<lo)lo=Y; if(Y>hi)hi=Y;
      }}
    }}
    yr=[lo,hi];
  }}
  const pad=0.04*Math.max(yr[1]-yr[0],1e-6);
  return {{curves,xr,yr:[yr[0]-pad,yr[1]+pad]}};
}}
function options(filter='') {{ const keep=wells.filter(w=>w.id.includes(filter.toLowerCase())); q('well').innerHTML=keep.map(w=>`<option value="${{w.id}}">${{w.id}}</option>`).join(''); if(keep.length) load(keep[0].id); }}
async function load(id) {{
  try {{
    current=cache.get(id);
    if(!current) {{
      q('meta').textContent='chargement '+id+'...';
      const r=await fetch('/api/well/'+id);
      if(!r.ok) throw new Error('HTTP '+r.status);
      current=await r.json(); cache.set(id,current);
    }}
    render();
  }} catch(e) {{ current=null; q('meta').textContent='echec chargement '+id+' : '+e.message; }}
}}
function render() {{ if(!current) return;
 const w=current, context=+q('context').value, width=+q('wiggle').value, mode=q('mode').value,
       centered=q('center').checked, trendWin=+q('trend').value, overlay=q('overlay').checked;
 const a=w.anchor_index, anchorMd=w.md[a], anchorTvt=w.tvt_input[a];
 const first=w.md.findIndex(v=>v>=anchorMd-context),md=w.md.slice(first),gr=w.gr.slice(first),raw=w.tvt.slice(first),vis=w.visible.slice(first),tvt=centered?raw.map(v=>v-anchorTvt):raw;
 const s=grStats(gr), ai=Math.max(0,a-first), grRef=anchorGr(gr,md,ai);
 const dgr=gr.map(v=>v-grRef);                                  // GR_h - GR_ancre
 const T=trendWin>0?grTrend(gr,md,trendWin):null;
 const dtr=T?T.tr.map(v=>v-grRef):null;
 const ids=[[],[]];vis.forEach((v,i)=>ids[v?0:1].push(i));
 const stab=(w.stability===null||w.stability===undefined)?'non audite':w.stability.toFixed(2);
 const yTitle=centered?'TVT - TVT(ancre) (ft)':'TVT (ft)';
 const tvtTrace={{x:md,y:tvt,type:TRACE,mode:'lines',name:'TVT vrai',line:{{color:'#111827',width:1.2}},hovertemplate:'TVT=%{{y:.2f}} ft<extra>TVT vrai</extra>'}};
 // Prediction du modele a un parametre (toit lineaire). delta est estime hors-echantillon.
 const predRaw=w.tvt_pred?w.tvt_pred.slice(first):null;
 const predTrace=predRaw?{{x:md,y:centered?predRaw.map(v=>v===null?null:v-anchorTvt):predRaw,
   type:TRACE,mode:'lines',name:'TVT predit (delta)',line:{{color:'#eb6834',width:1.6,dash:'dot'}},
   connectgaps:false,hovertemplate:'TVT predit=%{{y:.2f}} ft<extra>modele delta</extra>'}}:null;
 const shapes=[{{type:'line',x0:anchorMd,x1:anchorMd,y0:0,y1:1,yref:'paper',line:{{color:'#16a34a',dash:'dash',width:1.5}}}},
               {{type:'rect',x0:anchorMd,x1:md.at(-1),y0:0,y1:1,yref:'paper',fillcolor:'#e2e8f0',opacity:.55,line:{{width:0}},layer:'below'}}];
 let traces, layout, subtitle, trendInfo='';
 if (overlay) {{
   // Ancien rendu : le GR est porte par la trajectoire. Conserve pour comparaison, mais la forme
   // du ruban est imposee par la trajectoire elle-meme, elle ne prouve aucun accord GR / structure.
   const off=grOffsets(gr,width,mode,grRef);
   const offT=T?dtr.map(v=>mode==='mad'?width*Math.max(-3,Math.min(3,v/s.mad)):width*v/GR_MAD):null;
   const geom=wiggle(md,tvt,offT?[off,offT]:[off]), gx=geom.curves[0].gx, gy=geom.curves[0].gy;
   const seg=(name,color,idx)=>({{x:idx.map(i=>gx[i]),y:idx.map(i=>gy[i]),type:TRACE,mode:'lines',name,line:{{color,width:1}},opacity:T?0.45:1,customdata:idx.map(i=>[md[i],raw[i],dgr[i],off[i]]),hovertemplate:'MD=%{{customdata[0]:.1f}} ft<br>TVT=%{{customdata[1]:.2f}} ft<br>GR_h-ancre=%{{customdata[2]:+.2f}} API<br>deport=%{{customdata[3]:+.2f}} ft<extra>'+name+'</extra>'}});
   traces=[tvtTrace]; if(predTrace) traces.push(predTrace);
   traces.push(seg('GR_h - ancre (visible)','#ef4444',ids[0]),seg('GR_h - ancre (a predire)','#2563eb',ids[1]));
   if (T) traces.push({{x:geom.curves[1].gx,y:geom.curves[1].gy,type:TRACE,mode:'lines',name:`tendance ${{trendWin}} ft`,line:{{color:'#7c3aed',width:2}},customdata:md.map((v,i)=>[v,dtr[i]]),hovertemplate:'MD=%{{customdata[0]:.1f}} ft<br>tendance-ancre=%{{customdata[1]:+.2f}} API<extra>tendance GR</extra>'}});
   layout={{xaxis:{{title:'MD (ft)',range:geom.xr}},yaxis:{{title:yTitle,range:geom.yr}},hovermode:'closest'}};
   subtitle=mode==='abs'?`echelle absolue ${{width}} ft / ${{GR_MAD.toFixed(1)}} API`:'echelle normalisee par puits (sans unite)';
 }} else {{
   // Panneaux separes : le GR est en API sur son propre axe, il ne doit rien a la trajectoire.
   const seg=(name,color,idx)=>({{x:idx.map(i=>md[i]),y:idx.map(i=>dgr[i]),yaxis:'y2',type:TRACE,mode:'lines',name,line:{{color,width:1}},opacity:T?0.5:1,hovertemplate:'GR_h-ancre=%{{y:+.2f}} API<extra>'+name+'</extra>'}});
   traces=[tvtTrace]; if(predTrace) traces.push(predTrace);
   traces.push(seg('GR_h - ancre (visible)','#ef4444',ids[0]),seg('GR_h - ancre (a predire)','#2563eb',ids[1]));
   if (T) traces.push({{x:md,y:dtr,yaxis:'y2',type:TRACE,mode:'lines',name:`tendance ${{trendWin}} ft`,line:{{color:'#7c3aed',width:2}},hovertemplate:'tendance-ancre=%{{y:+.2f}} API<extra>tendance GR</extra>'}});
   shapes.push({{type:'line',xref:'x',x0:md[0],x1:md.at(-1),yref:'y2',y0:0,y1:0,line:{{color:'#64748b',dash:'dot',width:1}}}});
   // Panneau typewell : GR de reference en fonction de TVT, meme axe vertical que la trajectoire.
   // C'est lui qui donne le sens de lecture : le GR horizontal parcourt ce profil vers le haut
   // ou vers le bas selon que le puits monte ou descend dans la colonne.
   const ty=w.t_tvt.map(v=>centered?v-anchorTvt:v), tx=w.t_gr.map(v=>v-grRef);
   traces.push({{x:tx,y:ty,xaxis:'x3',yaxis:'y',type:TRACE,mode:'lines',name:'typewell',line:{{color:'#0f766e',width:1.2}},hovertemplate:'typewell %{{x:+.1f}} API @ TVT %{{y:.1f}} ft<extra></extra>'}});
   // Carte de lisibilite : precision(TVT) = sigma / |dTW_GR/dTVT|. Sur les flancs raides le GR
   // localise ; aux extrema la pente s'annule, le GR devient muet et le sens ambigu.
   if (w.sigma) {{
     const sm=Math.max(Math.round(2/Math.max((w.t_tvt.at(-1)-w.t_tvt[0])/w.t_tvt.length,1e-6)),3);
     const sg=rollMean(tx,sm), prec=new Array(sg.length);
     for (let i=0;i<sg.length;i++) {{
       const l=Math.max(0,i-2), r=Math.min(sg.length-1,i+2);
       const dt=ty[r]-ty[l];
       prec[i]=Math.abs(dt)<1e-6?1e9:w.sigma/Math.abs((sg[r]-sg[l])/dt);
     }}
     const band=(test,name,color,width)=>({{x:tx.map((v,i)=>test(prec[i])?v:null),y:ty,xaxis:'x3',yaxis:'y',
       type:TRACE,mode:'lines',name,line:{{color,width}},connectgaps:false,
       customdata:prec.map(v=>Math.min(v,999)),
       hovertemplate:'%{{customdata:.1f}} ft de precision @ TVT %{{y:.1f}}<extra>'+name+'</extra>'}});
     traces.push(band(v=>v<3,'lisible (<3 ft)','#0ca30c',3.5));
     traces.push(band(v=>v>20,'aveugle (>20 ft)','#d03b3b',3.5));
     const inRange=prec.filter((v,i)=>Math.abs(ty[i]-(centered?0:anchorTvt))<=40);
     if (inRange.length) trendInfo=` | typewell lisible <3 ft sur ${{(100*inRange.filter(v=>v<3).length/inRange.length).toFixed(0)}}% de la plage, aveugle sur ${{(100*inRange.filter(v=>v>20).length/inRange.length).toFixed(0)}}%`;
   }}
   const tvr=extent(tvt), tpad=0.06*Math.max(tvr[1]-tvr[0],1e-6), aTvt=centered?0:anchorTvt;
   shapes.push({{type:'line',xref:'x3 domain',x0:0,x1:1,yref:'y',y0:aTvt,y1:aTvt,line:{{color:'#16a34a',dash:'dash',width:1.2}}}});
   layout={{xaxis:{{title:'MD (ft)',range:[md[0],md.at(-1)],anchor:'y2',domain:[0,0.76]}},
           xaxis3:{{title:'typewell - ancre (API)',domain:[0.82,1],anchor:'y'}},
           yaxis:{{title:yTitle,domain:[0.54,1],range:[tvr[0]-tpad,tvr[1]+tpad]}},
           yaxis2:{{title:'GR_h - GR_ancre (API)',domain:[0,0.46],zeroline:false}},
           hovermode:'x unified'}};
   subtitle=`zero = niveau GR a l'ancre (${{grRef.toFixed(1)}} API, mediane sur ${{REF_WIN}} ft)`+(T?` | tendance sur ${{trendWin}} ft`:'');
 }}
 Plotly.react('plot',traces,Object.assign({{margin:{{l:72,r:24,t:70,b:60}},paper_bgcolor:'#f8fafc',plot_bgcolor:'#fff',
   title:{{text:`${{w.well_id}} | GR-state p95=${{stab}} | ancre MD=${{anchorMd.toFixed(0)}} ft<br><span style="font-size:12px;color:#475569">GR mediane=${{s.med.toFixed(1)}} API (champ ${{GR_REF.toFixed(1)}}) | MAD=${{s.mad.toFixed(1)}} API (champ ${{GR_MAD.toFixed(1)}}) | ${{subtitle}}</span>`}},
   uirevision:[w.well_id,mode,width,context,centered,trendWin,overlay].join('|'),
   legend:{{orientation:'h',y:1.10}},shapes}},layout),{{responsive:true,scrollZoom:true}});
 q('contextValue').textContent=context+' ft'; q('wiggleValue').textContent=mode==='abs'?width+' ft / MAD champ':width+' ft';
 q('trendValue').textContent=trendWin>0?trendWin+' ft':'off';
 let extra=''; if(T) {{ const e=extent(dtr.slice(ai).map(Math.abs))[1]; extra=` | ecart tendance max ${{e.toFixed(1)}} API`; }}
 const sg=w.sigma?` | sigma=${{w.sigma.toFixed(1)}} API`:'';
 let dl=''; if(w.delta) {{ const K=1000, e=(w.delta.delta-w.delta.delta_true)*K;
   dl=` | delta predit ${{(w.delta.delta*K).toFixed(2)}} vs vrai ${{(w.delta.delta_true*K).toFixed(2)}} ft/1000ft (ecart ${{e>=0?'+':''}}${{e.toFixed(2)}})`; }}
 q('meta').textContent=`${{md.length}} pts | contraste GR = ${{(s.mad/GR_MAD).toFixed(2)}}x le champ${{extra}}${{sg}}${{dl}}${{trendInfo}}`; }}
q('well').addEventListener('change',e=>load(e.target.value));q('search').addEventListener('input',e=>options(e.target.value.toLowerCase()));['context','wiggle','center','mode','trend','overlay'].forEach(id=>q(id).addEventListener('input',render));
window.addEventListener('resize',()=>render());
window.addEventListener('error',e=>{{q('meta').textContent='erreur JS: '+e.message;}});
window.addEventListener('unhandledrejection',e=>{{q('meta').textContent='erreur async: '+(e.reason&&e.reason.message||e.reason);}});
fetch('/api/wells').then(r=>r.json()).then(x=>{{wells=x;options();}}).catch(e=>{{q('meta').textContent='erreur /api/wells: '+e;}});
</script></body></html>"""


def main() -> None:
    args = parse_args()
    paths = {path.stem: path for path in args.npz_root.glob("*.npz")}
    stability = {
        str(row.well): float(row.gr_state_abs_p95)
        for row in pd.read_csv(args.stability_csv).itertuples(index=False)
    }
    deltas: dict[str, dict] = {}
    if args.delta_json.exists():
        deltas = json.loads(args.delta_json.read_text(encoding="utf-8"))
    well_list = [{"id": well_id, "stability": stability.get(well_id)} for well_id in sorted(paths)]
    gr_ref, gr_mad = _field_gr_reference(paths)
    page = _html(gr_ref, gr_mad).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                self._send(page, "text/html; charset=utf-8")
                return
            if path == "/api/wells":
                self._send(json.dumps(well_list, separators=(",", ":")).encode(), "application/json")
                return
            if path.startswith("/api/well/"):
                well_id = unquote(path.rsplit("/", 1)[-1])
                source = paths.get(well_id)
                if source is None:
                    self._send(b'{"error":"unknown well"}', "application/json", HTTPStatus.NOT_FOUND)
                    return
                try:
                    payload = _load_well(source, stability.get(well_id), deltas.get(well_id))
                    # allow_nan=False : mieux vaut un 500 explicite qu'un JSON invalide silencieux.
                    body = json.dumps(payload, separators=(",", ":"), allow_nan=False)
                    self._send(body.encode(), "application/json")
                except Exception as error:
                    self._send(json.dumps({"error": str(error)}).encode(), "application/json", HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def log_message(self, *_: object) -> None:
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"TVT/GR viewer: http://{args.host}:{args.port} | wells={len(well_list)} "
        f"| GR champ: mediane={gr_ref:.1f} API, MAD={gr_mad:.1f} API",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
