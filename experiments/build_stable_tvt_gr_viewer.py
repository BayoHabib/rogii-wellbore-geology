#!/usr/bin/env python3
"""Create an offline interactive TVT trajectory / raw GR viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("outputs/stable_well_gr/stable_tvt_gr_viewer.html"))
    return parser.parse_args()


def _load_well(path: Path, stability: float) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as archive:
        md = np.asarray(archive["h_MD"], dtype=np.float64)
        gr = np.asarray(archive["h_GR"], dtype=np.float64)
        tvt = np.asarray(archive["h_TVT"], dtype=np.float64)
        tvt_input = np.asarray(archive["h_TVT_input"], dtype=np.float64)
        visible = np.asarray(archive["h_visible_mask"], dtype=bool)
        well_id = str(archive["well_id"].item())
    valid = np.isfinite(md) & np.isfinite(gr) & np.isfinite(tvt)
    anchor = np.flatnonzero(visible[valid])
    if not anchor.size:
        raise ValueError(f"{path.name} has no visible anchor")
    return {
        "well_id": well_id,
        "stability": float(stability),
        "md": md[valid].round(4).tolist(),
        "gr": gr[valid].round(4).tolist(),
        "tvt": tvt[valid].round(4).tolist(),
        "tvt_input": tvt_input[valid].round(4).tolist(),
        "visible": visible[valid].astype(bool).tolist(),
        "anchor_index": int(anchor[-1]),
    }


def main() -> None:
    args = parse_args()
    selected = pd.read_csv(args.stability_csv).sort_values("gr_state_abs_p95").head(args.count)
    wells = [_load_well(args.npz_root / f"{row.well}.npz", row.gr_state_abs_p95) for row in selected.itertuples(index=False)]
    payload = json.dumps(wells, separators=(",", ":"))
    plotly_js = get_plotlyjs()
    options = "".join(f'<option value="{index}">{well["well_id"]}</option>' for index, well in enumerate(wells))
    html = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>TVT / GR stable wells</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; font: 14px Arial, sans-serif; color: #172033; background: #f8fafc; }}
header {{ height: 58px; display: flex; align-items: center; gap: 20px; padding: 0 20px; border-bottom: 1px solid #cbd5e1; background: #fff; }}
h1 {{ margin: 0; font-size: 17px; font-weight: 600; }}
.control {{ display: flex; align-items: center; gap: 8px; white-space: nowrap; }}
select, input {{ accent-color: #2563eb; }} select {{ height: 30px; min-width: 110px; }} input[type=range] {{ width: 150px; }}
#plot {{ width: 100vw; height: calc(100vh - 58px); }}
#meta {{ margin-left: auto; color: #475569; font-variant-numeric: tabular-nums; }}
</style></head><body>
<header><h1>TVT(MD) avec GR_h brut porte par la trajectoire</h1>
<label class="control">Puits <select id="well">{options}</select></label>
<label class="control">Contexte <input id="context" type="range" min="128" max="2048" step="64" value="512"><output id="contextValue">512 ft</output></label>
<label class="control">Amplitude GR <input id="wiggle" type="range" min="2" max="30" step="1" value="10"><output id="wiggleValue">10 ft</output></label>
<label class="control"><input id="center" type="checkbox" checked> TVT relatif a l'ancre</label>
<span id="meta"></span></header><div id="plot"></div>
<script>{plotly_js}</script><script>
const wells = {payload};
const q = id => document.getElementById(id);
function robustAmplitude(values) {{
  const ordered = [...values].sort((a,b)=>a-b), median = ordered[Math.floor(ordered.length/2)];
  const deviations = values.map(v=>Math.abs(v-median)).sort((a,b)=>a-b);
  const scale = Math.max(1.4826*deviations[Math.floor(deviations.length/2)], 1e-3);
  return values.map(v=>Math.max(-3, Math.min(3, (v-median)/scale)));
}}
function render() {{
  const w = wells[+q('well').value], context = +q('context').value, width = +q('wiggle').value;
  const anchorMd = w.md[w.anchor_index], anchorTvt = w.tvt_input[w.anchor_index];
  const first = w.md.findIndex(v => v >= anchorMd-context);
  const md = w.md.slice(first), gr = w.gr.slice(first), tvtRaw = w.tvt.slice(first), visible = w.visible.slice(first);
  const tvt = q('center').checked ? tvtRaw.map(v=>v-anchorTvt) : tvtRaw;
  const amplitude = robustAmplitude(gr), gx=[], gy=[];
  for (let i=0; i<md.length; i++) {{
    const left=Math.max(0,i-1), right=Math.min(md.length-1,i+1);
    const dx=md[right]-md[left], dy=tvt[right]-tvt[left], norm=Math.max(Math.hypot(dx,dy),1e-6);
    gx.push(md[i] + width*amplitude[i]*(-dy/norm)); gy.push(tvt[i] + width*amplitude[i]*(dx/norm));
  }}
  const trace = (name,color,indices) => ({{ x:indices.map(i=>gx[i]), y:indices.map(i=>gy[i]), mode:'lines', type:'scattergl', name,
    line:{{color,width:1}}, customdata:indices.map(i=>[md[i],tvtRaw[i],gr[i]]),
    hovertemplate:'MD=%{{customdata[0]:.1f}} ft<br>TVT=%{{customdata[1]:.2f}} ft<br>GR_h=%{{customdata[2]:.2f}}<extra>'+name+'</extra>' }});
  const visibleIndices=[], predictedIndices=[]; for(let i=0;i<md.length;i++) (visible[i]?visibleIndices:predictedIndices).push(i);
  const traces=[
    {{x:md,y:tvt,mode:'lines',type:'scattergl',name:'TVT vrai',line:{{color:'#111827',width:1.2}},hovertemplate:'MD=%{{x:.1f}} ft<br>TVT=%{{y:.2f}} ft<extra>TVT vrai</extra>'}},
    trace('GR_h brut visible','#ef4444',visibleIndices), trace('GR_h brut a predire','#2563eb',predictedIndices)
  ];
  const anchorValue=q('center').checked ? 0 : anchorTvt;
  Plotly.react('plot',traces,{{margin:{{l:72,r:24,t:55,b:60}},paper_bgcolor:'#f8fafc',plot_bgcolor:'#fff',
    title:`${{w.well_id}} | GR-state p95=${{w.stability.toFixed(2)}} | ancre MD=${{anchorMd.toFixed(0)}} ft`,
    xaxis:{{title:'MD (ft)',zeroline:false}},yaxis:{{title:q('center').checked?'TVT - TVT(ancre) (ft)':'TVT (ft)',zeroline:false}},
    shapes:[{{type:'line',x0:anchorMd,x1:anchorMd,y0:0,y1:1,yref:'paper',line:{{color:'#16a34a',width:1.5,dash:'dash'}}}},
            {{type:'rect',x0:anchorMd,x1:md[md.length-1],y0:0,y1:1,yref:'paper',fillcolor:'#e2e8f0',opacity:.55,line:{{width:0}},layer:'below'}}],
    legend:{{orientation:'h',y:1.08}},hovermode:'closest'}},{{responsive:true,scrollZoom:true}});
  q('contextValue').textContent=context+' ft'; q('wiggleValue').textContent=width+' ft';
  q('meta').textContent='Survol: MD, TVT et GR_h exacts';
}}
['well','context','wiggle','center'].forEach(id=>q(id).addEventListener('input',render)); render();
</script></body></html>"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
