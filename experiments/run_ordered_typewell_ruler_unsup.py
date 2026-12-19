#!/usr/bin/env python3
"""Train the structured unsupervised typewell ruler."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.ordered_typewell_ruler import OrderedTypewellRuler, ordered_ruler_loss  # noqa: E402


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32); med = np.nanmedian(x); mad = np.nanmedian(np.abs(x - med)); scale = 1.4826 * mad if mad > 1e-6 else np.nanstd(x); scale = scale if np.isfinite(scale) and scale > 1e-6 else 1.0
    return np.nan_to_num((x - med) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        gr, tvt = z["t_GR"].astype(np.float32), z["t_TVT"].astype(np.float32)
    ok = np.isfinite(gr) & np.isfinite(tvt); gr, tvt = gr[ok], tvt[ok]; order = np.argsort(tvt)
    return robust_z(gr[order]), tvt[order]


def to_tensor(gr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.stack([np.nan_to_num(gr), np.isfinite(gr).astype(np.float32)])[None], dtype=torch.float32, device=device)


@torch.no_grad()
def audit(model: OrderedTypewellRuler, paths: list[Path], device: torch.device) -> list[dict]:
    model.eval(); rows=[]
    for path in paths:
        gr, tvt = load(path); out = model(to_tensor(gr, device)); p=out["zone_prob"][0].cpu().numpy(); b=out["boundary_prob"][0].cpu().numpy(); exp=(p*np.arange(p.shape[1])[None]).sum(1); labels=p.argmax(1)
        rows.append({"well":path.stem,"tvt_width":float(tvt[-1]-tvt[0]),"zones_used":int(np.unique(labels).size),"boundary_count":int((b>.5).sum()),"order_violations":int((np.diff(exp)<-1e-3).sum()),"mean_entropy":float(-(p*np.log(np.clip(p,1e-7,1))).sum(1).mean()),"mean_margin":float((np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2]).mean()),"mean_boundary_prob":float(b.mean())})
    return rows


def main(args) -> None:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")); paths=sorted(Path(args.npz_dir).glob("*.npz")); paths=paths[:args.limit_wells] if args.limit_wells else paths
    model=OrderedTypewellRuler(args.hidden,args.zones,args.dropout).to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay); out_dir=Path(args.out_dir); out_dir.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(args.seed); history=[]
    print(f"[ordered-ruler] device={device} wells={len(paths)} zones={args.zones} min_bins={args.min_bins}",flush=True)
    for epoch in range(1,args.epochs+1):
        model.train(); vals=[]
        for _ in range(args.steps_per_epoch):
            gr,_=load(paths[int(rng.integers(len(paths)))])
            if len(gr)>args.crop_len:
                lo=int(rng.integers(0,len(gr)-args.crop_len+1)); gr=gr[lo:lo+args.crop_len]
            x=to_tensor(gr,device); aug=x.clone(); aug[:,:1]=aug[:,:1]+torch.randn_like(aug[:,:1])*args.noise_std; clean=model(x); noisy=model(aug); losses=ordered_ruler_loss(clean,noisy,x,min_bins=args.min_bins); opt.zero_grad(set_to_none=True); losses["loss"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); vals.append({k:float(v.detach().cpu()) for k,v in losses.items()})
        row={"epoch":epoch,**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}}; history.append(row); print(f"[ordered-ruler] ep={epoch:03d} loss={row['loss']:.4f} recon={row['reconstruction']:.4f} order={row['order']:.4f} balance={row['balance']:.4f} entropy={row['confidence_entropy']:.4f}",flush=True)
    torch.save({"model":model.state_dict(),"args":vars(args)},out_dir/"last.pt"); rows=audit(model,paths,device); (out_dir/"metrics.json").write_text(json.dumps(history,indent=2)); (out_dir/"audit.json").write_text(json.dumps(rows,indent=2)); print(json.dumps({"median_zones_used":float(np.median([r["zones_used"] for r in rows])),"median_boundary_count":float(np.median([r["boundary_count"] for r in rows])),"median_order_violations":float(np.median([r["order_violations"] for r in rows])),"median_mean_margin":float(np.median([r["mean_margin"] for r in rows]))},indent=2),flush=True)


def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--npz-dir",default="data/npz/rogii/train"); p.add_argument("--out-dir",default="outputs/ordered_typewell_ruler_unsup_v1"); p.add_argument("--limit-wells",type=int,default=0); p.add_argument("--epochs",type=int,default=20); p.add_argument("--steps-per-epoch",type=int,default=400); p.add_argument("--crop-len",type=int,default=512); p.add_argument("--hidden",type=int,default=96); p.add_argument("--zones",type=int,default=16); p.add_argument("--min-bins",type=int,default=32); p.add_argument("--dropout",type=float,default=.05); p.add_argument("--noise-std",type=float,default=.05); p.add_argument("--lr",type=float,default=2e-4); p.add_argument("--weight-decay",type=float,default=1e-4); p.add_argument("--seed",type=int,default=42); p.add_argument("--device",default=""); return p.parse_args()


if __name__=="__main__": main(parse_args())
