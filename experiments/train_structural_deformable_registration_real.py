#!/usr/bin/env python3
"""Train structural deformable registration on real ROGII wells.

The model state is S=TVT+Z.  Geometry provides an initial S reference from a
tail-rate blend, and the network learns residual dS/dMD corrections using
horizontal/typewell GR features sampled through TVT=S-Z.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.structural_deformable_registration import (  # noqa: E402
    StructuralDeformableRegistration,
    StructuralRegistrationConfig,
    StructuralRegistrationLossConfig,
    structural_registration_loss,
)
NPZ_DEFAULT = "data/npz/rogii"


@dataclass
class TrainConfig:
    data_root: str = NPZ_DEFAULT
    split: str = "train"
    out_dir: str = "outputs/structural_deformable_registration_real"
    fold: int = 0
    n_folds: int = 5
    max_wells: int = 0
    seed: int = 17
    n_h: int = 512
    n_t: int = 512
    min_visible: int = 40
    min_eval: int = 100
    tail_ft: float = 800.0
    max_visible: int = 256
    blend_ft: float = 1200.0
    blend_power: float = 1.0
    epochs: int = 40
    batch_size: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    hidden: int = 48
    embedding_dim: int = 24
    stage_hidden: int = 48
    learned_matcher: bool = False
    matcher_hidden: int = 64
    matcher_checkpoint: str = ""
    freeze_matcher: bool = False
    matcher_lr_scale: float = 0.25
    dropout: float = 0.05
    num_workers: int = 0
    device: str = "auto"
    log_every: int = 20
    plot_examples: int = 12


def rmse(e: np.ndarray) -> float:
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e * e))) if len(e) else float("nan")


def finite_tail_indices(md: np.ndarray, visible: np.ndarray, anchor_idx: int, tail_ft: float, max_visible: int) -> np.ndarray:
    idx = np.flatnonzero(visible & (np.arange(len(md)) <= anchor_idx))
    if len(idx) == 0:
        return idx
    tail = idx[md[idx] >= md[anchor_idx] - float(tail_ft)]
    if len(tail) >= max(8, min(32, max_visible // 2)):
        idx = tail
    if max_visible > 0 and len(idx) > max_visible:
        idx = idx[-max_visible:]
    return idx


def anchored_tail_dip_rate(md: np.ndarray, z: np.ndarray, tvt_input: np.ndarray, obs_idx: np.ndarray, anchor_md: float) -> float:
    if len(obs_idx) < 2:
        return 0.0
    structural_obs = tvt_input[obs_idx] + z[obs_idx]
    x = md[obs_idx] - anchor_md
    ok = np.isfinite(x) & np.isfinite(structural_obs)
    if ok.sum() < 2:
        return 0.0
    return float(np.polyfit(x[ok], structural_obs[ok], 1)[0])


def torch_array(a: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    a = np.asarray(a)
    try:
        return torch.from_numpy(a).to(dtype=dtype)
    except RuntimeError:
        return torch.tensor(a.tolist(), dtype=dtype)


def tensor_array(t: torch.Tensor) -> np.ndarray:
    try:
        return t.detach().cpu().numpy()
    except RuntimeError:
        return np.asarray(t.detach().cpu().tolist())


def robust_center_scale(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0, 1.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.std(x))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return med, scale


def fill_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_new = np.asarray(x_new, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return np.zeros(len(x_new), dtype=np.float32)
    if ok.sum() == 1:
        return np.full(len(x_new), float(y[ok][0]), dtype=np.float32)
    order = np.argsort(x[ok])
    out = np.interp(x_new, x[ok][order], y[ok][order])
    return out.astype(np.float32)


def smooth1d(y: np.ndarray, win: int = 7) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() == 0:
        return np.zeros(len(y), dtype=np.float32)
    filled = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
    win = max(1, int(win) | 1)
    if win <= 1:
        return filled.astype(np.float32)
    pad = win // 2
    kernel = np.ones(win, dtype=float) / float(win)
    return np.convolve(np.pad(filled, (pad, pad), mode="edge"), kernel, mode="valid")[: len(y)].astype(np.float32)


def resolve_npz_path(data_root: Path, row: dict) -> Path:
    raw = Path(str(row["path"]).replace("\\", "/"))
    candidates = [
        raw,
        ROOT / raw,
        data_root / raw.name,
        data_root / str(row.get("split", "train")) / raw.name,
    ]
    for p in candidates:
        if p.exists():
            return p
    return data_root / str(row.get("split", "train")) / raw.name


def list_npz_paths(data_root: Path, split: str, max_wells: int, seed: int) -> list[Path]:
    index = data_root / f"{split}_index.json"
    if index.exists():
        rows = json.loads(index.read_text(encoding="utf-8"))
        paths = [resolve_npz_path(data_root, row) for row in rows]
    else:
        paths = sorted((data_root / split).glob("*.npz"))
    paths = [p for p in paths if p.exists()]
    if max_wells and len(paths) > max_wells:
        rng = random.Random(seed)
        rng.shuffle(paths)
        paths = sorted(paths[:max_wells])
    return sorted(paths)


def build_case(path: Path, cfg: TrainConfig) -> dict | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as zf:
        well = str(zf["well_id"]) if "well_id" in zf.files else path.stem
        md = np.asarray(zf["h_MD"], dtype=float)
        z = np.asarray(zf["h_Z"], dtype=float)
        gr = smooth1d(np.asarray(zf["h_GR"], dtype=float))
        tvt = np.asarray(zf["h_TVT"], dtype=float)
        tvt_input = np.asarray(zf["h_TVT_input"], dtype=float)
        tw_tvt_raw = np.asarray(zf["t_TVT"], dtype=float)
        tw_gr_raw = smooth1d(np.asarray(zf["t_GR"], dtype=float))
    if len(tw_tvt_raw) < 50:
        return None
    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(tvt)
    if visible.sum() < cfg.min_visible or eval_mask.sum() < cfg.min_eval:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_full = np.flatnonzero(eval_mask & (np.arange(len(md)) > anchor_idx))
    if len(eval_full) < cfg.min_eval:
        return None
    obs_idx = finite_tail_indices(md, visible, anchor_idx, cfg.tail_ft, cfg.max_visible)
    if len(obs_idx) < 8:
        return None

    src_rows = np.linspace(float(eval_full[0]), float(eval_full[-1]), int(cfg.n_h), dtype=np.float32)
    row_axis = np.arange(len(md), dtype=float)
    md_s = fill_interp(src_rows, row_axis, md)
    z_s = fill_interp(src_rows, row_axis, z)
    gr_s = fill_interp(src_rows, row_axis, gr)
    tvt_s = fill_interp(src_rows, row_axis, tvt)

    anchor_md = float(md[anchor_idx])
    anchor_z = float(z[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_s = anchor_tvt + anchor_z
    rate_s = anchored_tail_dip_rate(md, z, tvt_input, obs_idx, anchor_md)
    dist = md_s - anchor_md
    hold_s = anchor_tvt + z_s
    dip_s = anchor_s + rate_s * dist
    w = np.exp(-np.power(np.maximum(dist, 0.0) / max(float(cfg.blend_ft), 1e-6), max(float(cfg.blend_power), 1e-6)))
    geometry_s = (hold_s + w * (dip_s - hold_s)).astype(np.float32)
    geometry_tvt = geometry_s - z_s

    tvt_min = float(np.nanmin(tw_tvt_raw))
    tvt_max = float(np.nanmax(tw_tvt_raw))
    tvt_type = np.linspace(tvt_min, tvt_max, int(cfg.n_t), dtype=np.float32)
    tw_gr_s = fill_interp(tvt_type, tw_tvt_raw, tw_gr_raw)

    gr_med, gr_scale = robust_center_scale(np.concatenate([gr_s, tw_gr_s]))
    h_gr_z = ((gr_s - gr_med) / gr_scale).astype(np.float32)
    t_gr_z = ((tw_gr_s - gr_med) / gr_scale).astype(np.float32)
    md_norm = (dist / 5000.0).astype(np.float32)
    geom_tvt_norm = ((geometry_tvt - anchor_tvt) / 100.0).astype(np.float32)
    tvt_norm = ((tvt_type - anchor_tvt) / 100.0).astype(np.float32)

    horizontal_x = np.stack([h_gr_z, geom_tvt_norm, md_norm]).astype(np.float32)
    typewell_x = np.stack([t_gr_z, tvt_norm, np.linspace(0.0, 1.0, int(cfg.n_t), dtype=np.float32)]).astype(np.float32)
    mask = np.isfinite(tvt_s) & np.isfinite(z_s)
    if mask.sum() < cfg.n_h * 0.95:
        return None
    return {
        "well": well,
        "horizontal_x": horizontal_x,
        "typewell_x": typewell_x,
        "horizontal_md": md_s.astype(np.float32),
        "horizontal_z": z_s.astype(np.float32),
        "tvt_type": tvt_type.astype(np.float32),
        "geometry_s": geometry_s.astype(np.float32),
        "target_tvt": tvt_s.astype(np.float32),
        "target_mask": mask.astype(np.float32),
        "hold_tvt": np.full(cfg.n_h, anchor_tvt, dtype=np.float32),
        "geometry_tvt": geometry_tvt.astype(np.float32),
    }


class StructuralRegistrationDataset(Dataset):
    def __init__(self, paths: list[Path], cfg: TrainConfig):
        self.cfg = cfg
        self.cases = []
        for path in paths:
            c = build_case(path, cfg)
            if c is not None:
                self.cases.append(c)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        c = self.cases[idx]
        return {
            "well": c["well"],
            "horizontal_x": torch_array(c["horizontal_x"]),
            "typewell_x": torch_array(c["typewell_x"]),
            "horizontal_md": torch_array(c["horizontal_md"]),
            "horizontal_z": torch_array(c["horizontal_z"]),
            "tvt_type": torch_array(c["tvt_type"]),
            "geometry_s": torch_array(c["geometry_s"]),
            "target_tvt": torch_array(c["target_tvt"]),
            "target_mask": torch_array(c["target_mask"]),
            "hold_tvt": torch_array(c["hold_tvt"]),
            "geometry_tvt": torch_array(c["geometry_tvt"]),
        }


def collate(batch: list[dict]) -> dict:
    out: dict[str, torch.Tensor | list[str]] = {"well": [b["well"] for b in batch]}
    for k in batch[0]:
        if k == "well":
            continue
        out[k] = torch.stack([b[k] for b in batch])
    return out


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def masked_rmse(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    m = mask.astype(bool) & np.isfinite(pred) & np.isfinite(true)
    return rmse(pred[m] - true[m])


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate(model: StructuralDeformableRegistration, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    rows = []
    all_errs = {k: [] for k in ["hold", "geometry", "model"]}
    for batch in loader:
        batch = to_device(batch, device)
        out = model(
            batch["horizontal_x"],
            batch["typewell_x"],
            batch["horizontal_md"],
            batch["horizontal_z"],
            batch["tvt_type"],
            batch["geometry_s"],
        )
        pred = tensor_array(out["final_tvt"])
        target = tensor_array(batch["target_tvt"])
        mask = tensor_array(batch["target_mask"])
        hold = tensor_array(batch["hold_tvt"])
        geom = tensor_array(batch["geometry_tvt"])
        for i, well in enumerate(batch["well"]):
            row = {
                "well": well,
                "rmse_hold": masked_rmse(hold[i], target[i], mask[i]),
                "rmse_geometry": masked_rmse(geom[i], target[i], mask[i]),
                "rmse_model": masked_rmse(pred[i], target[i], mask[i]),
            }
            rows.append(row)
            m = mask[i].astype(bool)
            all_errs["hold"].append((hold[i] - target[i])[m])
            all_errs["geometry"].append((geom[i] - target[i])[m])
            all_errs["model"].append((pred[i] - target[i])[m])
    global_rmse = {k: rmse(np.concatenate(v)) if v else float("nan") for k, v in all_errs.items()}
    return {"rows": rows, **{f"rmse_{k}": v for k, v in global_rmse.items()}}


def load_pretrained_matcher(model: StructuralDeformableRegistration, path: str, device: torch.device) -> dict:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"matcher checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model", checkpoint)
    selected = {
        key: value
        for key, value in state.items()
        if key.startswith("encoder.") or key.startswith("stage_matchers.")
    }
    missing, unexpected = model.load_state_dict(selected, strict=False)
    bad_unexpected = [key for key in unexpected if key.startswith("encoder.") or key.startswith("stage_matchers.")]
    if bad_unexpected:
        raise RuntimeError(f"unexpected matcher checkpoint keys: {bad_unexpected[:8]}")
    loaded = sorted(selected)
    return {
        "path": str(checkpoint_path),
        "loaded_tensors": len(loaded),
        "missing_model_tensors": len(missing),
        "best": checkpoint.get("best", {}),
    }


def freeze_matcher_modules(model: StructuralDeformableRegistration) -> None:
    for module in [model.encoder, model.stage_matchers]:
        for param in module.parameters():
            param.requires_grad_(False)


def optimizer_for(model: StructuralDeformableRegistration, cfg: TrainConfig) -> torch.optim.Optimizer:
    if cfg.learned_matcher and not cfg.freeze_matcher and cfg.matcher_lr_scale != 1.0:
        matcher_params = []
        other_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("encoder.") or name.startswith("stage_matchers."):
                matcher_params.append(param)
            else:
                other_params.append(param)
        groups = []
        if other_params:
            groups.append({"params": other_params, "lr": cfg.lr})
        if matcher_params:
            groups.append({"params": matcher_params, "lr": cfg.lr * cfg.matcher_lr_scale})
        return torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)


def train(cfg: TrainConfig) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = list_npz_paths(Path(cfg.data_root), cfg.split, cfg.max_wells, cfg.seed)
    val_paths = [p for i, p in enumerate(paths) if i % cfg.n_folds == cfg.fold]
    train_paths = [p for i, p in enumerate(paths) if i % cfg.n_folds != cfg.fold]
    train_ds = StructuralRegistrationDataset(train_paths, cfg)
    val_ds = StructuralRegistrationDataset(val_paths, cfg)
    if not train_ds or not val_ds:
        raise RuntimeError(f"empty dataset: train={len(train_ds)} val={len(val_ds)}")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    model = StructuralDeformableRegistration(
        StructuralRegistrationConfig(
            h_in=3,
            t_in=3,
            hidden=cfg.hidden,
            embedding_dim=cfg.embedding_dim,
            stage_hidden=cfg.stage_hidden,
            dropout=cfg.dropout,
            learned_matcher=cfg.learned_matcher,
            matcher_hidden=cfg.matcher_hidden,
        )
    ).to(device)
    matcher_info = None
    if cfg.matcher_checkpoint:
        if not cfg.learned_matcher:
            raise ValueError("--matcher-checkpoint requires --learned-matcher")
        matcher_info = load_pretrained_matcher(model, cfg.matcher_checkpoint, device)
        print(f"[struct_reg] loaded matcher {json.dumps(matcher_info)}", flush=True)
    if cfg.freeze_matcher:
        if not cfg.learned_matcher:
            raise ValueError("--freeze-matcher requires --learned-matcher")
        freeze_matcher_modules(model)
        print("[struct_reg] matcher frozen: encoder + stage_matchers", flush=True)
    loss_cfg = StructuralRegistrationLossConfig()
    opt = optimizer_for(model, cfg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
    best = {"rmse": float("inf"), "epoch": 0}
    history = []
    print(
        f"[struct_reg] device={device} train={len(train_ds)} val={len(val_ds)} "
        f"params={sum(p.numel() for p in model.parameters())} "
        f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}",
        flush=True,
    )
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        total = 0.0
        n_seen = 0
        for step, batch in enumerate(train_loader, 1):
            batch = to_device(batch, device)
            out = model(
                batch["horizontal_x"],
                batch["typewell_x"],
                batch["horizontal_md"],
                batch["horizontal_z"],
                batch["tvt_type"],
                batch["geometry_s"],
            )
            losses = structural_registration_loss(
                out,
                batch["target_tvt"],
                batch["horizontal_md"],
                batch["horizontal_z"],
                loss_cfg,
                target_mask=batch["target_mask"],
            )
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += float(losses["loss"].detach().cpu()) * len(batch["well"])
            n_seen += len(batch["well"])
            if step % cfg.log_every == 0:
                print(f"[struct_reg] ep={epoch:03d} step={step:04d}/{len(train_loader)} loss={total/max(n_seen,1):.4f}", flush=True)
        sched.step()
        val = evaluate(model, val_loader, device)
        rec = {
            "epoch": epoch,
            "train_loss": total / max(n_seen, 1),
            "val_rmse_hold": val["rmse_hold"],
            "val_rmse_geometry": val["rmse_geometry"],
            "val_rmse_model": val["rmse_model"],
            "sec": time.time() - t0,
        }
        history.append(rec)
        write_csv(out_dir / "history.csv", history)
        write_csv(out_dir / "val_well_metrics_latest.csv", val["rows"])
        print(
            f"[struct_reg] ep={epoch:03d} loss={rec['train_loss']:.4f} "
            f"val_model={rec['val_rmse_model']:.2f} geom={rec['val_rmse_geometry']:.2f} "
            f"hold={rec['val_rmse_hold']:.2f} sec={rec['sec']:.1f}",
            flush=True,
        )
        if rec["val_rmse_model"] < best["rmse"]:
            best = {"rmse": rec["val_rmse_model"], "epoch": epoch}
            torch.save(
                {"model": model.state_dict(), "cfg": asdict(cfg), "best": best, "matcher_info": matcher_info},
                out_dir / "best_model.pt",
            )
            write_csv(out_dir / "val_well_metrics_best.csv", val["rows"])
    (out_dir / "summary.json").write_text(json.dumps({"best": best, "n_train": len(train_ds), "n_val": len(val_ds)}, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    for field, value in asdict(TrainConfig()).items():
        name = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(name, action="store_true" if not value else "store_false", default=value)
        else:
            ap.add_argument(name, type=type(value), default=value)
    cfg = TrainConfig(**vars(ap.parse_args()))
    train(cfg)


if __name__ == "__main__":
    main()
