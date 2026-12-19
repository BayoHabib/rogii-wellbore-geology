#!/usr/bin/env python3
"""Attention/DeepSets-style local interpolator for anchor-relative TVT targets.

The serious mode for the current experiments is target=delta_tvt: the model
predicts the correction away from the anchor TVT from an unordered support set.
The anchor is only a coordinate reference.  There is no nearest-neighbor tree,
no fixed interpolation prior, and no hold/anchor blend.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/tvt_plus_z_attention_set_oof_codex"
    fold: int = 0
    n_folds: int = 5
    seed: int = 0
    target: str = "arel"
    row_stride: int = 16
    train_max_points: int = 120000
    k_support: int = 64
    query_buffer: int = 256
    batch_size: int = 512
    train_steps: int = 800
    val_every: int = 250
    val_max_points: int = 24000
    lr: float = 2e-4
    weight_decay: float = 1e-4
    hidden: int = 128
    dropout: float = 0.05
    heads: int = 4
    output_scale: float = 50.0
    max_val_wells: int = 80
    eval_stride: int = 8
    device: str = "auto"


def rmse(e: np.ndarray) -> float:
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e * e))) if len(e) else float("nan")


def assign_folds(wells: list[str], n_folds: int, seed: int) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    order = np.arange(len(wells))
    rng.shuffle(order)
    folds = np.empty(len(wells), dtype=int)
    folds[order] = np.arange(len(wells)) % int(n_folds)
    return {w: int(folds[i]) for i, w in enumerate(wells)}


def load_anchor_relative_points(paths: list[Path], cfg: Config, for_support: bool = True) -> pd.DataFrame:
    rows = []
    for i, p in enumerate(paths, 1):
        h = pd.read_csv(p, usecols=lambda c: c in {"MD", "X", "Y", "Z", "TVT", "TVT_input"}).sort_values("MD").reset_index(drop=True)
        if not {"MD", "X", "Y", "Z", "TVT", "TVT_input"}.issubset(h.columns):
            continue
        vis = np.isfinite(h["TVT_input"].to_numpy(float))
        if vis.sum() < 8:
            continue
        aidx = int(np.flatnonzero(vis)[-1])
        xa = float(h["X"].iloc[aidx])
        ya = float(h["Y"].iloc[aidx])
        anchor_md = float(h["MD"].iloc[aidx])
        anchor_z = float(h["Z"].iloc[aidx])
        anchor_tvt = float(h["TVT_input"].iloc[aidx])
        aa = float(anchor_tvt + anchor_z)
        stride = max(1, int(cfg.row_stride if for_support else cfg.eval_stride))
        d = h.iloc[::stride].copy()
        d["well"] = p.name.split("__", 1)[0]
        d["U"] = d["X"].to_numpy(float) - xa
        d["V"] = d["Y"].to_numpy(float) - ya
        d["R"] = np.sqrt(d["U"].to_numpy(float) ** 2 + d["V"].to_numpy(float) ** 2)
        d["MDrel"] = d["MD"].to_numpy(float) - anchor_md
        d["Zrel"] = d["Z"].to_numpy(float) - anchor_z
        d["Arel"] = d["TVT"].to_numpy(float) + d["Z"].to_numpy(float) - aa
        d["DeltaTVT"] = d["TVT"].to_numpy(float) - anchor_tvt
        d["anchor_A"] = aa
        d["anchor_tvt"] = anchor_tvt
        d["visible"] = np.isfinite(d["TVT_input"].to_numpy(float))
        d["eval_mask"] = (~d["visible"]) & np.isfinite(d["TVT"].to_numpy(float))
        ok = np.isfinite(d["U"]) & np.isfinite(d["V"]) & np.isfinite(d["Arel"])
        rows.append(
            d.loc[
                ok,
                [
                    "well",
                    "MD",
                    "X",
                    "Y",
                    "Z",
                    "TVT",
                    "TVT_input",
                    "U",
                    "V",
                    "R",
                    "MDrel",
                    "Zrel",
                    "Arel",
                    "DeltaTVT",
                    "anchor_A",
                    "anchor_tvt",
                    "visible",
                    "eval_mask",
                ],
            ]
        )
        if i % 200 == 0:
            print(f"[attn-set] loaded {i}/{len(paths)} files rows={sum(len(r) for r in rows)}", flush=True)
    if not rows:
        raise RuntimeError("no anchor-relative points loaded")
    df = pd.concat(rows, ignore_index=True)
    if for_support and cfg.train_max_points and len(df) > int(cfg.train_max_points):
        df = df.sample(n=int(cfg.train_max_points), random_state=int(cfg.seed)).reset_index(drop=True)
    return df


class SupportSampler:
    def __init__(self, support_df: pd.DataFrame, cfg: Config) -> None:
        self.df = support_df.reset_index(drop=True)
        self.xy = self.df[["U", "V"]].to_numpy(np.float32)
        target_col = "DeltaTVT" if cfg.target == "delta_tvt" else "Arel"
        self.a = self.df[target_col].to_numpy(np.float32)
        self.mdrel = self.df["MDrel"].to_numpy(np.float32)
        self.zrel = self.df["Zrel"].to_numpy(np.float32)
        self.wells = self.df["well"].to_numpy(str)
        self.k = int(cfg.k_support)
        self.all_idx = np.arange(len(self.df), dtype=np.int64)
        self.rng = np.random.default_rng(int(cfg.seed) + 202407)

    def query(self, qfeat: np.ndarray, qwell: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qxy = qfeat[:, :2].astype(np.float32)
        b = len(qxy)
        sup = np.zeros((b, self.k, 7), dtype=np.float32)
        mask = np.zeros((b, self.k), dtype=np.float32)
        support_span = np.full(b, np.nan, dtype=np.float32)
        for r in range(b):
            if qwell is None:
                pool = self.all_idx
            else:
                pool = self.all_idx[self.wells != qwell[r]]
            if len(pool) == 0:
                continue
            replace = len(pool) < self.k
            ids = self.rng.choice(pool, size=self.k, replace=replace)
            duv = self.xy[ids] - qxy[r][None, :]
            n = len(ids)
            sup[r, :n, 0] = duv[:, 0]
            sup[r, :n, 1] = duv[:, 1]
            sup[r, :n, 2] = self.a[ids]
            sup[r, :n, 3] = self.mdrel[ids]
            sup[r, :n, 4] = self.zrel[ids]
            sup[r, :n, 5] = self.mdrel[ids] - qfeat[r, 3]
            sup[r, :n, 6] = self.zrel[ids] - qfeat[r, 4]
            mask[r, :n] = 1.0
            support_span[r] = float(np.nanmedian(np.sqrt(np.sum(duv * duv, axis=1))))
        return sup, mask, support_span


class AttentionSetInterpolator(nn.Module):
    def __init__(self, hidden: int, dropout: float, heads: int, output_scale: float) -> None:
        super().__init__()
        self.output_scale = float(output_scale)
        self.query = nn.Sequential(nn.Linear(5, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.support = nn.Sequential(
            nn.Linear(10, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.attn = nn.MultiheadAttention(hidden, num_heads=int(heads), dropout=dropout, batch_first=True)
        self.post = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        self.out = nn.Sequential(
            nn.LayerNorm(hidden * 2 + 5),
            nn.Linear(hidden * 2 + 5, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    @staticmethod
    def expand_support(support: torch.Tensor) -> torch.Tensor:
        du = support[..., 0]
        dv = support[..., 1]
        a = support[..., 2]
        mdrel = support[..., 3]
        zrel = support[..., 4]
        dmdrel = support[..., 5]
        dzrel = support[..., 6]
        return torch.stack(
            [
                du / 5000.0,
                dv / 5000.0,
                a / 100.0,
                torch.sign(a),
                mdrel / 5000.0,
                zrel / 500.0,
                dmdrel / 3000.0,
                dzrel / 300.0,
                torch.sin(torch.atan2(dv, du + 1e-6)),
                torch.cos(torch.atan2(dv, du + 1e-6)),
            ],
            dim=-1,
        )

    @staticmethod
    def expand_query(query: torch.Tensor) -> torch.Tensor:
        u = query[..., 0]
        v = query[..., 1]
        r = query[..., 2]
        mdrel = query[..., 3]
        zrel = query[..., 4]
        return torch.stack([u / 5000.0, v / 5000.0, torch.log1p(r) / 9.0, mdrel / 5000.0, zrel / 500.0], dim=-1)

    def forward(self, query: torch.Tensor, support: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        qx = self.expand_query(query)
        sx = self.expand_support(support)
        q = self.query(qx).unsqueeze(1)
        s = self.support(sx)
        key_padding_mask = mask <= 0.5
        ctx, _ = self.attn(q, s, s, key_padding_mask=key_padding_mask, need_weights=False)
        ctx = self.post(ctx.squeeze(1))
        mean_pool = (s * mask[..., None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        s_masked = s.masked_fill(key_padding_mask[..., None], -1e9)
        max_pool = s_masked.max(dim=1).values
        max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))
        return self.out(torch.cat([qx, ctx, mean_pool + max_pool], dim=-1)).squeeze(-1) * self.output_scale


def train_one_fold(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.n_folds, cfg.seed)
    train_paths = [by_well[w] for w in wells if folds[w] != cfg.fold]
    val_paths = [by_well[w] for w in wells if folds[w] == cfg.fold]
    if cfg.max_val_wells:
        val_paths = val_paths[: int(cfg.max_val_wells)]
    support_df = load_anchor_relative_points(train_paths, cfg, for_support=True)
    train_df = support_df.copy()
    sampler = SupportSampler(support_df, cfg)
    model = AttentionSetInterpolator(cfg.hidden, cfg.dropout, cfg.heads, cfg.output_scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed + cfg.fold * 997)
    train_q = np.column_stack(
        [
            train_df["U"],
            train_df["V"],
            train_df["R"],
            train_df["MDrel"],
            train_df["Zrel"],
        ]
    ).astype(np.float32)
    target_col = "DeltaTVT" if cfg.target == "delta_tvt" else "Arel"
    train_y = train_df[target_col].to_numpy(np.float32)
    train_w = train_df["well"].to_numpy(str)
    losses = []
    for step in range(1, int(cfg.train_steps) + 1):
        ids = rng.integers(0, len(train_df), size=int(cfg.batch_size))
        sup, mask, _ = sampler.query(train_q[ids], train_w[ids])
        q = torch.from_numpy(train_q[ids]).to(device)
        s = torch.from_numpy(sup).to(device)
        m = torch.from_numpy(mask).to(device)
        y = torch.from_numpy(train_y[ids]).to(device)
        opt.zero_grad(set_to_none=True)
        pred = model(q, s, m)
        loss = nn.functional.smooth_l1_loss(pred, y, beta=5.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 100 == 0:
            print(f"[attn-set] fold={cfg.fold} step={step}/{cfg.train_steps} loss={np.mean(losses[-100:]):.4f}", flush=True)

    val_rows = []
    summaries = []
    model.eval()
    with torch.no_grad():
        for p in val_paths:
            df = load_anchor_relative_points([p], cfg, for_support=False)
            q = np.column_stack([df["U"], df["V"], df["R"], df["MDrel"], df["Zrel"]]).astype(np.float32)
            visible = df["visible"].to_numpy(bool)
            eval_mask = df["eval_mask"].to_numpy(bool)
            model_target_pred = np.full(len(df), np.nan, dtype=np.float32)
            support_span = np.full(len(df), np.nan, dtype=np.float32)

            q_eval = q[eval_mask]
            sup, mask, eval_support_span = sampler.query(q_eval, df.loc[eval_mask, "well"].to_numpy(str))
            preds = []
            bs = 2048
            for lo in range(0, len(q_eval), bs):
                pred = model(
                    torch.from_numpy(q_eval[lo : lo + bs]).to(device),
                    torch.from_numpy(sup[lo : lo + bs]).to(device),
                    torch.from_numpy(mask[lo : lo + bs]).to(device),
                )
                preds.append(pred.detach().cpu().numpy())
            model_target_pred[eval_mask] = np.concatenate(preds)
            support_span[eval_mask] = eval_support_span

            target_pred = np.full(len(df), np.nan, dtype=float)
            tvt_pred = np.full(len(df), np.nan, dtype=float)
            tvt_input = df["TVT_input"].to_numpy(float)
            tvt_pred[visible] = tvt_input[visible]
            if cfg.target == "delta_tvt":
                target_pred[visible] = tvt_input[visible] - df.loc[visible, "anchor_tvt"].to_numpy(float)
                target_pred[eval_mask] = model_target_pred[eval_mask]
                tvt_pred[eval_mask] = model_target_pred[eval_mask] + df.loc[eval_mask, "anchor_tvt"].to_numpy(float)
            else:
                target_pred[visible] = (
                    tvt_input[visible]
                    + df.loc[visible, "Z"].to_numpy(float)
                    - df.loc[visible, "anchor_A"].to_numpy(float)
                )
                target_pred[eval_mask] = model_target_pred[eval_mask]
                tvt_pred[eval_mask] = (
                    model_target_pred[eval_mask]
                    + df.loc[eval_mask, "anchor_A"].to_numpy(float)
                    - df.loc[eval_mask, "Z"].to_numpy(float)
                )
            tvt_hold = np.full(len(df), float(df["anchor_tvt"].iloc[0]))
            e_pred = tvt_pred[eval_mask] - df.loc[eval_mask, "TVT"].to_numpy(float)
            e_hold = tvt_hold[eval_mask] - df.loc[eval_mask, "TVT"].to_numpy(float)
            rec = df.copy()
            rec["Model_target_pred"] = model_target_pred
            rec["Target"] = rec["DeltaTVT"] if cfg.target == "delta_tvt" else rec["Arel"]
            rec["Target_pred"] = target_pred
            rec["TVT_pred"] = tvt_pred
            rec["TVT_hold"] = tvt_hold
            rec["support_span"] = support_span
            val_rows.append(rec)
            summaries.append(
                {
                    "well": str(df["well"].iloc[0]),
                    "fold": cfg.fold,
                    "n_eval": int(eval_mask.sum()),
                    "rmse_hold": rmse(e_hold),
                    "rmse_pred": rmse(e_pred),
                    "gain": rmse(e_hold) - rmse(e_pred),
                    "support_span_mean": float(np.nanmean(support_span[eval_mask])),
                    "support_span_p95": float(np.nanpercentile(support_span[eval_mask], 95)),
                }
            )
    return pd.concat(val_rows, ignore_index=True), pd.DataFrame(summaries)


def plot_examples(preds: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> None:
    if summary.empty:
        return
    chosen = pd.concat([summary.sort_values("gain", ascending=False).head(3), summary.sort_values("gain").head(3)]).drop_duplicates("well")
    for _, row in chosen.iterrows():
        g = preds[preds["well"].eq(row["well"])].sort_values("MD")
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        axes[0].plot(g["MD"], g["TVT"], color="black", label="TVT true")
        axes[0].plot(g["MD"], g["TVT_hold"], color="gray", linestyle="--", label=f"hold {row.rmse_hold:.1f}")
        axes[0].plot(g["MD"], g["TVT_pred"], color="#1f77b4", label=f"attn-set {row.rmse_pred:.1f}")
        vis = g["visible"].to_numpy(bool)
        axes[0].scatter(g.loc[vis, "MD"], g.loc[vis, "TVT_input"], s=8, color="red", label="visible")
        axes[0].set_title(f"{row.well} gain={row.gain:.2f} support_span_p95={row.support_span_p95:.1f}")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.25)
        axes[1].plot(g["MD"], g["Target"], color="black", label="target true")
        axes[1].plot(g["MD"], g["Target_pred"], color="#1f77b4", label="target pred")
        ax2 = axes[1].twinx()
        ax2.plot(g["MD"], g["support_span"], color="#d62728", alpha=0.35, label="support_span")
        axes[1].set_xlabel("MD")
        axes[1].legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        axes[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{row.well}_attention_set_prediction.png", dpi=170)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--fold", type=int, default=Config.fold)
    p.add_argument("--n-folds", type=int, default=Config.n_folds)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--target", choices=["arel", "delta_tvt"], default=Config.target)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--train-max-points", type=int, default=Config.train_max_points)
    p.add_argument("--k-support", type=int, default=Config.k_support)
    p.add_argument("--query-buffer", type=int, default=Config.query_buffer)
    p.add_argument("--batch-size", type=int, default=Config.batch_size)
    p.add_argument("--train-steps", type=int, default=Config.train_steps)
    p.add_argument("--val-every", type=int, default=Config.val_every)
    p.add_argument("--val-max-points", type=int, default=Config.val_max_points)
    p.add_argument("--lr", type=float, default=Config.lr)
    p.add_argument("--weight-decay", type=float, default=Config.weight_decay)
    p.add_argument("--hidden", type=int, default=Config.hidden)
    p.add_argument("--dropout", type=float, default=Config.dropout)
    p.add_argument("--heads", type=int, default=Config.heads)
    p.add_argument("--output-scale", type=float, default=Config.output_scale)
    p.add_argument("--max-val-wells", type=int, default=Config.max_val_wells)
    p.add_argument("--eval-stride", type=int, default=Config.eval_stride)
    p.add_argument("--device", default=Config.device)
    cfg = Config(**vars(p.parse_args()))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    preds, summary = train_one_fold(cfg)
    preds.to_csv(out_dir / "attention_set_predictions.csv", index=False)
    summary.to_csv(out_dir / "attention_set_summary.csv", index=False)
    plot_examples(preds, summary, out_dir)
    lines = [
        f"# Attention Set TVT+Z fold {cfg.fold}",
        "",
        f"wells={len(summary)}",
        f"hold_mean={summary['rmse_hold'].mean():.3f} pred_mean={summary['rmse_pred'].mean():.3f}",
        f"hold_median={summary['rmse_hold'].median():.3f} pred_median={summary['rmse_pred'].median():.3f}",
        f"win_rate={float((summary['gain'] > 0).mean()):.3f}",
        "",
        summary.sort_values("gain", ascending=False).head(10).round(3).to_string(index=False),
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[attn-set] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
