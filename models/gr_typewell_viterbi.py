"""Torch/NumPy Viterbi decoders for GR/Typewell candidate paths."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch import Tensor


Penalty = Literal["l1", "l2"]


def resolve_viterbi_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def viterbi_path_numpy(
    emissions: np.ndarray,
    candidate_tvt: np.ndarray,
    md: np.ndarray,
    *,
    transition_weight: float,
    velocity_scale: float,
    penalty: Penalty,
) -> np.ndarray:
    """Reference first-order Viterbi decoder.

    Objective:

        sum_i emission[i, k_i]
        - transition_weight * rho(((TVT_i[k_i] - TVT_{i-1}[k_{i-1}]) / dMD_i) * 100 / velocity_scale)
    """
    n, k = emissions.shape
    dp = emissions[0].astype(np.float64).copy()
    back = np.zeros((n, k), dtype=np.int64)
    for i in range(1, n):
        dmd = max(float(md[i] - md[i - 1]), 1.0)
        velocity = (candidate_tvt[i][None, :] - candidate_tvt[i - 1][:, None]) / dmd * 100.0
        scaled = np.abs(velocity) / max(float(velocity_scale), 1e-6)
        cost = scaled if penalty == "l1" else scaled * scaled
        score = dp[:, None] + emissions[i][None, :] - float(transition_weight) * cost
        back[i] = np.argmax(score, axis=0).astype(np.int64)
        dp = np.max(score, axis=0)
    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for i in range(n - 1, 0, -1):
        path[i - 1] = int(back[i, path[i]])
    return path


def viterbi_path_torch(
    emissions: Tensor | np.ndarray,
    candidate_tvt: Tensor | np.ndarray,
    md: Tensor | np.ndarray,
    *,
    transition_weight: float,
    velocity_scale: float,
    penalty: Penalty,
    device: str | torch.device = "auto",
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Torch Viterbi decoder with CUDA support and CPU fallback.

    The dynamic program still has a sequential dependency over MD, but each
    transition step computes the full K x K predecessor/successor matrix on the
    selected device.
    """
    dev = resolve_viterbi_device(device)
    emission_t = torch.as_tensor(emissions, device=dev, dtype=dtype)
    tvt_t = torch.as_tensor(candidate_tvt, device=dev, dtype=dtype)
    md_t = torch.as_tensor(md, device=dev, dtype=dtype)
    if emission_t.ndim != 2 or tvt_t.shape != emission_t.shape:
        raise ValueError("emissions and candidate_tvt must have shape [N,K]")
    if md_t.ndim != 1 or md_t.shape[0] != emission_t.shape[0]:
        raise ValueError("md must have shape [N]")
    n, k = emission_t.shape
    if n == 0 or k == 0:
        raise ValueError("emissions must be non-empty")

    dp = emission_t[0].clone()
    back = torch.zeros((n, k), dtype=torch.long, device=dev)
    scale = max(float(velocity_scale), 1e-6)
    tw = float(transition_weight)
    for i in range(1, n):
        dmd = torch.clamp(md_t[i] - md_t[i - 1], min=1.0)
        velocity = (tvt_t[i][None, :] - tvt_t[i - 1][:, None]) / dmd * 100.0
        scaled = velocity.abs() / scale
        cost = scaled if penalty == "l1" else scaled.square()
        score = dp[:, None] + emission_t[i][None, :] - tw * cost
        dp, back[i] = torch.max(score, dim=0)

    path = torch.zeros(n, dtype=torch.long, device=dev)
    path[-1] = torch.argmax(dp)
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def viterbi_path(
    emissions: np.ndarray,
    candidate_tvt: np.ndarray,
    md: np.ndarray,
    *,
    transition_weight: float,
    velocity_scale: float,
    penalty: Penalty,
    backend: Literal["numpy", "torch"] = "numpy",
    device: str | torch.device = "auto",
) -> np.ndarray:
    if backend == "numpy":
        return viterbi_path_numpy(
            emissions,
            candidate_tvt,
            md,
            transition_weight=transition_weight,
            velocity_scale=velocity_scale,
            penalty=penalty,
        )
    if backend == "torch":
        return (
            viterbi_path_torch(
                emissions,
                candidate_tvt,
                md,
                transition_weight=transition_weight,
                velocity_scale=velocity_scale,
                penalty=penalty,
                device=device,
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.int64)
        )
    raise ValueError(f"unknown Viterbi backend: {backend}")


__all__ = [
    "resolve_viterbi_device",
    "viterbi_path",
    "viterbi_path_numpy",
    "viterbi_path_torch",
]
