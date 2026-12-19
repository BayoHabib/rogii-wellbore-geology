from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def trajectory_features(md: Tensor, xyz: Tensor) -> Tensor:
    """Features [B,7,N]: direction locale, courbure et build."""
    dmd = torch.diff(md, dim=1, prepend=md[:, :1]).clamp_min(1e-6)
    dxyz = torch.diff(xyz, dim=1, prepend=xyz[:, :1, :])
    direction = dxyz / dmd[:, :, None]
    ddirection = torch.diff(
        direction, dim=1, prepend=direction[:, :1, :]
    ) / dmd[:, :, None]
    speed_norm = torch.linalg.norm(direction, dim=-1, keepdim=True)
    features = torch.cat([direction, ddirection, speed_norm], dim=-1)
    return features.transpose(1, 2)


class GeometrySignPrior(nn.Module):
    """Prior faible sur {-1,0,+1}, jamais une magnitude TVT directe."""

    def __init__(self, hidden_channels: int = 24) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(7, hidden_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_channels, 3, kernel_size=1),
        )

    def forward(self, md: Tensor, xyz: Tensor) -> Tensor:
        return self.network(trajectory_features(md, xyz)).transpose(1, 2)


class TransitionCueHead(nn.Module):
    """Têtes auxiliaires: frontière, largeur positive, confiance."""

    def __init__(
        self,
        feature_dim: int,
        minimum_width: float = 0.05,
    ) -> None:
        super().__init__()
        self.minimum_width = float(minimum_width)
        self.head = nn.Conv1d(feature_dim, 3, kernel_size=1)

    def forward(self, features: Tensor) -> dict[str, Tensor]:
        raw = self.head(features).transpose(1, 2)
        return {
            "boundary_logit": raw[..., 0],
            "transition_width": F.softplus(raw[..., 1]) + self.minimum_width,
            "confidence": torch.sigmoid(raw[..., 2]),
        }


def speed_sign_indices(speed_grid: Tensor, zero_tolerance: float = 1e-8) -> Tensor:
    """0=negative, 1=zero, 2=positive."""
    signs = torch.full_like(speed_grid, 1, dtype=torch.long)
    signs = torch.where(
        speed_grid < -zero_tolerance,
        torch.zeros_like(signs),
        signs,
    )
    signs = torch.where(
        speed_grid > zero_tolerance,
        torch.full_like(signs, 2),
        signs,
    )
    return signs


def add_geometry_sign_prior(
    scores: Tensor,
    geometry_logits: Tensor,
    speed_grid: Tensor,
    weight: float,
) -> Tensor:
    if weight == 0:
        return scores
    if scores.ndim != 4 or geometry_logits.shape[:2] != scores.shape[:2]:
        raise ValueError("Shapes incompatibles.")
    log_probs = geometry_logits.log_softmax(dim=-1)
    categories = speed_sign_indices(speed_grid)
    selected = log_probs[..., categories]  # [B,N,K]
    return scores + float(weight) * selected[:, :, None, :]


def add_transition_width_prior(
    scores: Tensor,
    cues: dict[str, Tensor],
    speed_grid: Tensor,
    detector_radius: float,
    weight: float,
) -> Tensor:
    """Pseudo-observation |v|≈2R/DeltaS, seulement aux frontières confiantes."""
    if weight == 0:
        return scores
    width = cues["transition_width"].clamp_min(1e-5)
    q_abs = (2.0 * detector_radius / width).clamp(0.0, 1.0)
    boundary_probability = torch.sigmoid(cues["boundary_logit"])
    confidence = cues["confidence"]
    cue_weight = boundary_probability * confidence
    penalty = (
        speed_grid.abs()[None, None, :].to(scores)
        - q_abs[:, :, None]
    ) ** 2
    return scores - float(weight) * cue_weight[:, :, None, None] * penalty[:, :, None, :]
