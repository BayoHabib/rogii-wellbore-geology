from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass
class WellBatch:
    """Entrées autorisées par le scope.

    Shapes
    ------
    md, gr_h, tvt_visible, observed_mask: [B, N]
    xyz: [B, N, 3]
    gr_type, tvt_type: [B, M]
    gr_h_features: optional [B, C, N]
    gr_type_features: optional [B, C, M]

    `tvt_true` n'appartient volontairement pas à cette structure.
    """

    md: Tensor
    xyz: Tensor
    gr_h: Tensor
    tvt_visible: Tensor
    observed_mask: Tensor
    tvt_type: Tensor
    gr_type: Tensor
    gr_h_features: Optional[Tensor] = None
    gr_type_features: Optional[Tensor] = None

    def to(self, device: torch.device | str) -> "WellBatch":
        return WellBatch(
            md=self.md.to(device),
            xyz=self.xyz.to(device),
            gr_h=self.gr_h.to(device),
            tvt_visible=self.tvt_visible.to(device),
            observed_mask=self.observed_mask.to(device),
            tvt_type=self.tvt_type.to(device),
            gr_type=self.gr_type.to(device),
            gr_h_features=None if self.gr_h_features is None else self.gr_h_features.to(device),
            gr_type_features=None if self.gr_type_features is None else self.gr_type_features.to(device),
        )

    @property
    def batch_size(self) -> int:
        return int(self.md.shape[0])

    @property
    def n_horizontal(self) -> int:
        return int(self.md.shape[1])

    @property
    def n_type(self) -> int:
        return int(self.tvt_type.shape[1])

    def anchor_indices(self) -> Tensor:
        indices = torch.arange(
            self.n_horizontal, device=self.md.device
        ).unsqueeze(0)
        masked = torch.where(
            self.observed_mask.bool(),
            indices,
            torch.full_like(indices, -1),
        )
        return masked.max(dim=1).values


def validate_scope(batch: WellBatch) -> None:
    """Valide les objets et bloque les fuites futures de TVT."""

    if batch.md.ndim != 2:
        raise ValueError("md doit avoir la forme [B, N].")
    b, n = batch.md.shape

    expected_2d = {
        "gr_h": batch.gr_h,
        "tvt_visible": batch.tvt_visible,
        "observed_mask": batch.observed_mask,
    }
    for name, value in expected_2d.items():
        if value.shape != (b, n):
            raise ValueError(f"{name} doit avoir la forme [B, N].")

    if batch.xyz.shape != (b, n, 3):
        raise ValueError("xyz doit avoir la forme [B, N, 3].")
    if batch.tvt_type.ndim != 2 or batch.gr_type.shape != batch.tvt_type.shape:
        raise ValueError("tvt_type et gr_type doivent avoir la même forme [B, M].")

    if batch.gr_h_features is not None:
        if (
            batch.gr_h_features.ndim != 3
            or batch.gr_h_features.shape[0] != b
            or batch.gr_h_features.shape[2] != n
        ):
            raise ValueError("gr_h_features doit avoir la forme [B, C, N].")
    if batch.gr_type_features is not None:
        if (
            batch.gr_type_features.ndim != 3
            or batch.gr_type_features.shape[0] != b
            or batch.gr_type_features.shape[2] != batch.tvt_type.shape[1]
        ):
            raise ValueError("gr_type_features doit avoir la forme [B, C, M].")
    if (batch.gr_h_features is None) != (batch.gr_type_features is None):
        raise ValueError("Les features GR horizontales et typewell doivent etre fournies ensemble.")
    if batch.gr_h_features is not None and batch.gr_h_features.shape[1] != batch.gr_type_features.shape[1]:
        raise ValueError("gr_h_features et gr_type_features doivent avoir le meme nombre de canaux.")

    if not torch.all(batch.md[:, 1:] > batch.md[:, :-1]):
        raise ValueError("MD doit être strictement croissant.")
    if not torch.all(batch.tvt_type[:, 1:] > batch.tvt_type[:, :-1]):
        raise ValueError("TVT typewell doit être strictement croissant.")

    mask = batch.observed_mask.bool()
    anchors = batch.anchor_indices()
    if torch.any(anchors < 0):
        raise ValueError("Chaque puits doit posséder un préfixe TVT visible.")

    positions = torch.arange(n, device=batch.md.device).unsqueeze(0)
    expected_mask = positions <= anchors.unsqueeze(1)
    if not torch.equal(mask, expected_mask):
        raise ValueError("Le masque d'observation doit être un préfixe contigu.")

    future = ~mask
    if torch.any(torch.isfinite(batch.tvt_visible[future])):
        raise ValueError(
            "tvt_visible doit être NaN après l'ancre; "
            "aucun TVT futur ne peut entrer dans le modèle."
        )
    if torch.any(~torch.isfinite(batch.tvt_visible[mask])):
        raise ValueError("Le TVT visible doit être fini sur le préfixe.")

    observed_tensors = [batch.md, batch.xyz, batch.gr_h, batch.tvt_type, batch.gr_type]
    if batch.gr_h_features is not None:
        observed_tensors += [batch.gr_h_features, batch.gr_type_features]
    if any(torch.any(~torch.isfinite(x)) for x in observed_tensors):
        raise ValueError("Les variables observées contiennent des valeurs non finies.")


def gr_feature_channels(batch: WellBatch) -> tuple[Tensor, Tensor]:
    """Retourne les canaux GR observables [B,C,L] pour horizontal et typewell."""
    if batch.gr_h_features is None:
        return batch.gr_h[:, None, :], batch.gr_type[:, None, :]
    return batch.gr_h_features, batch.gr_type_features


def filled_visible_tvt(batch: WellBatch, fill_value: float = 0.0) -> Tensor:
    """Remplit le futur uniquement après application explicite du masque."""
    mask = batch.observed_mask.bool()
    return torch.where(
        mask,
        batch.tvt_visible,
        torch.full_like(batch.tvt_visible, fill_value),
    )


def anchor_values(batch: WellBatch) -> Tensor:
    anchors = batch.anchor_indices()
    return batch.tvt_visible.gather(1, anchors[:, None]).squeeze(1)


def build_anchor_corridor(
    tvt_type: Tensor,
    md: Tensor,
    anchor_indices: Tensor,
    anchor_tvt: Tensor,
    max_abs_velocity: float,
    base_half_width: float = 0.5,
) -> Tensor:
    """Masque [B,N,M] autour du prior H0.

    Le corridor s'élargit linéairement avec la distance MD à l'ancre.
    """
    if max_abs_velocity < 0 or base_half_width < 0:
        raise ValueError("Les largeurs du corridor doivent être positives.")

    b, n = md.shape
    if tvt_type.shape[0] != b:
        raise ValueError("Batch incompatible.")
    m = tvt_type.shape[1]

    anchor_md = md.gather(1, anchor_indices[:, None]).squeeze(1)
    distance = (md - anchor_md[:, None]).clamp_min(0.0)
    half_width = base_half_width + max_abs_velocity * distance

    delta = (
        tvt_type[:, None, :]
        - anchor_tvt[:, None, None]
    ).abs()
    return delta <= half_width[:, :, None]
