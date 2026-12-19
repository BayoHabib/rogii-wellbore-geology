from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass
class DecodeResult:
    tvt_path: Tensor
    speed_path: Tensor
    tvt_indices: Tensor
    speed_indices: Tensor
    path_score: Tensor


class StructuredViterbiDecoder:
    """Viterbi non monotone sur l'état (TVT, vitesse).

    Le décodeur est destiné à l'inférence et aux expériences d'ablation.
    L'entraînement du matcher peut utiliser des losses locales/structurées.
    """

    def __init__(
        self,
        kinematic_weight: float = 20.0,
        acceleration_weight: float = 0.5,
        static_speed_weight: float = 0.05,
        predecessor_radius: int = 1,
    ) -> None:
        self.kinematic_weight = float(kinematic_weight)
        self.acceleration_weight = float(acceleration_weight)
        self.static_speed_weight = float(static_speed_weight)
        self.predecessor_radius = int(predecessor_radius)

    @torch.no_grad()
    def decode_one(
        self,
        scores: Tensor,
        tvt_grid: Tensor,
        speed_grid: Tensor,
        md: Tensor,
        anchor_index: int,
        anchor_tvt: float,
        initial_speed: float = 0.0,
    ) -> DecodeResult:
        if scores.ndim != 3:
            raise ValueError("scores doit être [N,M,K].")
        n, m, k_count = scores.shape
        if tvt_grid.shape != (m,) or speed_grid.shape != (k_count,):
            raise ValueError("Grilles incompatibles.")
        if not (0 <= anchor_index < n - 1):
            raise ValueError("L'ancre doit précéder au moins un point futur.")

        device = scores.device
        dtype = scores.dtype
        future = list(range(anchor_index + 1, n))
        t_count = len(future)
        neg_inf = torch.tensor(-1e30, device=device, dtype=dtype)

        back_j = torch.full(
            (t_count, m, k_count),
            -1,
            dtype=torch.long,
            device=device,
        )
        back_k = torch.full_like(back_j, -1)
        current = torch.full((m, k_count), neg_inf, device=device, dtype=dtype)

        # Premier point après l'ancre.
        i = future[0]
        dmd = float(md[i] - md[anchor_index])
        for kk in range(k_count):
            velocity = float(speed_grid[kk])
            residual = tvt_grid - (anchor_tvt + velocity * dmd)
            transition = (
                -self.kinematic_weight * residual.square()
                -self.acceleration_weight * (velocity - initial_speed) ** 2
                -self.static_speed_weight * abs(velocity)
            )
            current[:, kk] = scores[i, :, kk] + transition

        # Récurrence.
        for t in range(1, t_count):
            i = future[t]
            dmd = float(md[i] - md[i - 1])
            new = torch.full_like(current, neg_inf)

            for j in range(m):
                for kk in range(k_count):
                    velocity = float(speed_grid[kk])
                    expected_prev_tvt = float(tvt_grid[j]) - velocity * dmd
                    center = int(
                        torch.argmin(
                            (tvt_grid - expected_prev_tvt).abs()
                        )
                    )
                    lo = max(0, center - self.predecessor_radius)
                    hi = min(m, center + self.predecessor_radius + 1)

                    best_value = neg_inf
                    best_j = -1
                    best_k = -1
                    for jp in range(lo, hi):
                        kinematic_residual = (
                            float(tvt_grid[j] - tvt_grid[jp])
                            - velocity * dmd
                        )
                        for kp in range(k_count):
                            acceleration = (
                                velocity - float(speed_grid[kp])
                            )
                            value = (
                                current[jp, kp]
                                - self.kinematic_weight
                                * kinematic_residual**2
                                - self.acceleration_weight
                                * acceleration**2
                                - self.static_speed_weight
                                * abs(velocity)
                            )
                            if value > best_value:
                                best_value = value
                                best_j = jp
                                best_k = kp

                    new[j, kk] = scores[i, j, kk] + best_value
                    back_j[t, j, kk] = best_j
                    back_k[t, j, kk] = best_k
            current = new

        flat_index = int(torch.argmax(current))
        j = flat_index // k_count
        kk = flat_index % k_count
        best_score = current[j, kk]

        tvt_indices = torch.full(
            (n,), -1, dtype=torch.long, device=device
        )
        speed_indices = torch.full_like(tvt_indices, -1)

        for t in range(t_count - 1, -1, -1):
            i = future[t]
            tvt_indices[i] = j
            speed_indices[i] = kk
            if t > 0:
                j_prev = int(back_j[t, j, kk])
                k_prev = int(back_k[t, j, kk])
                if j_prev < 0 or k_prev < 0:
                    raise RuntimeError("Backtracking Viterbi incomplet.")
                j, kk = j_prev, k_prev

        anchor_j = int(torch.argmin((tvt_grid - anchor_tvt).abs()))
        tvt_indices[: anchor_index + 1] = anchor_j
        speed_indices[: anchor_index + 1] = int(
            torch.argmin((speed_grid - initial_speed).abs())
        )

        return DecodeResult(
            tvt_path=tvt_grid[tvt_indices],
            speed_path=speed_grid[speed_indices],
            tvt_indices=tvt_indices,
            speed_indices=speed_indices,
            path_score=best_score,
        )

    @torch.no_grad()
    def decode_batch(
        self,
        scores: Tensor,
        tvt_grid: Tensor,
        speed_grid: Tensor,
        md: Tensor,
        anchor_indices: Tensor,
        anchor_tvt: Tensor,
        initial_speed: Optional[Tensor] = None,
    ) -> DecodeResult:
        b = scores.shape[0]
        if initial_speed is None:
            initial_speed = torch.zeros(b, device=scores.device, dtype=scores.dtype)

        results = [
            self.decode_one(
                scores=scores[q],
                tvt_grid=tvt_grid[q],
                speed_grid=speed_grid,
                md=md[q],
                anchor_index=int(anchor_indices[q]),
                anchor_tvt=float(anchor_tvt[q]),
                initial_speed=float(initial_speed[q]),
            )
            for q in range(b)
        ]
        return DecodeResult(
            tvt_path=torch.stack([r.tvt_path for r in results]),
            speed_path=torch.stack([r.speed_path for r in results]),
            tvt_indices=torch.stack([r.tvt_indices for r in results]),
            speed_indices=torch.stack([r.speed_indices for r in results]),
            path_score=torch.stack([r.path_score for r in results]),
        )
