from __future__ import annotations

import numpy as np
import torch

from models.gr_typewell_viterbi import viterbi_path, viterbi_path_numpy, viterbi_path_torch


def test_torch_viterbi_matches_numpy_l1_cpu() -> None:
    rng = np.random.default_rng(123)
    emissions = rng.normal(size=(24, 10)).astype(np.float32)
    candidate_tvt = np.sort(rng.normal(100.0, 15.0, size=(24, 10)).astype(np.float32), axis=1)
    md = np.cumsum(rng.uniform(5.0, 20.0, size=24)).astype(np.float32)
    ref = viterbi_path_numpy(
        emissions,
        candidate_tvt,
        md,
        transition_weight=0.5,
        velocity_scale=5.0,
        penalty="l1",
    )
    got = viterbi_path_torch(
        emissions,
        candidate_tvt,
        md,
        transition_weight=0.5,
        velocity_scale=5.0,
        penalty="l1",
        device="cpu",
    )
    np.testing.assert_array_equal(got.cpu().numpy(), ref)


def test_torch_viterbi_matches_numpy_l2_cpu() -> None:
    rng = np.random.default_rng(321)
    emissions = rng.normal(size=(16, 7)).astype(np.float32)
    candidate_tvt = rng.normal(300.0, 8.0, size=(16, 7)).astype(np.float32)
    md = np.arange(16, dtype=np.float32) * 10.0
    ref = viterbi_path_numpy(
        emissions,
        candidate_tvt,
        md,
        transition_weight=0.2,
        velocity_scale=4.0,
        penalty="l2",
    )
    got = viterbi_path(
        emissions,
        candidate_tvt,
        md,
        transition_weight=0.2,
        velocity_scale=4.0,
        penalty="l2",
        backend="torch",
        device="cpu",
    )
    np.testing.assert_array_equal(got, ref)


def test_torch_viterbi_cuda_if_available() -> None:
    if not torch.cuda.is_available():
        return
    emissions = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    candidate_tvt = np.array([[0.0, 10.0], [0.0, 10.0], [0.0, 10.0]], dtype=np.float32)
    md = np.array([0.0, 10.0, 20.0], dtype=np.float32)
    ref = viterbi_path_numpy(
        emissions,
        candidate_tvt,
        md,
        transition_weight=1.0,
        velocity_scale=10.0,
        penalty="l1",
    )
    got = viterbi_path_torch(
        emissions,
        candidate_tvt,
        md,
        transition_weight=1.0,
        velocity_scale=10.0,
        penalty="l1",
        device="cuda",
    )
    np.testing.assert_array_equal(got.cpu().numpy(), ref)
