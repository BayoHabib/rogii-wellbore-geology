from __future__ import annotations

import unittest

import numpy as np

from models.spatial_structural_kriging import VariogramModel, covariance, universal_kriging, zero_mean_kriging


class SpatialStructuralKrigingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = VariogramModel(25.0, 2.0, 1500.0, 16.0, 0.01, 0.2)

    def test_universal_drift_reproduces_plane(self) -> None:
        xy = np.asarray([[0, 0], [1000, 0], [0, 1000], [1000, 1000], [500, 300]], dtype=float)
        values = 100.0 + 0.01 * xy[:, 0] - 0.02 * xy[:, 1]
        query = np.asarray([[250, 750], [800, 200]], dtype=float)
        expected = 100.0 + 0.01 * query[:, 0] - 0.02 * query[:, 1]
        groups = np.zeros(len(xy), dtype=int)
        result = universal_kriging(xy, values, groups, query, np.zeros(len(query), int), self.model)
        np.testing.assert_allclose(result.mean, expected, atol=1.0e-7)
        self.assertTrue(np.all(result.variance >= 0.0))

    def test_low_noise_anchor_is_reproduced(self) -> None:
        xy = np.asarray([[0, 0], [1000, 0], [0, 1000], [1000, 1000], [500, 500]], dtype=float)
        values = np.asarray([5.0, 6.0, 4.0, 7.0, 20.0])
        noise = np.asarray([1.0, 1.0, 1.0, 1.0, 1.0e-10])
        groups = np.zeros(len(xy), dtype=int)
        result = universal_kriging(
            xy, values, groups, xy[-1:], np.zeros(1, int), self.model, observation_noise=noise
        )
        self.assertLess(abs(float(result.mean[0]) - values[-1]), 1.0e-5)

    def test_typewell_factor_reduces_cross_group_covariance(self) -> None:
        xy = np.asarray([[0.0, 0.0]])
        same = covariance(xy, xy, np.asarray([1]), np.asarray([1]), self.model)[0, 0]
        different = covariance(xy, xy, np.asarray([1]), np.asarray([2]), self.model)[0, 0]
        self.assertAlmostEqual(different / same, self.model.typewell_rho)

    def test_descriptor_covariance_is_sign_invariant(self) -> None:
        xy = np.asarray([[0.0, 0.0]])
        descriptor = np.asarray([[1.0, -2.0, 3.0]])
        positive = covariance(xy, xy, descriptor, descriptor, self.model)[0, 0]
        negative = covariance(xy, xy, descriptor, -descriptor, self.model)[0, 0]
        self.assertAlmostEqual(positive, negative)

    def test_zero_mean_model_reverts_to_zero_far_from_support(self) -> None:
        xy = np.asarray([[0, 0], [10, 0], [0, 10]], dtype=float)
        values = np.asarray([0.0, 5.0, -3.0])
        groups = np.zeros(len(xy), dtype=int)
        local_model = VariogramModel(0.0, 1.0, 20.0, 4.0, 0.01, 1.0)
        result = zero_mean_kriging(
            xy, values, groups, np.asarray([[10_000.0, 10_000.0]]), np.zeros(1, int), local_model
        )
        self.assertAlmostEqual(float(result.mean[0]), 0.0, places=8)

    def test_regional_kernel_suppresses_distant_anchor(self) -> None:
        xy = np.asarray([[0, 0], [10, 0], [0, 10]], dtype=float)
        values = np.asarray([10.0, 10.0, 10.0])
        groups = np.zeros(len(xy), dtype=int)
        anchors = np.repeat(np.asarray([[50_000.0, 0.0]]), len(xy), axis=0)
        query_anchor = np.asarray([[0.0, 0.0]])
        local_model = VariogramModel(0.0, 1.0, 100.0, 4.0, 0.01, 1.0)
        result = zero_mean_kriging(
            xy, values, groups, np.asarray([[1.0, 1.0]]), np.zeros(1, int), local_model,
            obs_anchor_xy=anchors, query_anchor_xy=query_anchor, regional_range_ft=10_000.0,
        )
        self.assertLess(abs(float(result.mean[0])), 0.2)


if __name__ == "__main__":
    unittest.main()
