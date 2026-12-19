from __future__ import annotations

import unittest

import numpy as np

from experiments.run_spatial_structural_kriging_oof import (
    eligible_control_indices,
    directional_agreement,
    contribution_diagnostics,
    consensus_reliability,
    structural_control_values,
    trajectory_distance_components,
    trajectory_distance_score,
    variance_reliability,
)


class SpatialTrajectoryDistanceTests(unittest.TestCase):
    def test_post_anchor_controls_exclude_visible_history(self) -> None:
        valid = np.ones(8, dtype=bool)
        visible = np.asarray([1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
        evaluation = np.asarray([0, 0, 0, 1, 1, 0, 1, 1], dtype=bool)
        indices = eligible_control_indices(valid, visible, evaluation, "post_anchor")
        np.testing.assert_array_equal(indices, np.asarray([3, 4, 6, 7]))

    def test_all_controls_preserve_full_valid_support(self) -> None:
        valid = np.asarray([1, 0, 1, 1], dtype=bool)
        visible = np.asarray([1, 0, 0, 0], dtype=bool)
        evaluation = np.asarray([0, 0, 1, 1], dtype=bool)
        indices = eligible_control_indices(valid, visible, evaluation, "all")
        np.testing.assert_array_equal(indices, np.asarray([0, 2, 3]))

    def test_delta_tvt_removes_known_vertical_trajectory_component(self) -> None:
        tvt = np.asarray([100.0, 101.0, 99.0])
        z = np.asarray([1000.0, 1010.0, 1020.0])
        indices = np.asarray([0, 1, 2])
        values = structural_control_values(tvt, z, indices, 0, tvt.copy(), "delta_tvt")
        np.testing.assert_array_equal(values, np.asarray([0.0, 1.0, -1.0]))

    def test_variance_reliability_contracts_from_one_to_zero(self) -> None:
        reliability = variance_reliability(np.asarray([0.0, 25.0, 100.0, 200.0]), sill=100.0)
        np.testing.assert_allclose(reliability, np.asarray([1.0, 0.75, 0.0, 0.0]))

    def test_directional_agreement_reports_majority_fraction(self) -> None:
        values = np.asarray([[1.0, -1.0], [2.0, -2.0], [-1.0, -3.0], [3.0, 4.0]])
        np.testing.assert_allclose(directional_agreement(values), np.asarray([0.75, 0.75]))

    def test_contribution_diagnostics_detect_cancellation_and_dominance(self) -> None:
        contributions = np.asarray([[10.0, 9.0], [-9.0, 1.0], [1.0, 0.0]])
        diagnostics = contribution_diagnostics(contributions)
        self.assertAlmostEqual(diagnostics["contribution_cancellation_ratio"][0], 0.1)
        self.assertGreater(diagnostics["contribution_cancellation_ratio"][1], 0.99)
        self.assertGreater(diagnostics["contribution_dominance"][1], 0.89)

    def test_consensus_reliability_combines_support_and_dispersion(self) -> None:
        reliability = consensus_reliability(
            np.asarray([0.0, 50.0]), 100.0, np.asarray([0.0, 10.0]), 10.0
        )
        np.testing.assert_allclose(reliability, np.asarray([1.0, 0.5 / np.e]))

    def test_identical_trajectory_has_zero_distance(self) -> None:
        trajectory = np.asarray([[0.0, 0.0], [10.0, 0.0], [20.0, 5.0]])
        components = trajectory_distance_components(trajectory, trajectory)
        self.assertAlmostEqual(trajectory_distance_score(components, "chamfer"), 0.0)
        self.assertAlmostEqual(trajectory_distance_score(components, "composite"), 0.0)

    def test_coverage_rejects_single_crossing(self) -> None:
        target = np.column_stack([np.linspace(0.0, 1000.0, 20), np.zeros(20)])
        crossing = np.asarray([[0.0, 0.0], [0.0, 1000.0]])
        components = trajectory_distance_components(crossing, target)
        self.assertAlmostEqual(components["minimum"], 0.0)
        self.assertGreater(components["coverage"], 500.0)
        self.assertGreater(trajectory_distance_score(components, "composite"), 500.0)


if __name__ == "__main__":
    unittest.main()
