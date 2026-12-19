from __future__ import annotations

import numpy as np

from experiments.run_synthetic_gr_typewell_denoising_alignment import DenoisingAlignmentDataset
from experiments.train_reference_calibrated_typewell_model import split_typewell_pool
from models.synthetic_typewell_scenarios import generate_scenario_bank


POPULATION = {
    "md_length_ft": {"p10": 4500.0, "p90": 7500.0},
    "tvt_range_ft": {"p10": 450.0, "p90": 900.0},
    "velocity_mean": {"p50": 0.10},
    "velocity_abs_p90": {"p10": 0.15, "p50": 0.25, "p90": 0.45},
    "velocity_abs_p99": {"p10": 0.5, "p90": 0.9},
    "correlation_length_ft": {"p10": 250.0, "p90": 600.0},
}


def test_typewell_split_is_disjoint_deterministic_and_complete():
    curves = [np.full(16, index, dtype=np.float32) for index in range(25)]
    train_a, validation_a = split_typewell_pool(curves, 0.20, 19)
    train_b, validation_b = split_typewell_pool(curves, 0.20, 19)
    train_ids = {int(curve[0]) for curve in train_a}
    validation_ids = {int(curve[0]) for curve in validation_a}
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids | validation_ids == set(range(25))
    assert [int(curve[0]) for curve in train_a] == [int(curve[0]) for curve in train_b]
    assert [int(curve[0]) for curve in validation_a] == [int(curve[0]) for curve in validation_b]


def test_training_render_changes_each_epoch_but_validation_is_fixed():
    bank = generate_scenario_bank(
        size=24,
        seed=31,
        population=POPULATION,
        knot_count=16,
        max_layers=4,
        validation_fraction=0.25,
        mcmc_fraction=0.0,
    )
    pool = [np.sin(np.linspace(0.0, 9.0 + index, 64)).astype(np.float32) for index in range(4)]
    options = dict(
        n_cases=8,
        n_md=64,
        n_tvt=64,
        visible_frac=0.10,
        seed=91,
        typewell_pool=pool,
        noise_min=0.03,
        noise_max=0.20,
        drift_max=0.20,
        gap_prob=0.10,
        event_prob=0.20,
        build_matching_image=False,
        scenario_bank=bank,
        render_step_ft=2.0,
        window_length_ft=256.0,
    )
    training = DenoisingAlignmentDataset(
        resample_each_epoch=True, scenario_split="train", **options
    )
    first = training[0]
    training.epoch = 1
    second = training[0]
    assert not np.array_equal(first["h_gr"].numpy(), second["h_gr"].numpy())
    assert not np.array_equal(first["path"].numpy(), second["path"].numpy())

    validation = DenoisingAlignmentDataset(
        resample_each_epoch=False, scenario_split="validation", **options
    )
    first_validation = validation[0]
    validation.epoch = 7
    second_validation = validation[0]
    np.testing.assert_array_equal(first_validation["h_gr"], second_validation["h_gr"])
    np.testing.assert_array_equal(first_validation["path"], second_validation["path"])
