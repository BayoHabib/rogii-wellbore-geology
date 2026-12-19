import numpy as np

from models.synthetic_typewell_scenarios import (
    FAMILY_NAMES,
    _has_dominant_broad_turn,
    _is_global_semicircle_velocity,
    generate_scenario_bank,
    load_scenario_bank,
    render_scenario,
    render_scenario_window,
    save_scenario_bank,
)


POPULATION = {
    "md_length_ft": {"p10": 4500.0, "p90": 7500.0},
    "tvt_range_ft": {"p10": 450.0, "p90": 900.0},
    "velocity_mean": {"p50": 0.10},
    "velocity_abs_p90": {"p10": 0.15, "p50": 0.25, "p90": 0.45},
    "velocity_abs_p99": {"p10": 0.5, "p90": 0.9},
    "correlation_length_ft": {"p10": 250.0, "p90": 600.0},
}


def test_scenario_bank_roundtrip_and_stratified_splits(tmp_path):
    bank = generate_scenario_bank(
        size=32,
        seed=7,
        population=POPULATION,
        knot_count=16,
        max_layers=4,
        validation_fraction=0.25,
        mcmc_fraction=0.0,
    )
    path = tmp_path / "bank.npz"
    save_scenario_bank(bank, path)
    loaded = load_scenario_bank(path)

    assert len(loaded) == 32
    assert np.array_equal(loaded.seed, bank.seed)
    assert len(loaded.indices("train")) > 0
    assert len(loaded.indices("validation")) > 0
    assert set(loaded.family_id.tolist()) == set(range(len(FAMILY_NAMES)))


def test_every_scenario_family_renders_finite_continuous_training_fields():
    bank = generate_scenario_bank(
        size=32,
        seed=11,
        population=POPULATION,
        knot_count=16,
        max_layers=4,
        validation_fraction=0.25,
        mcmc_fraction=0.0,
    )
    typewell = np.sin(np.linspace(0.0, 12.0, 96)).astype(np.float32)
    family_indices = {int(family): int(np.flatnonzero(bank.family_id == family)[0]) for family in range(len(FAMILY_NAMES))}

    for family, index in family_indices.items():
        sample = render_scenario(bank, index, typewell, n_md=128, augmentation_seed=100 + family)
        assert sample["horizontal_gr"].shape == (128,)
        assert sample["clean_gr"].shape == (128,)
        assert sample["path"].shape == (128,)
        assert sample["boundary_mask"].shape == (128,)
        assert np.isfinite(sample["horizontal_gr"]).all()
        assert np.isfinite(sample["clean_gr"]).all()
        assert np.isfinite(sample["path"]).all()
        assert sample["path"].min() >= 0.0
        assert sample["path"].max() <= len(typewell) - 1
        assert np.max(np.abs(np.diff(sample["path"]))) < len(typewell)
        assert int(sample["family_id"]) == family


def test_stable_family_remains_in_a_narrow_but_oscillating_tvt_band():
    bank = generate_scenario_bank(
        size=96,
        seed=19,
        population=POPULATION,
        knot_count=48,
        max_layers=4,
        validation_fraction=0.25,
        mcmc_fraction=0.0,
    )
    stable_id = FAMILY_NAMES.index("stable")
    indices = np.flatnonzero(bank.family_id == stable_id)
    profiles = bank.velocity_knots[indices]

    assert len(profiles) > 0
    sign_changes = np.sum(np.signbit(profiles[:, 1:]) != np.signbit(profiles[:, :-1]), axis=1)
    assert np.all(sign_changes >= 2)
    for index, velocity in zip(indices, profiles):
        md = np.linspace(0.0, float(bank.md_length_ft[index]), len(velocity))
        cumulative = np.r_[0.0, np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * np.diff(md))]
        assert 1.0 < np.ptp(cumulative) < 40.0


def test_mixed_family_contains_composed_tvt_regimes():
    bank = generate_scenario_bank(
        size=192,
        seed=23,
        population=POPULATION,
        knot_count=64,
        max_layers=4,
        validation_fraction=0.25,
        mcmc_fraction=0.0,
    )
    mixed_id = FAMILY_NAMES.index("mixed")
    profiles = bank.velocity_knots[bank.family_id == mixed_id]
    sign_changes = np.sum(np.signbit(profiles[:, 1:]) != np.signbit(profiles[:, :-1]), axis=1)
    curvature = np.max(np.abs(np.diff(profiles, n=2, axis=1)), axis=1)

    assert len(profiles) > 0
    assert np.any(sign_changes > 0)
    assert np.all(curvature < 1.0)


def test_bank_rejects_well_scale_semicircle_velocity_profiles():
    bank = generate_scenario_bank(
        size=256,
        seed=29,
        population=POPULATION,
        knot_count=48,
        max_layers=5,
        validation_fraction=0.25,
        mcmc_fraction=0.25,
        mcmc_burn_in=12,
        mcmc_thin=2,
    )
    assert not any(_is_global_semicircle_velocity(profile) for profile in bank.velocity_knots)
    constrained = np.isin(
        bank.family_id,
        [FAMILY_NAMES.index("realistic"), FAMILY_NAMES.index("ambiguous"), FAMILY_NAMES.index("mixed")],
    )
    assert not any(_has_dominant_broad_turn(profile) for profile in bank.velocity_knots[constrained])


def test_layer_crossing_and_boundary_tracking_are_explicit_tvt_interactions():
    bank = generate_scenario_bank(
        size=128,
        seed=31,
        population=POPULATION,
        knot_count=32,
        max_layers=5,
        validation_fraction=0.25,
        mcmc_fraction=0.0,
    )
    typewell = np.sin(np.linspace(0.0, 15.0, 128)).astype(np.float32)

    crossing_id = FAMILY_NAMES.index("layer_crossing")
    crossing_index = int(np.flatnonzero(bank.family_id == crossing_id)[0])
    crossing = render_scenario(bank, crossing_index, typewell, n_md=192, augmentation_seed=401)
    crossing_boundaries = bank.layer_boundaries[crossing_index, : bank.layer_count[crossing_index] - 1] * (len(typewell) - 1)
    crosses = [
        np.any(crossing["path"] < boundary) and np.any(crossing["path"] > boundary)
        for boundary in crossing_boundaries
    ]
    assert any(crosses)
    assert crossing["boundary_mask"].sum() > 0

    boundary_id = FAMILY_NAMES.index("boundary")
    boundary_index = int(np.flatnonzero(bank.family_id == boundary_id)[0])
    tracking = render_scenario(bank, boundary_index, typewell, n_md=192, augmentation_seed=402)
    tracking_boundaries = bank.layer_boundaries[boundary_index, : bank.layer_count[boundary_index] - 1] * (len(typewell) - 1)
    distance = np.min(np.abs(tracking["path"][:, None] - tracking_boundaries[None, :]), axis=1)
    assert np.mean(distance <= 0.03 * (len(typewell) - 1)) > 0.45

    exit_return_id = FAMILY_NAMES.index("layer_exit_return")
    exit_return_indices = np.flatnonzero(bank.family_id == exit_return_id)
    assert len(exit_return_indices) > 0
    for offset, exit_return_index in enumerate(exit_return_indices):
        exit_return = render_scenario(
            bank,
            int(exit_return_index),
            typewell,
            n_md=192,
            augmentation_seed=403 + offset,
        )
        exit_boundaries = bank.layer_boundaries[
            exit_return_index, : bank.layer_count[exit_return_index] - 1
        ] * (len(typewell) - 1)
        valid_excursions = []
        crossed_boundaries = []
        for boundary in exit_boundaries:
            signed = exit_return["path"] - boundary
            crossed_boundaries.append(np.min(signed) < -0.5 and np.max(signed) > 0.5)
            valid_excursions.append(
                np.sign(signed[0]) == np.sign(signed[-1])
                and np.any(np.sign(signed) == -np.sign(signed[0]))
            )
        assert sum(crossed_boundaries) == 1
        assert sum(valid_excursions) == 1


def test_every_family_retains_short_scale_tvt_variability():
    bank = generate_scenario_bank(
        size=128,
        seed=43,
        population=POPULATION,
        knot_count=32,
        max_layers=5,
        validation_fraction=0.25,
        mcmc_fraction=0.0,
    )
    typewell = np.sin(np.linspace(0.0, 15.0, 128)).astype(np.float32)
    represented = set()
    for index in range(len(bank)):
        rendered = render_scenario(bank, index, typewell, n_md=256, augmentation_seed=700 + index)
        path = rendered["path"].astype(np.float64)
        smooth = np.convolve(np.pad(path, 7, mode="reflect"), np.ones(15) / 15.0, mode="valid")
        local_residual = path[10:-10] - smooth[10:-10]
        assert np.std(local_residual) > 0.005
        represented.add(FAMILY_NAMES[int(bank.family_id[index])])
    assert represented == set(FAMILY_NAMES)


def test_rendered_paths_do_not_reflect_or_touch_typewell_support_edges():
    bank = generate_scenario_bank(
        size=96,
        seed=37,
        population=POPULATION,
        knot_count=32,
        max_layers=5,
        validation_fraction=0.25,
        mcmc_fraction=0.0,
    )
    typewell = np.cos(np.linspace(0.0, 13.0, 128)).astype(np.float32)
    for index in range(len(bank)):
        sample = render_scenario(bank, index, typewell, n_md=192, augmentation_seed=500 + index)
        assert sample["path"].min() >= 1.0
        assert sample["path"].max() <= len(typewell) - 2.0
        assert np.max(np.abs(np.diff(sample["path"]))) < 0.20 * len(typewell)


def test_high_resolution_window_preserves_physical_sampling_and_events():
    bank = generate_scenario_bank(
        size=96,
        seed=53,
        population=POPULATION,
        knot_count=32,
        max_layers=5,
        validation_fraction=0.25,
        mcmc_fraction=0.0,
    )
    typewell = np.sin(np.linspace(0.0, 18.0, 192)).astype(np.float32)
    crossing_id = FAMILY_NAMES.index("layer_crossing")
    index = int(np.flatnonzero(bank.family_id == crossing_id)[0])
    sample = render_scenario_window(
        bank,
        index,
        typewell,
        n_md=384,
        augmentation_seed=811,
        render_step_ft=1.0,
        window_length_ft=768.0,
    )
    assert sample["horizontal_gr"].shape == (384,)
    assert sample["path"].shape == (384,)
    assert 1.95 <= float(sample["md_step_ft"]) <= 2.05
    assert float(sample["render_step_ft"]) <= 1.01
    assert sample["boundary_mask"].sum() > 0
    assert np.isfinite(sample["horizontal_gr"]).all()
    assert np.isfinite(sample["clean_gr"]).all()
