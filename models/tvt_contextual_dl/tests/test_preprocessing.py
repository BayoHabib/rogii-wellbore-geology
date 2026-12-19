import numpy as np
import torch

from tvt_contextual.preprocessing import (
    build_single_well_batch,
    gr_context_feature_names,
    resample_typewell_uniform,
)


def test_typewell_resampling_is_uniform():
    tvt = np.array([0.0, 0.4, 1.1, 1.5, 2.2])
    gr = np.array([10.0, 15.0, 8.0, 20.0, 13.0])
    grid, values = resample_typewell_uniform(tvt, gr, step=0.2)
    assert np.allclose(np.diff(grid), 0.2, atol=1e-6)
    assert grid.shape == values.shape


def test_real_data_builder_masks_future():
    n = 12
    md = np.arange(n, dtype=float)
    batch = build_single_well_batch(
        md=md,
        x=md,
        y=np.zeros(n),
        z=1000.0 + 0.1 * md,
        gr_h=50.0 + np.sin(md),
        tvt_input=-3.0 + 0.05 * md,
        anchor_index=4,
        tvt_type=np.linspace(-10, 10, 41),
        gr_type=60.0 + np.cos(np.linspace(-10, 10, 41)),
        type_step=0.5,
    )
    assert torch.all(torch.isfinite(batch.tvt_visible[:, :5]))
    assert torch.all(torch.isnan(batch.tvt_visible[:, 5:]))


def test_real_data_builder_can_add_gr_context_features():
    n = 40
    md = np.arange(n, dtype=float) * 4.0
    amp_windows = (16.0, 32.0)
    batch = build_single_well_batch(
        md=md,
        x=md,
        y=np.zeros(n),
        z=1000.0 + 0.1 * md,
        gr_h=50.0 + np.sin(md / 8.0) + 0.2 * np.cos(md / 3.0),
        tvt_input=-3.0 + 0.02 * md,
        anchor_index=12,
        tvt_type=np.linspace(-10, 10, 81),
        gr_type=60.0 + np.cos(np.linspace(-10, 10, 81)),
        type_step=0.25,
        include_gr_context_features=True,
        amp_windows=amp_windows,
    )

    expected_channels = len(gr_context_feature_names(amp_windows))
    assert batch.gr_h_features is not None
    assert batch.gr_type_features is not None
    assert batch.gr_h_features.shape == (1, expected_channels, n)
    assert batch.gr_type_features.shape[1] == expected_channels
    assert torch.all(torch.isfinite(batch.gr_h_features))
    assert torch.all(torch.isfinite(batch.gr_type_features))
