import inspect

import pytest
import torch

from tvt_contextual.data import (
    WellBatch,
    anchor_values,
    build_anchor_corridor,
    validate_scope,
)
from tvt_contextual.model import ContextualTVTModel
from tvt_contextual.synthetic import make_synthetic_batch


def test_scope_batch_has_no_true_target_field():
    batch, tvt_true, _ = make_synthetic_batch(batch_size=1)
    validate_scope(batch)
    assert not hasattr(batch, "tvt_true")
    assert tvt_true.shape == batch.md.shape


def test_future_tvt_must_be_hidden():
    batch, _, _ = make_synthetic_batch(batch_size=1)
    corrupted = WellBatch(
        md=batch.md,
        xyz=batch.xyz,
        gr_h=batch.gr_h,
        tvt_visible=torch.nan_to_num(batch.tvt_visible, nan=4.2),
        observed_mask=batch.observed_mask,
        tvt_type=batch.tvt_type,
        gr_type=batch.gr_type,
    )
    with pytest.raises(ValueError, match="NaN après l'ancre"):
        validate_scope(corrupted)


def test_model_public_methods_do_not_accept_tvt_true():
    signature = inspect.signature(ContextualTVTModel.local_potentials)
    assert "tvt_true" not in signature.parameters
    signature = inspect.signature(ContextualTVTModel.decode)
    assert "tvt_true" not in signature.parameters


def test_anchor_corridor_contains_h0_and_expands():
    batch, _, _ = make_synthetic_batch(batch_size=1)
    anchors = batch.anchor_indices()
    a_tvt = anchor_values(batch)
    corridor = build_anchor_corridor(
        batch.tvt_type,
        batch.md,
        anchors,
        a_tvt,
        max_abs_velocity=0.25,
        base_half_width=0.25,
    )
    a = int(anchors[0])
    anchor_j = int(torch.argmin((batch.tvt_type[0] - a_tvt[0]).abs()))
    assert corridor[0, a, anchor_j]
    assert corridor[0, -1].sum() >= corridor[0, a].sum()
