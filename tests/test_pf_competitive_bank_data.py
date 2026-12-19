import numpy as np
import torch

from models.pf_competitive_bank_data import build_well_competitive_banks
from models.segment_typewell_particle_filter import (
    SegmentParticleFilterConfig,
    interpolate_typewell_path,
    run_segment_typewell_particle_filter,
)


def test_real_bank_contains_oracle_anchor_and_pf_candidates():
    md = torch.arange(145, dtype=torch.float32) * 2.0
    z = -0.03 * md
    true_tvt = 130.0 + 0.02 * md + 0.8 * torch.sin(md / 45.0)
    tw_tvt = torch.linspace(100.0, 190.0, 901)
    tw_gr = torch.sin(tw_tvt / 3.0) + 0.3 * torch.cos(tw_tvt / 8.0)
    gr, _ = interpolate_typewell_path(true_tvt, tw_tvt, tw_gr)
    visible = md <= 48.0
    input_tvt = torch.where(visible, true_tvt, torch.nan)
    result = run_segment_typewell_particle_filter(
        md, z, gr, tw_tvt, tw_gr, input_tvt, visible,
        cfg=SegmentParticleFilterConfig(n_particles=32, segment_length_ft=64.0),
        device="cpu", generator=torch.Generator().manual_seed(4),
    )
    case = {
        "md": md.numpy(), "z": z.numpy(), "gr": gr.numpy(),
        "true_tvt": true_tvt.numpy(), "input_tvt": input_tvt.numpy(),
        "visible": visible.numpy(), "typewell_tvt": tw_tvt.numpy(),
        "typewell_gr": tw_gr.numpy(), "well_id": "synthetic",
    }
    banks = build_well_competitive_banks(case, result, candidate_count=10, points=32)
    assert banks
    bank = banks[0]
    assert bank["candidates"].shape == (10, 2, 32)
    assert int(bank["anchor_indicator"].sum()) == 1
    assert float(bank["candidate_error_ft"].min()) < 1.0e-5
    assert np.isfinite(bank["autocorrelation"].item())
