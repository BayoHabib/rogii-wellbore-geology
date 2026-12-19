import torch

from models.contextual_gr_reader import (
    ContextualGRReader,
    ContextualGRReaderConfig,
    contextual_gr_reader_loss,
)
from models.geological_signal_encoder import (
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.global_pf_curve_data import collate_global_curve_banks


def test_contextual_reader_reconstructs_only_from_candidates() -> None:
    torch.manual_seed(11)
    length = 128
    candidates = 5
    md = torch.arange(length, dtype=torch.float32)
    tvt = md[None].repeat(candidates, 1)
    tvt[:, 72:] += torch.arange(candidates, dtype=torch.float32)[:, None]
    sample = {
        'horizontal': torch.randn(2, length),
        'candidates': torch.randn(candidates, 2, length),
        'mask': torch.ones(length, dtype=torch.bool),
        'candidate_mask': torch.ones(candidates, length, dtype=torch.bool),
        'candidate_tvt': tvt,
        'candidate_valid': torch.ones(candidates, dtype=torch.bool),
        'candidate_error_ft': torch.rand(candidates),
        'true_tvt': tvt[0],
        'md': md,
        'typewell_tvt': torch.linspace(-16.0, 160.0, 177),
        'typewell_gr': torch.sin(torch.linspace(-16.0, 160.0, 177) / 8.0),
    }
    batch = collate_global_curve_banks([sample])
    encoder = GeologicalSignalEncoder(GeologicalSignalEncoderConfig(
        hidden_channels=16,
        embedding_channels=16,
        context_scales_ft=(4.0, 8.0),
        sample_spacing_ft=1.0,
    ))
    model = ContextualGRReader(
        encoder, ContextualGRReaderConfig(hidden_channels=24, tcn_layers=2)
    )
    output = model(batch)
    loss, metrics = contextual_gr_reader_loss(output, batch)
    loss.backward()
    probability = output['probability']
    assert probability.shape == (1, candidates, length)
    assert output['reconstructed_gr'].shape == (1, length)
    assert output['continuous_tvt'].shape == (1, length)
    assert output['continuous_rate'].shape == (1, length)
    assert output['selected_gr'].shape == (1, length)
    assert torch.allclose(output['curve_probability'].sum(dim=1), torch.ones(1))
    assert torch.allclose(
        output['reconstructed_gr'],
        (probability * output['candidate_clean_gr']).sum(dim=1),
    )
    assert float(metrics['prediction_fraction']) > 0.0
    assert torch.isfinite(output['continuous_tvt']).all()
    assert torch.isfinite(output['candidate_clean_gr']).all()
    assert output['projection_mixture'].shape[:2] == (1, 4)
