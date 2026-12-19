import torch

from models.topk_signal_cluster_selection import (
    SignalClusterConfig,
    build_signal_matching_features,
    select_signal_cluster,
)


def test_signal_cluster_selects_matching_family() -> None:
    torch.manual_seed(3)
    length = 512
    md = torch.linspace(0.0, 512.0, length)
    observed = torch.sin(md / 23.0) + 0.2 * torch.sin(md / 6.0)
    matching = [observed + 0.03 * torch.randn(length) for _ in range(4)]
    aliases = [-observed + 0.03 * torch.randn(length) for _ in range(4)]
    projected = torch.stack([*matching, *aliases])
    valid = torch.ones_like(projected, dtype=torch.bool)
    tvt = torch.stack([0.1 * md + float(index) for index in range(len(projected))])
    config = SignalClusterConfig(segment_ft=64.0, stride_ft=32.0, knn=2)
    bundle = build_signal_matching_features(observed, projected, valid, md, tvt, config)
    result = select_signal_cluster(
        bundle['multiscale_features'],
        bundle['quality_multiscale'],
        torch.linspace(1.0, 0.0, len(projected)),
        config,
    )
    assert result.selected_index < 4
    assert result.distance.shape == (8, 8)
    assert int(result.labels.max()) >= 1
