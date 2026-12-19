import torch
import torch.nn.functional as F

from models.hiformer_typewell_reader import (
    HiFormerTypewellReader,
    HiFormerTypewellReaderConfig,
    attention_expected_index,
    bin_argmax_to_index,
    bin_to_index_distribution,
    index_to_bin,
)
from models.geological_feature_pyramid import (
    CrossScaleMatcher,
    DeformationAwareTopKRefiner,
    DeformationConfig,
    FixedGeologicalFrontEnd,
    GeologicalAuxiliaryHeads,
    GeologicalFeaturePyramid,
    GeologicalWorkupHead,
    LocalRateConfig,
    LocalRateHead,
    OrderedContextConfig,
    OrderedContextMatcher,
    PyramidConfig,
    SignedRateWindowMatcher,
    SyntheticConfig,
    TopKCrossAttentionDecoder,
    auxiliary_loss,
    candidate_class_targets,
    candidate_coverage,
    canonical_rate_bank_test,
    generate_synthetic_batch,
    linear_sample_sequence,
    local_path_rate,
    local_signed_rate,
    nearest_type_indices,
    nearest_rate_index,
    ordered_context_descriptor,
    prediction_metrics,
    rate_metrics,
    raw_ncc_logits,
    raw_pointwise_logits,
    retrieval_metrics,
    sample_alignment_positions,
)


def test_synthetic_generator_has_valid_geometry_and_shapes():
    torch.manual_seed(7)
    cfg = SyntheticConfig(type_length=96, horizontal_length=48, batch_size=4)
    batch = generate_synthetic_batch(cfg)

    assert batch["typewell_gr"].shape == (4, 1, 96)
    assert batch["horizontal_gr"].shape == (4, 1, 48)
    assert batch["path_index"].shape == (4, 48)
    assert batch["geometry_index"].shape == (4, 48)
    assert torch.isfinite(batch["typewell_gr"]).all()
    assert torch.isfinite(batch["horizontal_gr"]).all()
    assert batch["path_index"].min() >= 0
    assert batch["path_index"].max() < 96
    assert batch["geometry_index"].min() >= 0
    assert batch["geometry_index"].max() < 96


def test_fixed_frontend_primitives_and_targets_are_interpretable():
    torch.manual_seed(11)
    batch = generate_synthetic_batch(SyntheticConfig(type_length=128, horizontal_length=64, batch_size=3))
    front_end = FixedGeologicalFrontEnd()

    primitives = front_end(batch["typewell_gr"])
    targets = front_end.targets(batch["typewell_gr"])

    assert primitives.shape == (3, 10, 128)
    assert set(targets) == {"grad", "curvature", "smooth_medium", "smooth_broad", "variance", "boundary"}
    for value in targets.values():
        assert torch.isfinite(value).all()
    boundary_rate = targets["boundary"].mean().item()
    assert 0.10 <= boundary_rate <= 0.25
    assert targets["variance"].min().item() > -1.0e-4


def test_pyramid_auxiliary_heads_and_matcher_backward():
    torch.manual_seed(17)
    syn = SyntheticConfig(type_length=96, horizontal_length=48, batch_size=2)
    cfg = PyramidConfig(hidden=16, scale_dim=8, fused_dim=16)
    batch = generate_synthetic_batch(syn)
    pyramid = GeologicalFeaturePyramid(cfg)
    heads = GeologicalAuxiliaryHeads(cfg)
    matcher = CrossScaleMatcher(cfg)

    h_features = pyramid(batch["horizontal_gr"], batch["horizontal_geometry"], domain="horizontal")
    t_features = pyramid(batch["typewell_gr"], batch["type_axis"], domain="typewell")

    assert h_features["local"].shape == (2, 48, 8)
    assert h_features["motif"].shape == (2, 48, 8)
    assert h_features["context"].shape == (2, 48, 8)
    assert h_features["fused"].shape == (2, 48, 16)
    assert t_features["fused"].shape == (2, 96, 16)

    h_targets = pyramid.front_end.targets(batch["horizontal_clean"])
    aux_predictions = heads(h_features)
    aux_total, aux_parts = auxiliary_loss(aux_predictions, h_targets)
    assert torch.isfinite(aux_total)
    assert all(torch.isfinite(v) for v in aux_parts.values())

    h_indices = sample_alignment_positions(2, 48, points=12, device=torch.device("cpu"))
    target_indices = nearest_type_indices(batch["path_index"], h_indices)
    logits = matcher.similarity(h_features, t_features, h_indices=h_indices)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_indices.reshape(-1))
    loss = ce + 0.1 * aux_total
    loss.backward()

    assert torch.isfinite(logits).all()
    assert pyramid.horizontal_stem.weight.grad is not None
    assert pyramid.typewell_stem.weight.grad is not None
    assert matcher.logits.grad is not None
    weights = matcher.scale_weights()
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1.0e-6)


def test_raw_baselines_and_retrieval_metrics_are_well_defined():
    torch.manual_seed(23)
    batch = generate_synthetic_batch(SyntheticConfig(type_length=96, horizontal_length=48, batch_size=2))
    h_indices = sample_alignment_positions(2, 48, points=10, device=torch.device("cpu"))
    target_indices = nearest_type_indices(batch["path_index"], h_indices)

    point_logits = raw_pointwise_logits(batch["horizontal_gr"], batch["typewell_gr"], h_indices)
    ncc_logits = raw_ncc_logits(batch["horizontal_gr"], batch["typewell_gr"], h_indices, window=11)

    for logits in (point_logits, ncc_logits):
        assert logits.shape == (2, 10, 96)
        assert torch.isfinite(logits).all()
        metrics = retrieval_metrics(logits, target_indices)
        assert set(metrics) == {
            "recall@1",
            "recall@5",
            "recall@10",
            "median_abs_error_bins",
            "mean_abs_error_bins",
        }
        assert 0.0 <= metrics["recall@1"] <= 1.0
        assert metrics["mean_abs_error_bins"] >= 0.0


def test_topk_decoder_force_target_and_targets():
    torch.manual_seed(31)
    cfg = PyramidConfig(hidden=16, scale_dim=8, fused_dim=16)
    decoder = TopKCrossAttentionDecoder(fused_dim=16, num_heads=4, top_k=6)
    horizontal_fused = torch.randn(2, 20, 16)
    typewell_fused = torch.randn(2, 40, 16)
    coarse_logits = torch.randn(2, 5, 40)
    h_indices = torch.tensor([[2, 5, 8, 11, 15], [1, 4, 7, 10, 13]])
    target_indices = torch.tensor([[3, 9, 12, 21, 34], [2, 8, 14, 20, 31]])

    scores, candidates = decoder(
        horizontal_fused,
        typewell_fused,
        coarse_logits,
        h_indices,
        target_indices=target_indices,
        force_target=True,
    )
    target_class, present = candidate_class_targets(candidates, target_indices)

    assert scores.shape == candidates.shape == (2, 5, 6)
    assert present.all()
    assert target_class.min() >= 0
    assert target_class.max() < 6
    loss = F.cross_entropy(scores.reshape(-1, scores.shape[-1]), target_class.reshape(-1))
    loss.backward()
    assert decoder.query.weight.grad is not None


def test_ordered_context_descriptor_keeps_left_and_right_separate():
    seq = torch.arange(5, dtype=torch.float32).view(1, 5, 1)
    desc = ordered_context_descriptor(seq, radius=1)

    assert desc.shape == (1, 5, 5)
    # Position 2 has left=1, center=2, right=3.
    assert torch.allclose(desc[0, 2], torch.tensor([1.0, 2.0, 3.0, 1.0, 1.0]))
    # Reversing the sequence changes ordered context, so the descriptor is not
    # a symmetric bag of neighboring samples.
    rev_desc = ordered_context_descriptor(torch.flip(seq, dims=[1]), radius=1)
    assert not torch.allclose(desc, torch.flip(rev_desc, dims=[1]))


def test_ordered_context_matcher_and_deformation_refiner_shapes():
    torch.manual_seed(41)
    syn = SyntheticConfig(type_length=96, horizontal_length=48, batch_size=2)
    cfg = PyramidConfig(hidden=16, scale_dim=8, fused_dim=16)
    batch = generate_synthetic_batch(syn)
    pyramid = GeologicalFeaturePyramid(cfg)
    h_features = pyramid(batch["horizontal_gr"], batch["horizontal_geometry"], domain="horizontal")
    t_features = pyramid(batch["typewell_gr"], batch["type_axis"], domain="typewell")
    h_indices = sample_alignment_positions(2, 48, points=10, device=torch.device("cpu"))
    target_indices = nearest_type_indices(batch["path_index"], h_indices)

    ordered = OrderedContextMatcher(
        OrderedContextConfig(radii=(1, 2), feature_levels=("local", "motif"), orientation_invariant=True)
    )
    ordered_logits = ordered.similarity(h_features, t_features, h_indices)
    assert ordered_logits.shape == (2, 10, 96)
    assert torch.isfinite(ordered_logits).all()

    refiner = DeformationAwareTopKRefiner(
        DeformationConfig(scales=(-1.0, -0.5, 0.5, 1.0), radius=2, top_k=7, feature_levels=("motif",))
    )
    refined = refiner.refine(
        ordered_logits,
        h_features,
        t_features,
        h_indices,
        deformation_weight=0.5,
    )
    assert refined["candidate_indices"].shape == (2, 10, 7)
    assert refined["scale_scores"].shape == (2, 10, 7, 4)
    assert refined["selected_index"].shape == (2, 10)
    assert refined["selected_scale"].shape == (2, 10)
    assert 0.0 <= candidate_coverage(refined["candidate_indices"], target_indices) <= 1.0


def test_linear_sampling_rate_and_prediction_metrics():
    seq = torch.arange(6, dtype=torch.float32).view(1, 6, 1)
    positions = torch.tensor([[0.0, 1.5, 4.25]])
    sampled = linear_sample_sequence(seq, positions)
    assert sampled.shape == (1, 3, 1)
    assert torch.allclose(sampled[0, :, 0], torch.tensor([0.0, 1.5, 4.25]))

    path = torch.tensor([[0.0, 1.0, 3.0, 6.0, 10.0, 15.0]])
    h_idx = torch.tensor([[1, 2, 3, 4]])
    rate = local_path_rate(path, h_idx, radius=1)
    assert torch.allclose(rate, torch.tensor([[1.5, 2.5, 3.5, 4.5]]))

    metrics = prediction_metrics(torch.tensor([[1, 5, 9]]), torch.tensor([[1, 2, 20]]))
    assert abs(metrics["exact"] - 1.0 / 3.0) < 1.0e-6
    assert abs(metrics["within_5_bins"] - 2.0 / 3.0) < 1.0e-6
    assert metrics["mean_abs_error_bins"] >= 0.0


def test_local_rate_head_and_signed_rate_matcher():
    torch.manual_seed(53)
    syn = SyntheticConfig(type_length=96, horizontal_length=48, batch_size=2)
    cfg = PyramidConfig(hidden=16, scale_dim=8, fused_dim=16)
    rate_cfg = LocalRateConfig(
        rates=(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0),
        radius=2,
        feature_levels=("local", "motif"),
    )
    batch = generate_synthetic_batch(syn)
    pyramid = GeologicalFeaturePyramid(cfg)
    h_features = pyramid(batch["horizontal_gr"], batch["horizontal_geometry"], domain="horizontal")
    t_features = pyramid(batch["typewell_gr"], batch["type_axis"], domain="typewell")
    h_indices = sample_alignment_positions(2, 48, points=10, device=torch.device("cpu"))
    target_indices = nearest_type_indices(batch["path_index"], h_indices)
    true_rate = local_signed_rate(batch["path_index"], h_indices, radius=2)
    geometry_rate = local_signed_rate(batch["geometry_index"], h_indices, radius=2)

    head = LocalRateHead(fused_dim=16, cfg=rate_cfg)
    pred_rate, sigma, residual = head(h_features["fused"], h_indices, geometry_rate)
    assert pred_rate.shape == sigma.shape == residual.shape == (2, 10)
    assert torch.all(sigma >= rate_cfg.min_predicted_sigma)
    assert torch.all(sigma <= rate_cfg.max_predicted_sigma)
    assert torch.allclose(residual, torch.zeros_like(residual), atol=1.0e-6)

    matcher = SignedRateWindowMatcher(rate_cfg)
    volume = matcher.score_volume(h_features, t_features, h_indices)
    assert volume.shape == (2, 10, 96, len(rate_cfg.rates))
    assert torch.isfinite(volume).all()
    logits, best_rate = matcher.aggregate(volume, predicted_rate=pred_rate, predicted_sigma=sigma)
    assert logits.shape == (2, 10, 96)
    assert best_rate.shape == (2, 10, 96)
    target_rate, target_scores = matcher.rate_at_targets(volume, target_indices)
    assert target_rate.shape == (2, 10)
    assert target_scores.shape == (2, 10, len(rate_cfg.rates))

    idx = nearest_rate_index(true_rate, rate_cfg.rates)
    assert idx.shape == (2, 10)
    metrics = rate_metrics(pred_rate, true_rate)
    assert set(metrics) == {"mae_rate", "median_abs_rate_error", "direction_accuracy", "within_0.5", "within_1.0"}


def test_canonical_rate_bank_recovery():
    result = canonical_rate_bank_test(device="cpu")
    assert result["passed"] == 1.0


def test_geological_workup_head_outputs_auditable_intermediate_maps():
    torch.manual_seed(67)
    syn = SyntheticConfig(type_length=80, horizontal_length=40, batch_size=2)
    cfg = PyramidConfig(hidden=16, scale_dim=8, fused_dim=16)
    batch = generate_synthetic_batch(syn)
    pyramid = GeologicalFeaturePyramid(cfg)
    head = GeologicalWorkupHead(fused_dim=16)
    h_features = pyramid(batch["horizontal_gr"], batch["horizontal_geometry"], domain="horizontal")
    t_features = pyramid(batch["typewell_gr"], batch["type_axis"], domain="typewell")
    h_indices = sample_alignment_positions(2, 40, points=9, device=torch.device("cpu"))
    geometry_rate = local_signed_rate(batch["geometry_index"], h_indices, radius=2)
    target_indices = nearest_type_indices(batch["path_index"], h_indices)

    out = head(h_features, t_features, h_indices, geometry_rate=geometry_rate)
    assert out["regime_logits"].shape == (2, 9, 4)
    assert out["break_logits"].shape == (2, 9)
    assert out["typewell_ambiguity_logits"].shape == (2, 80)
    assert out["evidence_logits"].shape == (2, 9, 80)
    assert all(torch.isfinite(v).all() for v in out.values())

    loss = (
        F.cross_entropy(out["evidence_logits"].reshape(-1, 80), target_indices.reshape(-1))
        + out["regime_logits"].square().mean()
        + out["break_logits"].square().mean()
        + out["typewell_ambiguity_logits"].square().mean()
    )
    loss.backward()
    assert head.query.weight.grad is not None
    assert pyramid.horizontal_stem.weight.grad is not None


def test_hiformer_typewell_reader_outputs_compact_coordinate_and_attention():
    torch.manual_seed(71)
    cfg = HiFormerTypewellReaderConfig(
        h_in_channels=2,
        t_in_channels=2,
        embed_dim=16,
        out_dim=16,
        heads=4,
        reader_heads=4,
        reader_layers=1,
        n_bins=32,
        kv_reduction=2,
    )
    model = HiFormerTypewellReader(cfg)
    h = torch.randn(2, 2, 48)
    t = torch.randn(2, 2, 80)
    h_idx = torch.tensor([[2, 8, 16, 30], [3, 12, 24, 36]])
    target_idx = torch.tensor([[4, 20, 30, 60], [5, 24, 50, 70]])
    out = model(h, t, horizontal_indices=h_idx, return_attention=True)

    assert out["bin_logits"].shape == (2, 4, 32)
    assert out["confidence_logits"].shape == (2, 4)
    assert out["cross_attention"].shape == (2, 4, 4, 80)
    target_bin = index_to_bin(target_idx, typewell_length=80, n_bins=32)
    assert target_bin.min() >= 0 and target_bin.max() < 32
    expected_idx = bin_to_index_distribution(F.softmax(out["bin_logits"], dim=-1), typewell_length=80)
    argmax_idx = bin_argmax_to_index(out["bin_logits"], typewell_length=80)
    att_idx = attention_expected_index(out["cross_attention"])
    assert expected_idx.shape == argmax_idx.shape == att_idx.shape == (2, 4)
    loss = F.cross_entropy(out["bin_logits"].reshape(-1, 32), target_bin.reshape(-1))
    loss.backward()
    assert model.coordinate_head[-1].weight.grad is not None
