import numpy as np
import torch

from models.gr_typewell_dataloader import (
    MatchingShardDataset,
    ShardBatchSampler,
    build_candidate_features,
    build_xy_trajectory_features,
    create_matching_dataloader,
    split_matching_indices_by_well_fold,
)


def write_shard(path, rows, width=17, candidates=4):
    rng = np.random.default_rng(rows + width)
    np.savez_compressed(
        path,
        query_gr=rng.normal(size=(rows, width)).astype(np.float32),
        candidate_gr=rng.normal(size=(rows, candidates, width)).astype(np.float32),
        trajectory=rng.normal(size=(rows, 11)).astype(np.float32),
        candidate_tvt=rng.normal(size=(rows, candidates)).astype(np.float32),
        true_tvt=rng.normal(size=rows).astype(np.float32),
        anchor_tvt=rng.normal(size=rows).astype(np.float32),
        labels=np.tile(np.eye(candidates, dtype=np.float32)[0], (rows, 1)),
        candidate_type=np.tile(np.arange(candidates, dtype=np.int64), (rows, 1)),
        raw_gr_similarity=rng.normal(size=(rows, candidates)).astype(np.float32),
        well_id=np.asarray([f"well_{i}" for i in range(rows)]),
    )


def test_shard_dataset_is_lazy_and_returns_model_batch(tmp_path):
    write_shard(tmp_path / "matching_candidates_shard000.npz", 5)
    write_shard(tmp_path / "matching_candidates_shard001.npz", 3)
    dataset = MatchingShardDataset(sorted(tmp_path.glob("*.npz")), cache_size=1)
    assert len(dataset) == 8
    assert dataset.shard_for_index(0) == 0
    assert dataset.shard_for_index(5) == 1
    row = dataset[6]
    assert row["query"].shape == (1, 17)
    assert row["candidates"].shape == (4, 1, 17)
    assert row["labels"].shape == (4,)
    assert row["candidate_features"].shape == (4, 12)
    assert row["trajectory"].shape == (8,)
    assert torch.isfinite(row["candidate_features"]).all()
    assert row["target_index"].ndim == 0
    batch = {key: torch.stack([dataset[0][key], dataset[1][key]]) for key in row}
    assert batch["query"].shape == (2, 1, 17)


def test_shard_sampler_keeps_each_batch_in_one_shard(tmp_path):
    write_shard(tmp_path / "matching_candidates_shard000.npz", 5)
    write_shard(tmp_path / "matching_candidates_shard001.npz", 4)
    dataset = MatchingShardDataset(sorted(tmp_path.glob("*.npz")))
    sampler = ShardBatchSampler(dataset, batch_size=2, shuffle=False)
    for batch in sampler:
        assert len({dataset.shard_for_index(index) for index in batch}) == 1


def test_create_loader_collates_and_normalizes(tmp_path):
    write_shard(tmp_path / "matching_candidates_shard000.npz", 4)
    _, loader = create_matching_dataloader(
        tmp_path,
        batch_size=2,
        workers=0,
        shuffle=False,
        normalize_rows=True,
    )
    batch = next(iter(loader))
    assert batch["query"].shape == (2, 1, 17)
    assert batch["candidates"].shape == (2, 4, 1, 17)
    assert batch["query"].dtype == torch.float32


def test_explicit_well_folds_are_disjoint_and_cover_rows(tmp_path):
    write_shard(tmp_path / "matching_candidates_shard000.npz", 9)
    shards = sorted(tmp_path.glob("*.npz"))
    val_sets = []
    for fold in range(3):
        train_idx, val_idx = split_matching_indices_by_well_fold(shards, n_folds=3, fold=fold, seed=7)
        assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0
        val_sets.append(set(val_idx.tolist()))
    assert set.union(*val_sets) == set(range(9))
    assert sum(len(v) for v in val_sets) == 9


def test_subset_indices_and_candidate_shuffle_remap_labels(tmp_path):
    write_shard(tmp_path / "matching_candidates_shard000.npz", 6, candidates=5)
    dataset = MatchingShardDataset(
        sorted(tmp_path.glob("*.npz")),
        indices=np.asarray([1, 3, 5]),
        shuffle_candidates=True,
        seed=42,
    )
    assert len(dataset) == 3
    row = dataset[0]
    assert row["labels"].sum().item() == 1.0
    target = int(row["target_index"])
    assert row["labels"][target].item() == 1.0
    assert row["candidate_type"][target].item() == 0
    sampler = ShardBatchSampler(dataset, batch_size=2, shuffle=False)
    batches = list(sampler)
    assert sum(len(batch) for batch in batches) == 3


def test_candidate_features_encode_candidate_tvt_and_similarity():
    candidate_tvt = np.asarray([100.0, 120.0, 90.0, 160.0], dtype=np.float32)
    raw_sim = np.asarray([0.2, 0.8, 0.1, 0.4], dtype=np.float32)
    features = build_candidate_features(
        candidate_tvt,
        anchor_tvt=110.0,
        raw_gr_similarity=raw_sim,
    )
    assert features.shape == (4, 12)
    assert np.isfinite(features).all()
    best = int(np.argmax(raw_sim))
    assert features[best, 6] == 0.0
    assert features[best, 8] == 1.0


def test_xy_trajectory_features_drop_z_dependent_components():
    trajectory = np.asarray(
        [1.0, 2.0, 3.0, 999.0, 4.0, 5.0, 6.0, 888.0, 7.0, 777.0, 8.0],
        dtype=np.float32,
    )
    features = build_xy_trajectory_features(trajectory)
    np.testing.assert_allclose(features, np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32))
