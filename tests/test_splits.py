import numpy as np
import pytest

from short_term_prediction.modeling import build_chronological_split, build_time_series_fold_splits


def test_chronological_split_orders_segments_with_purge_gap():
    timestamps = np.arange(120, dtype=np.int64) * 1000

    split = build_chronological_split(
        timestamps=timestamps,
        train_fraction=0.5,
        validation_fraction=0.25,
        purge_ms=2000,
    )

    assert split.train_idx.max() < split.valid_idx.min()
    assert split.valid_idx.max() < split.test_idx.min()
    assert timestamps[split.valid_idx.min()] > timestamps[split.train_idx.max()] + 2000
    assert timestamps[split.test_idx.min()] > timestamps[split.valid_idx.max()] + 2000
    assert set(split.train_idx).isdisjoint(split.valid_idx)
    assert set(split.valid_idx).isdisjoint(split.test_idx)


def test_time_series_fold_splits_have_disjoint_test_periods():
    timestamps = np.arange(180, dtype=np.int64) * 1000

    splits = build_time_series_fold_splits(
        timestamps=timestamps,
        train_fraction=0.65,
        validation_fraction=0.15,
        purge_ms=1000,
        n_folds=2,
    )

    assert [split.fold_number for split in splits] == [1, 2]
    assert splits[0].test_idx.max() < splits[1].test_idx.min()
    for split in splits:
        assert split.train_idx.max() < split.valid_idx.min()
        assert split.valid_idx.max() < split.test_idx.min()


def test_chronological_split_rejects_tiny_inputs():
    with pytest.raises(ValueError, match="Not enough"):
        build_chronological_split(np.arange(20), 0.6, 0.2, 0)
