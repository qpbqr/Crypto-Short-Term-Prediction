import json
from argparse import Namespace
from pathlib import Path

import pytest

from short_term_prediction.config import FrameworkConfig, build_config_from_args


def test_default_config_paths_are_json_serializable():
    config = FrameworkConfig()
    payload = config.to_dict()

    json.dumps(payload)
    assert Path(payload["data_path"]).parts[-3:] == ("data", "raw", "0313to0322 bitcoin.parquet")
    assert Path(payload["output_dir"]).name == "output"


def test_invalid_fold_validation_fails():
    with pytest.raises(ValueError, match="fold_validation"):
        FrameworkConfig(fold_validation="3")


def test_build_config_from_cli_args_accepts_no_fold_validation():
    args = Namespace(
        data_path=None,
        output_dir=None,
        run_version=None,
        max_events=None,
        model_type=None,
        prediction_horizon_seconds=None,
        snapshot_interval_ms=None,
        buy_threshold_bps=None,
        sell_threshold_bps=None,
        fold_validation="none",
    )

    config = build_config_from_args(args)

    assert config.fold_validation is None


def test_build_config_from_cli_args_applies_overrides(tmp_path):
    args = Namespace(
        data_path=tmp_path / "events.parquet",
        output_dir=tmp_path / "out",
        run_version="smoke",
        max_events=100,
        model_type="ridge",
        prediction_horizon_seconds=30.0,
        snapshot_interval_ms=500,
        buy_threshold_bps=1.5,
        sell_threshold_bps=2.5,
        fold_validation=None,
    )

    config = build_config_from_args(args)

    assert config.data_path == tmp_path / "events.parquet"
    assert config.output_dir == tmp_path / "out"
    assert config.run_version == "smoke"
    assert config.max_events == 100
    assert config.model_type == "ridge"
    assert config.prediction_horizon_seconds == 30.0
    assert config.snapshot_interval_ms == 500
    assert config.buy_signal_threshold_bps == 1.5
    assert config.sell_signal_threshold_bps == 2.5
