import numpy as np
import pandas as pd

from short_term_prediction.config import FrameworkConfig
from short_term_prediction.modeling import train_asymmetric_models


def test_train_asymmetric_models_ridge_regression_smoke():
    n_rows = 130
    x = np.linspace(-1.0, 1.0, n_rows)
    feature_frame = pd.DataFrame(
        {
            "timestampms": np.arange(n_rows, dtype=np.int64) * 1000,
            "seq": np.arange(n_rows, dtype=np.int64),
            "event_index": np.arange(n_rows, dtype=np.int64),
            "best_bid": 100.0 + x,
            "best_ask": 101.0 + x,
            "mid": 100.5 + x,
            "feature_signal": x,
            "feature_abs": np.abs(x),
            "future_mid_return_bps": x,
            "target_long_bps": 2.0 * x + 1.0,
            "target_short_bps": -1.5 * x + 0.5,
        }
    )
    config = FrameworkConfig(
        model_type="ridge",
        signal_objective="regression",
        fold_validation=None,
        prediction_horizon_seconds=0.0,
        train_fraction=0.6,
        validation_fraction=0.2,
    )

    result = train_asymmetric_models(feature_frame, config)

    assert not result["test_frame"].empty
    assert {"pred_long_score", "pred_short_score"}.issubset(result["test_frame"].columns)
    assert "target_long_bps" not in result["importance_frame"]["feature"].tolist()
    assert result["score_columns"] == {"long": "pred_long_score", "short": "pred_short_score"}


def test_train_asymmetric_models_ridge_hurdle_classifier_smoke():
    n_rows = 150
    phase = np.linspace(0.0, 14.0, n_rows)
    feature_frame = pd.DataFrame(
        {
            "timestampms": np.arange(n_rows, dtype=np.int64) * 1000,
            "seq": np.arange(n_rows, dtype=np.int64),
            "event_index": np.arange(n_rows, dtype=np.int64),
            "best_bid": 100.0 + 0.01 * phase,
            "best_ask": 101.0 + 0.01 * phase,
            "mid": 100.5 + 0.01 * phase,
            "feature_signal": np.sin(phase),
            "feature_cos": np.cos(phase),
            "future_mid_return_bps": np.sin(phase),
            "target_long_bps": np.sin(phase),
            "target_short_bps": np.cos(phase),
        }
    )
    config = FrameworkConfig(
        model_type="ridge",
        signal_objective="hurdle_classifier",
        signal_hurdle_bps=0.0,
        fold_validation=None,
        prediction_horizon_seconds=0.0,
        train_fraction=0.6,
        validation_fraction=0.2,
        min_validation_signals=1,
        validation_min_selected_rate=0.01,
        validation_target_selected_rate=0.1,
        validation_max_selected_rate=0.5,
        require_positive_validation_edge=False,
    )

    result = train_asymmetric_models(feature_frame, config)

    assert not result["test_frame"].empty
    assert {"pred_long_prob", "pred_short_prob"}.issubset(result["test_frame"].columns)
    assert not result["calibration_frame"].empty
    assert result["score_columns"] == {"long": "pred_long_prob", "short": "pred_short_prob"}
