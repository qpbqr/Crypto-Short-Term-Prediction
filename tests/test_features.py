import numpy as np
import pandas as pd

from short_term_prediction.config import FrameworkConfig
from short_term_prediction.features import RollingSumWindow, add_asymmetric_targets, build_feature_matrix, get_feature_columns


def test_rolling_sum_window_evicts_old_values():
    window = RollingSumWindow(window_ms=1000)

    window.add(0, 1.0)
    window.add(500, 2.0)
    window.add(1500, 4.0)

    assert window.value(1500) == 6.0


def test_add_asymmetric_targets_uses_future_mid_at_horizon():
    frame = pd.DataFrame(
        {
            "timestampms": [0, 1000, 2000],
            "best_bid": [99.0, 100.0, 101.0],
            "best_ask": [101.0, 102.0, 103.0],
            "mid": [100.0, 101.0, 102.0],
            "feature": [1.0, 2.0, 3.0],
        }
    )

    result = add_asymmetric_targets(frame.copy(), horizon_seconds=1.0)

    assert result.loc[0, "future_mid"] == 101.0
    assert np.isclose(result.loc[0, "target_long_bps"], (101.0 - 99.0) / 99.0 * 1e4)
    assert np.isclose(result.loc[0, "target_short_bps"], (101.0 - 101.0) / 101.0 * 1e4)
    assert np.isnan(result.loc[2, "future_mid"])


def test_get_feature_columns_excludes_identifiers_and_targets():
    frame = pd.DataFrame(
        {
            "timestampms": [1],
            "seq": [1],
            "event_index": [0],
            "target_long_bps": [1.0],
            "target_short_bps": [1.0],
            "future_mid": [100.0],
            "feature_a": [0.5],
            "category": ["x"],
        }
    )

    assert get_feature_columns(frame) == ["feature_a"]


def test_build_feature_matrix_from_tiny_event_tape():
    rows = [
        {"ts": 0, "seq": 1, "action": "INITIAL_SNAPSHOT", "side": "BID", "price": 100.0, "amount": 1.0, "remaining": 2.0},
        {"ts": 0, "seq": 2, "action": "INITIAL_SNAPSHOT", "side": "ASK", "price": 101.0, "amount": 1.0, "remaining": 2.0},
    ]
    seq = 3
    for second in range(1, 12):
        rows.append(
            {
                "ts": second * 1000,
                "seq": seq,
                "action": "TRADE",
                "side": "BUY" if second % 2 else "SELL",
                "price": 101.0 if second % 2 else 100.0,
                "amount": 0.1 * second,
                "remaining": np.nan,
            }
        )
        seq += 1
    events = pd.DataFrame(rows)
    config = FrameworkConfig(prediction_horizon_seconds=1.0, snapshot_interval_ms=1000)

    artifacts = build_feature_matrix(events, config)

    assert not artifacts.feature_frame.empty
    assert {"target_long_bps", "target_short_bps", "spread_bps"}.issubset(artifacts.feature_frame.columns)
    assert "target_long_bps" not in artifacts.feature_columns
