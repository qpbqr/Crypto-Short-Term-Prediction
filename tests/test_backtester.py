import numpy as np
import pandas as pd

from short_term_prediction.backtester import run_event_driven_backtest
from short_term_prediction.config import FrameworkConfig


def test_backtester_applies_signal_after_book_state_and_closes_position():
    events = pd.DataFrame(
        [
            {"ts": 0, "seq": 1, "action": "INITIAL_SNAPSHOT", "side": "BID", "price": 100.0, "remaining": 1.0},
            {"ts": 0, "seq": 2, "action": "INITIAL_SNAPSHOT", "side": "ASK", "price": 101.0, "remaining": 1.0},
            {"ts": 1000, "seq": 3, "action": "TRADE", "side": "SELL", "price": 100.0, "remaining": np.nan},
        ]
    )
    signal_frame = pd.DataFrame(
        {
            "timestampms": [0],
            "seq": [2],
            "event_index": [1],
            "pred_long_score": [1.0],
            "pred_short_score": [0.0],
            "entry_signal_threshold": [0.5],
            "exit_signal_threshold": [0.5],
            "entry_signal_enabled": [1],
            "exit_signal_enabled": [1],
        }
    )
    config = FrameworkConfig(fee_rate=0.0, initial_cash=1000.0, fold_validation=None)

    result = run_event_driven_backtest(events, signal_frame, config, show_progress=False)
    trade = result["trade_df"].iloc[0]

    assert result["quote_df"].iloc[0]["quote_action"] == "set"
    assert trade["entry_price"] == 100.0
    assert trade["exit_price"] == 101.0
    assert trade["exit_reason"] == "end_of_test"
    assert trade["pnl"] == 10.0
    assert result["state_df"].iloc[-1]["total_equity"] == 1010.0
