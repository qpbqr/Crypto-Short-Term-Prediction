import numpy as np
import pandas as pd

from short_term_prediction.metrics import build_backtest_metrics, build_trade_markouts


def test_build_backtest_metrics_uses_realized_pnl_and_final_equity():
    state_df = pd.DataFrame(
        {
            "timestampms": [0, 1000, 2000],
            "total_equity": [1000.0, 1010.0, 1005.0],
        }
    )
    trade_df = pd.DataFrame(
        {
            "pnl": [10.0, -5.0],
            "won": [1.0, 0.0],
            "holding_time_seconds": [30.0, 60.0],
            "notional_in": [1000.0, 1000.0],
            "notional_out": [1010.0, 995.0],
        }
    )

    metrics = build_backtest_metrics(state_df, trade_df, initial_cash=1000.0).iloc[0]

    assert metrics["net_pnl"] == 5.0
    assert metrics["trade_count"] == 2
    assert metrics["profit_per_trade_net"] == 2.5
    assert metrics["win_rate"] == 0.5
    assert metrics["final_equity"] == 1005.0
    assert np.isclose(metrics["net_return_pct"], 0.005)


def test_build_trade_markouts_uses_future_mid_against_entry_price():
    trade_df = pd.DataFrame(
        {
            "entry_timestampms": [0],
            "entry_price": [100.0],
            "exit_timestampms": [1000],
            "realized_bps": [50.0],
            "pnl": [5.0],
        }
    )
    reference_frame = pd.DataFrame(
        {
            "timestampms": [0, 5000, 30000],
            "mid": [100.0, 101.0, 102.0],
        }
    )

    markouts = build_trade_markouts(trade_df, reference_frame, horizons_seconds=(5, 30)).iloc[0]

    assert np.isclose(markouts["markout_5s_bps"], 100.0)
    assert np.isclose(markouts["markout_30s_bps"], 200.0)
