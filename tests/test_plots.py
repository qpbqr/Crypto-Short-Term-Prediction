import pandas as pd

from short_term_prediction.plots import plot_execution_scatter, plot_inventory_timeseries, plot_pnl_and_mid


def _state_frame():
    return pd.DataFrame(
        {
            "timestampms": [0, 1000, 2000],
            "total_equity": [1000.0, 1005.0, 1003.0],
            "total_pnl": [0.0, 5.0, 3.0],
            "mid": [100.0, 100.5, 100.2],
            "quantity": [0.0, 1.0, 0.0],
            "fold": ["default", "default", "default"],
        }
    )


def _trade_frame():
    return pd.DataFrame(
        {
            "entry_timestampms": [1000],
            "exit_timestampms": [2000],
            "entry_price": [100.0],
            "exit_price": [100.5],
            "fold": ["default"],
        }
    )


def test_plot_functions_write_png_files(tmp_path):
    state_df = _state_frame()
    trade_df = _trade_frame()

    pnl_path = tmp_path / "pnl.png"
    execution_path = tmp_path / "execution.png"
    inventory_path = tmp_path / "inventory.png"

    plot_pnl_and_mid(state_df, str(pnl_path))
    plot_execution_scatter(state_df, trade_df, str(execution_path))
    plot_inventory_timeseries(state_df, str(inventory_path))

    assert pnl_path.stat().st_size > 0
    assert execution_path.stat().st_size > 0
    assert inventory_path.stat().st_size > 0
