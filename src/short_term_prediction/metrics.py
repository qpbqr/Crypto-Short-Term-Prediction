"""Backtest metric computation.

These helpers convert the event-level backtest logs into compact summary tables
and post-trade diagnostics suitable for comparing runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import annualized_information_ratio, max_drawdown_from_equity


def build_backtest_metrics(
    state_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    initial_cash: float,
) -> pd.DataFrame:
    """Compute the requested realized PnL and risk metrics.

    Equity is resampled to 1-second frequency before the information ratio is
    computed so runs with different event densities remain comparable.
    """
    if state_df.empty:
        return pd.DataFrame(
            [
                {
                    "net_pnl": np.nan,
                    "information_ratio_annualized": np.nan,
                    "max_drawdown": np.nan,
                    "profit_per_trade_net": np.nan,
                    "trade_count": 0,
                    "final_equity": np.nan,
                }
            ]
        )

    ordered = state_df.sort_values("timestampms").drop_duplicates("timestampms", keep="last").copy()
    ordered["dt"] = pd.to_datetime(ordered["timestampms"], unit="ms")
    equity_series = ordered.set_index("dt")["total_equity"]
    equity_1s = equity_series.resample("1s").last().ffill()
    realized_pnl = float(trade_df["pnl"].sum()) if not trade_df.empty else 0.0
    information_ratio = annualized_information_ratio(equity_1s)
    max_drawdown = max_drawdown_from_equity(equity_1s.to_numpy(dtype=float))
    profit_per_trade_net = float(trade_df["pnl"].mean()) if not trade_df.empty else np.nan
    win_rate = float(trade_df["won"].mean()) if not trade_df.empty else np.nan
    average_trade_duration = float(trade_df["holding_time_seconds"].mean()) if not trade_df.empty else np.nan
    final_equity = float(equity_1s.iloc[-1])
    total_entry_notional = float(trade_df["notional_in"].sum()) if "notional_in" in trade_df.columns and not trade_df.empty else 0.0
    total_exit_notional = float(trade_df["notional_out"].sum()) if "notional_out" in trade_df.columns and not trade_df.empty else 0.0
    test_duration_seconds = float((ordered["timestampms"].iloc[-1] - ordered["timestampms"].iloc[0]) / 1000.0) if len(ordered) > 1 else 0.0

    return pd.DataFrame(
        [
            {
                "net_pnl": realized_pnl,
                "information_ratio_annualized": information_ratio,
                "max_drawdown": max_drawdown,
                "profit_per_trade_net": profit_per_trade_net,
                "win_rate": win_rate,
                "average_trade_duration_seconds": average_trade_duration,
                "realized_cumulative_pnl": realized_pnl,
                "trade_count": int(len(trade_df)),
                "total_entry_notional": total_entry_notional,
                "total_exit_notional": total_exit_notional,
                "total_traded_notional": total_entry_notional + total_exit_notional,
                "test_duration_seconds": test_duration_seconds,
                "test_duration_hours": test_duration_seconds / 3600.0,
                "final_equity": final_equity,
                "net_return_pct": (final_equity / float(initial_cash) - 1.0) if initial_cash > 0.0 else np.nan,
            }
        ]
    )


def build_trade_markouts(
    trade_df: pd.DataFrame,
    reference_frame: pd.DataFrame,
    horizons_seconds: tuple[int, ...] = (5, 30, 60, 120),
) -> pd.DataFrame:
    """Compute forward mid-price markouts from each entry timestamp.

    Markouts are measured against the entry price, not against the mid, because
    they are intended to diagnose realized trade quality from the actual fill.
    """
    if trade_df.empty or reference_frame.empty:
        columns = ["entry_timestampms", "entry_price"]
        columns.extend([f"markout_{horizon}s_bps" for horizon in horizons_seconds])
        return pd.DataFrame(columns=columns)

    timestamps = reference_frame["timestampms"].to_numpy(dtype=np.int64)
    mids = reference_frame["mid"].to_numpy(dtype=float)
    entries = trade_df[["entry_timestampms", "entry_price", "exit_timestampms", "realized_bps", "pnl"]].copy()
    entry_ts = entries["entry_timestampms"].to_numpy(dtype=np.int64)
    entry_px = entries["entry_price"].to_numpy(dtype=float)

    for horizon in horizons_seconds:
        lookup = entry_ts + int(horizon * 1000)
        future_idx = np.searchsorted(timestamps, lookup, side="left")
        valid = future_idx < len(timestamps)
        future_mid = np.full(len(entries), np.nan, dtype=float)
        future_mid[valid] = mids[future_idx[valid]]
        entries[f"markout_{horizon}s_bps"] = 1e4 * (future_mid / entry_px - 1.0)

    return entries
