"""Serial LOB reconstruction and event-driven feature engineering.

This module is the heart of the research pipeline. It converts the raw
event-by-event tape into a snapshot matrix suitable for modeling while
preserving live-trading semantics:

- the book is updated strictly sequentially,
- snapshots are emitted only from information available at that timestamp,
- all rolling statistics are backward-looking,
- forward targets are added only after the feature matrix has been built.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import FrameworkConfig
from .lob import LocalLimitOrderBook
from .utils import ACTION_LABELS, SIDE_LABELS, EPS, encode_category_codes, safe_div, safe_divide_array

ACTION_TRADE = ACTION_LABELS.index("TRADE")
ACTION_PLACE = ACTION_LABELS.index("PLACE")
ACTION_CANCEL = ACTION_LABELS.index("CANCEL")
SIDE_BID = SIDE_LABELS.index("BID")
SIDE_BUY = SIDE_LABELS.index("BUY")
SIDE_SELL = SIDE_LABELS.index("SELL")
FLOAT16_MAX = float(np.finfo(np.float16).max)
FLOAT16_RTOL = 1e-3
FLOAT16_ATOL = 1e-4
FLOAT32_EXACT_COLUMNS = {
    "best_bid",
    "best_ask",
    "mid",
    "spread",
    "microprice",
    "future_mid",
    "future_mid_return_bps",
    "target_long_bps",
    "target_short_bps",
    "log_mid",
    "log_mid_ret",
    "mid_ret",
    "event_gap_ms",
}
FLOAT32_PREFIXES = (
    "bid_depth_",
    "ask_depth_",
    "trade_buy_volume_",
    "trade_sell_volume_",
    "trade_volume_",
    "trade_notional_",
    "trade_vwap_",
    "passive_bid_flow_",
    "passive_ask_flow_",
    "book_update_count_",
    "place_count_",
    "cancel_count_",
    "trade_count_",
    "cumulative_delta_",
    "mid_ma_",
    "mid_mean_roll_",
    "mid_min_roll_",
    "mid_max_roll_",
    "mid_std_roll_",
    "mid_rv_roll_",
)


class RollingSumWindow:
    """O(1) rolling sum over an irregular timestamped stream."""

    def __init__(self, window_ms: int) -> None:
        self.window_ms = int(window_ms)
        self.values: deque[tuple[int, float]] = deque()
        self.total = 0.0

    def add(self, timestamp_ms: int, value: float) -> None:
        """Append a value and evict expired observations."""
        value = float(value)
        if abs(value) > EPS:
            self.values.append((int(timestamp_ms), value))
            self.total += value
        self.purge(timestamp_ms)

    def purge(self, timestamp_ms: int) -> None:
        """Evict values strictly older than the rolling cutoff."""
        cutoff = int(timestamp_ms) - self.window_ms
        while self.values and self.values[0][0] < cutoff:
            _, value = self.values.popleft()
            self.total -= value

    def value(self, timestamp_ms: int) -> float:
        """Return the current rolling sum."""
        self.purge(timestamp_ms)
        return float(self.total)


@dataclass(slots=True)
class FeatureBuildArtifacts:
    """Container returned by the feature pipeline."""

    feature_frame: pd.DataFrame
    feature_columns: list[str]


def _sanitize_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Replace non-finite numeric values in place.

    The full feature matrix can be large enough that whole-frame copies are
    themselves the dominant memory consumer. Sanitization is therefore done
    column by column to avoid allocating another full dense block.
    """
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        series = df[column]
        values = series.to_numpy(copy=False)
        if not np.issubdtype(values.dtype, np.floating):
            continue
        invalid_mask = ~np.isfinite(values)
        if np.any(invalid_mask):
            series = series.copy()
            series.iloc[invalid_mask] = np.nan
            df[column] = series
    return df


def _feature_float_dtype(column: str, values: np.ndarray) -> np.dtype:
    """Choose a compact float dtype for one feature column.

    ``float16`` is used only when the column both fits in range and preserves
    the values within a small tolerance. Price-like and large-magnitude columns
    are pinned to ``float32`` because BTC prices and deep-book volumes exceed
    safe half-precision limits.
    """
    if column in FLOAT32_EXACT_COLUMNS or any(column.startswith(prefix) for prefix in FLOAT32_PREFIXES):
        return np.float32

    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return np.float16
    if float(np.max(np.abs(finite_values))) > FLOAT16_MAX:
        return np.float32

    float16_values = finite_values.astype(np.float16)
    if np.allclose(
        finite_values,
        float16_values.astype(finite_values.dtype, copy=False),
        rtol=FLOAT16_RTOL,
        atol=FLOAT16_ATOL,
    ):
        return np.float16
    return np.float32


def optimize_feature_frame_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast floating feature columns to compact dtypes in place."""
    float_columns = df.select_dtypes(include=[np.floating]).columns
    for column in float_columns:
        series = df[column]
        values = series.to_numpy(copy=False)
        target_dtype = _feature_float_dtype(column, values)
        if values.dtype != target_dtype:
            df[column] = series.astype(target_dtype, copy=False)
    return df


def _finalize_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Finalize the feature matrix without triggering a full-frame copy.

    Two things happen here:

    - the datetime index used for time rolling features is dropped by direct
      index reassignment rather than ``reset_index``,
    - floating-point columns are explicitly compacted to ``float16`` or
      ``float32`` so the cached parquet and downstream training footprint stay
      manageable.
    """
    df.index = pd.RangeIndex(len(df))
    df = _sanitize_numeric_frame(df)
    return optimize_feature_frame_dtypes(df)


def _min_periods_for_window(window_seconds: int) -> int:
    """Choose a conservative minimum observation count for time rolling features."""
    return max(2, min(int(window_seconds), 20))


def _time_offset_bps(
    timestamps: np.ndarray,
    values: np.ndarray,
    lookback_seconds: int,
) -> np.ndarray:
    """Compute a timestamp-aware lookback return in bps.

    This differs from a simple row shift because snapshots are emitted in event
    time, not at a perfectly regular fixed-frequency grid.
    """
    lookback_ms = int(lookback_seconds * 1000)
    lookup = timestamps - lookback_ms
    past_idx = np.searchsorted(timestamps, lookup, side="right") - 1
    safe_idx = np.clip(past_idx, 0, len(values) - 1)
    valid = past_idx >= 0
    out = np.full(len(values), np.nan, dtype=float)
    past_values = values[safe_idx]
    out[valid] = 1e4 * safe_divide_array(values[valid] - past_values[valid], past_values[valid])
    return out


def _base_snapshot_row(
    timestamp_ms: int,
    seq: int,
    event_index: int,
    book: LocalLimitOrderBook,
    trade_buy: dict[int, RollingSumWindow],
    trade_sell: dict[int, RollingSumWindow],
    trade_notional: dict[int, RollingSumWindow],
    trade_count: dict[int, RollingSumWindow],
    passive_bid: dict[int, RollingSumWindow],
    passive_ask: dict[int, RollingSumWindow],
    book_updates: dict[int, RollingSumWindow],
    place_count: dict[int, RollingSumWindow],
    cancel_count: dict[int, RollingSumWindow],
    depth_levels: tuple[int, ...],
    max_depth_level: int,
) -> dict[str, float]:
    """Construct one event-driven feature row from the current live state.

    The row contains only contemporaneous information. No forward-looking trade
    or book information enters here; future labels are added in a later pass.
    """
    best_bid = float(book.best_bid())
    best_ask = float(book.best_ask())
    mid = float(book.mid_price())
    spread = float(best_ask - best_bid)
    microprice = float(book.microprice() or mid)

    row: dict[str, float] = {
        "timestampms": int(timestamp_ms),
        "seq": int(seq),
        "event_index": int(event_index),
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "spread": spread,
        "microprice": microprice,
        "microprice_edge_bps": 1e4 * safe_div(microprice - mid, mid),
        "relative_spread": safe_div(spread, mid),
    }

    for depth_level in depth_levels:
        bid_depth = book.total_depth("BID", depth_level)
        ask_depth = book.total_depth("ASK", depth_level)
        row[f"bid_depth_{depth_level}"] = bid_depth
        row[f"ask_depth_{depth_level}"] = ask_depth
        row[f"wpi_{depth_level}"] = book.weighted_imbalance(depth_level)
        row[f"book_pressure_{depth_level}"] = book.book_pressure(depth_level)

    row[f"bid_slope_{max_depth_level}"] = book.curve_slope("BID", max_depth_level)
    row[f"ask_slope_{max_depth_level}"] = book.curve_slope("ASK", max_depth_level)

    for window_seconds, _ in trade_buy.items():
        buy_volume = trade_buy[window_seconds].value(timestamp_ms)
        sell_volume = trade_sell[window_seconds].value(timestamp_ms)
        total_volume = buy_volume + sell_volume
        total_notional = trade_notional[window_seconds].value(timestamp_ms)
        trade_vwap = safe_div(total_notional, total_volume, default=mid)
        row[f"trade_buy_volume_{window_seconds}s"] = buy_volume
        row[f"trade_sell_volume_{window_seconds}s"] = sell_volume
        row[f"trade_volume_{window_seconds}s"] = total_volume
        row[f"trade_notional_{window_seconds}s"] = total_notional
        row[f"trade_vwap_{window_seconds}s"] = trade_vwap
        row[f"trade_vwap_edge_{window_seconds}s_bps"] = 1e4 * safe_div(trade_vwap - mid, mid)
        row[f"trade_count_{window_seconds}s"] = trade_count[window_seconds].value(timestamp_ms)
        row[f"trade_imbalance_{window_seconds}s"] = safe_div(buy_volume - sell_volume, total_volume)
        row[f"trade_aggression_ratio_{window_seconds}s"] = safe_div(buy_volume, sell_volume, default=1.0)
        row[f"trade_aggression_log_ratio_{window_seconds}s"] = float(np.log((buy_volume + EPS) / (sell_volume + EPS)))
        row[f"vpin_style_{window_seconds}s"] = safe_div(abs(buy_volume - sell_volume), total_volume)

        bid_flow = passive_bid[window_seconds].value(timestamp_ms)
        ask_flow = passive_ask[window_seconds].value(timestamp_ms)
        row[f"passive_bid_flow_{window_seconds}s"] = bid_flow
        row[f"passive_ask_flow_{window_seconds}s"] = ask_flow
        row[f"passive_ofi_{window_seconds}s"] = bid_flow - ask_flow
        row[f"book_update_count_{window_seconds}s"] = book_updates[window_seconds].value(timestamp_ms)
        placed = place_count[window_seconds].value(timestamp_ms)
        cancelled = cancel_count[window_seconds].value(timestamp_ms)
        row[f"place_count_{window_seconds}s"] = placed
        row[f"cancel_count_{window_seconds}s"] = cancelled
        row[f"cancel_minus_place_{window_seconds}s"] = cancelled - placed
        row[f"cancel_to_place_ratio_{window_seconds}s"] = safe_div(cancelled, placed, default=0.0)

    return row


def _add_vectorized_features(feature_frame: pd.DataFrame, config: FrameworkConfig) -> pd.DataFrame:
    """Augment event-driven snapshots with vectorized rolling features.

    Factor families included here combine:

    - touch-level imbalance and pressure,
    - trade-flow and cancel/place activity,
    - rolling volatility and mean-reversion state,
    - BTC-adapted price/volume and liquidity-stress factors.
    """
    df = feature_frame.copy()
    datetime_index = pd.to_datetime(df["timestampms"], unit="ms")
    df.index = datetime_index
    liquidity_window = int(config.liquidity_pressure_window_seconds)
    timestamps = df["timestampms"].to_numpy(dtype=np.int64)
    mid_values = df["mid"].to_numpy(dtype=float)

    # Price-state primitives reused by many downstream factors.
    df["spread_bps"] = 1e4 * df["relative_spread"]
    df["log_mid"] = np.log(np.clip(df["mid"].to_numpy(dtype=float), EPS, None))
    df["log_mid_ret"] = df["log_mid"].diff()
    df["mid_ret"] = df["mid"].pct_change()
    df["event_gap_ms"] = df["timestampms"].diff().fillna(0.0)
    df["depth_ratio_5"] = safe_divide_array(df["bid_depth_5"].to_numpy(dtype=float), df["ask_depth_5"].to_numpy(dtype=float))
    df["total_depth_5"] = df["bid_depth_5"] + df["ask_depth_5"]
    df["bid_top_share_1_of_5"] = safe_divide_array(
        df["bid_depth_1"].to_numpy(dtype=float),
        df["bid_depth_5"].to_numpy(dtype=float),
    )
    df["ask_top_share_1_of_5"] = safe_divide_array(
        df["ask_depth_1"].to_numpy(dtype=float),
        df["ask_depth_5"].to_numpy(dtype=float),
    )
    df["bid_top_share_3_of_5"] = safe_divide_array(
        df["bid_depth_3"].to_numpy(dtype=float),
        df["bid_depth_5"].to_numpy(dtype=float),
    )
    df["ask_top_share_3_of_5"] = safe_divide_array(
        df["ask_depth_3"].to_numpy(dtype=float),
        df["ask_depth_5"].to_numpy(dtype=float),
    )
    df["depth_concentration_diff_1_5"] = df["bid_top_share_1_of_5"] - df["ask_top_share_1_of_5"]
    df["depth_concentration_diff_3_5"] = df["bid_top_share_3_of_5"] - df["ask_top_share_3_of_5"]
    df["slope_diff_5"] = df["bid_slope_5"] - df["ask_slope_5"]
    df["microprice_minus_mid"] = df["microprice"] - df["mid"]
    df["book_pressure_1_x_spread_bps"] = df["book_pressure_1"] * df["spread_bps"]
    df["microprice_edge_x_wpi_1"] = df["microprice_edge_bps"] * df["wpi_1"]
    df["cumulative_delta_30s"] = df["trade_buy_volume_30s"] - df["trade_sell_volume_30s"]
    df["cumulative_delta_60s"] = df["trade_buy_volume_60s"] - df["trade_sell_volume_60s"]
    df["cumulative_delta_120s"] = df["trade_buy_volume_120s"] - df["trade_sell_volume_120s"]
    df["cumulative_delta_300s"] = df["trade_buy_volume_300s"] - df["trade_sell_volume_300s"]
    df["delta_ratio_30s"] = safe_divide_array(
        df["cumulative_delta_30s"].to_numpy(dtype=float),
        df["trade_volume_30s"].to_numpy(dtype=float),
    )
    df["delta_ratio_60s"] = safe_divide_array(
        df["cumulative_delta_60s"].to_numpy(dtype=float),
        df["trade_volume_60s"].to_numpy(dtype=float),
    )
    df["delta_ratio_120s"] = safe_divide_array(
        df["cumulative_delta_120s"].to_numpy(dtype=float),
        df["trade_volume_120s"].to_numpy(dtype=float),
    )
    df["delta_ratio_300s"] = safe_divide_array(
        df["cumulative_delta_300s"].to_numpy(dtype=float),
        df["trade_volume_300s"].to_numpy(dtype=float),
    )

    sell_pressure = df[f"trade_sell_volume_{liquidity_window}s"].to_numpy(dtype=float)
    buy_pressure = df[f"trade_buy_volume_{liquidity_window}s"].to_numpy(dtype=float)
    bid_depth_1 = df["bid_depth_1"].to_numpy(dtype=float)
    ask_depth_1 = df["ask_depth_1"].to_numpy(dtype=float)
    df[f"queue_survival_bid_{liquidity_window}s"] = safe_divide_array(bid_depth_1, sell_pressure)
    df[f"queue_survival_ask_{liquidity_window}s"] = safe_divide_array(ask_depth_1, buy_pressure)
    df[f"l1_liquidity_pressure_{liquidity_window}s"] = np.log(bid_depth_1 + EPS) - np.log(sell_pressure + EPS) - (
        np.log(ask_depth_1 + EPS) - np.log(buy_pressure + EPS)
    )
    df["trade_intensity_60s"] = safe_divide_array(
        df["trade_count_60s"].to_numpy(dtype=float),
        np.full(len(df), 60.0, dtype=float),
    )
    df["trade_intensity_30s"] = safe_divide_array(
        df["trade_count_30s"].to_numpy(dtype=float),
        np.full(len(df), 30.0, dtype=float),
    )
    df["trade_intensity_120s"] = safe_divide_array(
        df["trade_count_120s"].to_numpy(dtype=float),
        np.full(len(df), 120.0, dtype=float),
    )
    df["avg_trade_size_60s"] = safe_divide_array(
        df["trade_volume_60s"].to_numpy(dtype=float),
        df["trade_count_60s"].to_numpy(dtype=float),
    )
    df["avg_trade_size_120s"] = safe_divide_array(
        df["trade_volume_120s"].to_numpy(dtype=float),
        df["trade_count_120s"].to_numpy(dtype=float),
    )
    df["trade_intensity_ratio_30_120"] = safe_divide_array(
        df["trade_intensity_30s"].to_numpy(dtype=float),
        df["trade_intensity_120s"].to_numpy(dtype=float),
    )
    df["trade_intensity_ratio_30_300"] = safe_divide_array(
        df["trade_intensity_30s"].to_numpy(dtype=float),
        safe_divide_array(df["trade_count_300s"].to_numpy(dtype=float), np.full(len(df), 300.0, dtype=float)),
    )
    df["book_update_intensity_30s"] = safe_divide_array(
        df["book_update_count_30s"].to_numpy(dtype=float),
        np.full(len(df), 30.0, dtype=float),
    )
    df["trade_volume_ratio_30_300"] = safe_divide_array(
        df["trade_volume_30s"].to_numpy(dtype=float),
        df["trade_volume_300s"].to_numpy(dtype=float),
    )
    df["book_update_ratio_30_300"] = safe_divide_array(
        df["book_update_count_30s"].to_numpy(dtype=float),
        df["book_update_count_300s"].to_numpy(dtype=float),
    )
    df["cancel_rate_ratio_30_300"] = safe_divide_array(
        safe_divide_array(df["cancel_count_30s"].to_numpy(dtype=float), np.full(len(df), 30.0, dtype=float)),
        safe_divide_array(df["cancel_count_300s"].to_numpy(dtype=float), np.full(len(df), 300.0, dtype=float)),
    )
    df["place_rate_ratio_30_300"] = safe_divide_array(
        safe_divide_array(df["place_count_30s"].to_numpy(dtype=float), np.full(len(df), 30.0, dtype=float)),
        safe_divide_array(df["place_count_300s"].to_numpy(dtype=float), np.full(len(df), 300.0, dtype=float)),
    )
    df["cancel_place_ratio_30_120"] = safe_divide_array(
        df["cancel_count_30s"].to_numpy(dtype=float),
        df["place_count_120s"].to_numpy(dtype=float),
    )
    df["cancel_place_ratio_120_300"] = safe_divide_array(
        df["cancel_count_120s"].to_numpy(dtype=float),
        df["place_count_300s"].to_numpy(dtype=float),
    )
    df["passive_aggressive_divergence_30s"] = df["passive_ofi_30s"] - df["cumulative_delta_30s"]
    df["passive_aggressive_divergence_120s"] = df["passive_ofi_120s"] - df["cumulative_delta_120s"]
    df["flow_accel_60_300"] = df["delta_ratio_60s"] - df["delta_ratio_300s"]
    df["flow_accel_120_300"] = df["delta_ratio_120s"] - df["delta_ratio_300s"]

    # Each time window contributes a parallel set of trailing state estimates
    # so the model can learn which horizons matter for a 120-second label.
    for window_seconds in config.rolling_windows_seconds:
        window = f"{int(window_seconds)}s"
        min_periods = _min_periods_for_window(int(window_seconds))
        df[f"mid_rv_roll_{window_seconds}s"] = np.sqrt(
            df["log_mid_ret"].pow(2).rolling(window, min_periods=min_periods).sum()
        )
        df[f"spread_mean_roll_{window_seconds}s"] = df["spread_bps"].rolling(window, min_periods=min_periods).mean()
        df[f"spread_std_roll_{window_seconds}s"] = df["spread_bps"].rolling(window, min_periods=min_periods).std()
        df[f"wpi_5_mean_roll_{window_seconds}s"] = df["wpi_5"].rolling(window, min_periods=min_periods).mean()
        df[f"book_pressure_5_mean_roll_{window_seconds}s"] = (
            df["book_pressure_5"].rolling(window, min_periods=min_periods).mean()
        )
        df[f"vpin_{liquidity_window}s_mean_roll_{window_seconds}s"] = (
            df[f"vpin_style_{liquidity_window}s"].rolling(window, min_periods=min_periods).mean()
        )
        df[f"passive_ofi_{liquidity_window}s_sum_roll_{window_seconds}s"] = (
            df[f"passive_ofi_{liquidity_window}s"].rolling(window, min_periods=min_periods).sum()
        )
        df[f"trade_imbalance_{liquidity_window}s_mean_roll_{window_seconds}s"] = (
            df[f"trade_imbalance_{liquidity_window}s"].rolling(window, min_periods=min_periods).mean()
        )
        df[f"mid_max_roll_{window_seconds}s"] = df["mid"].rolling(window, min_periods=min_periods).max()
        df[f"mid_min_roll_{window_seconds}s"] = df["mid"].rolling(window, min_periods=min_periods).min()
        df[f"mid_mean_roll_{window_seconds}s"] = df["mid"].rolling(window, min_periods=min_periods).mean()
        df[f"mid_std_roll_{window_seconds}s"] = df["mid"].rolling(window, min_periods=min_periods).std()
        df[f"microprice_edge_mean_roll_{window_seconds}s"] = (
            df["microprice_edge_bps"].rolling(window, min_periods=min_periods).mean()
        )
        df[f"microprice_edge_std_roll_{window_seconds}s"] = (
            df["microprice_edge_bps"].rolling(window, min_periods=min_periods).std()
        )
        range_numerator = df[f"mid_max_roll_{window_seconds}s"] - df[f"mid_min_roll_{window_seconds}s"]
        df[f"mid_range_{window_seconds}s_bps"] = 1e4 * safe_divide_array(
            range_numerator.to_numpy(dtype=float),
            df["mid"].to_numpy(dtype=float),
        )
        df[f"mid_pos_in_range_{window_seconds}s"] = safe_divide_array(
            (df["mid"] - df[f"mid_min_roll_{window_seconds}s"]).to_numpy(dtype=float),
            range_numerator.to_numpy(dtype=float),
        )
        df[f"mid_zscore_{window_seconds}s"] = safe_divide_array(
            (df["mid"] - df[f"mid_mean_roll_{window_seconds}s"]).to_numpy(dtype=float),
            df[f"mid_std_roll_{window_seconds}s"].to_numpy(dtype=float),
        )
        df[f"microprice_edge_zscore_{window_seconds}s"] = safe_divide_array(
            (df["microprice_edge_bps"] - df[f"microprice_edge_mean_roll_{window_seconds}s"]).to_numpy(dtype=float),
            df[f"microprice_edge_std_roll_{window_seconds}s"].to_numpy(dtype=float),
        )
        df[f"bollinger_bandwidth_{window_seconds}s_bps"] = 4e4 * safe_divide_array(
            df[f"mid_std_roll_{window_seconds}s"].to_numpy(dtype=float),
            df[f"mid_mean_roll_{window_seconds}s"].to_numpy(dtype=float),
        )
        df[f"ret_trade_volume_corr_{window_seconds}s"] = df["log_mid_ret"].rolling(
            window,
            min_periods=min_periods,
        ).corr(df["trade_volume_30s"])
        df[f"ret_delta_corr_{window_seconds}s"] = df["log_mid_ret"].rolling(
            window,
            min_periods=min_periods,
        ).corr(df["cumulative_delta_30s"])
        df[f"ret_passive_ofi_corr_{window_seconds}s"] = df["log_mid_ret"].rolling(
            window,
            min_periods=min_periods,
        ).corr(df["passive_ofi_30s"])
        df[f"log_mid_ret_skew_{window_seconds}s"] = df["log_mid_ret"].rolling(
            window,
            min_periods=min_periods,
        ).skew()

    volatility_window = int(config.volatility_gate_window_seconds)
    mean_reversion_window = int(config.mean_reversion_window_seconds)
    df[f"rv_{volatility_window}s_bps"] = 1e4 * df[f"mid_rv_roll_{volatility_window}s"]
    df[f"mid_ma_{mean_reversion_window}s"] = df["mid"].rolling(
        f"{mean_reversion_window}s",
        min_periods=_min_periods_for_window(mean_reversion_window),
    ).mean()
    df[f"mid_vs_ma_{mean_reversion_window}s_bps"] = 1e4 * safe_divide_array(
        (df["mid"] - df[f"mid_ma_{mean_reversion_window}s"]).to_numpy(dtype=float),
        df[f"mid_ma_{mean_reversion_window}s"].to_numpy(dtype=float),
    )
    df["rv_ratio_60_120"] = safe_divide_array(
        df["mid_rv_roll_60s"].to_numpy(dtype=float),
        df["mid_rv_roll_120s"].to_numpy(dtype=float),
    )
    df["rv_ratio_120_300"] = safe_divide_array(
        df["mid_rv_roll_120s"].to_numpy(dtype=float),
        df["mid_rv_roll_300s"].to_numpy(dtype=float),
    )
    df["spread_rv_ratio_120s"] = safe_divide_array(
        df["spread_bps"].to_numpy(dtype=float),
        df[f"rv_{volatility_window}s_bps"].to_numpy(dtype=float),
    )
    df["spread_depth_stress_5"] = safe_divide_array(
        df["spread_bps"].to_numpy(dtype=float),
        df["total_depth_5"].to_numpy(dtype=float),
    )
    df["depth_pressure_vol_scaled"] = safe_divide_array(
        df["book_pressure_1"].to_numpy(dtype=float),
        df[f"rv_{volatility_window}s_bps"].to_numpy(dtype=float),
    )

    for lookback_seconds in (60, 120, 300):
        df[f"momentum_{lookback_seconds}s_bps"] = _time_offset_bps(timestamps, mid_values, lookback_seconds)
        df[f"trade_vwap_gap_{lookback_seconds}s_bps"] = df[f"trade_vwap_edge_{lookback_seconds}s_bps"]

    seconds_of_day = ((df["timestampms"] // 1000) % 86400).astype(float)
    df["tod_sin_daily"] = np.sin(2.0 * np.pi * seconds_of_day / 86400.0)
    df["tod_cos_daily"] = np.cos(2.0 * np.pi * seconds_of_day / 86400.0)

    return _finalize_feature_frame(df)


def add_asymmetric_targets(
    feature_frame: pd.DataFrame,
    horizon_seconds: float,
) -> pd.DataFrame:
    """Create raw long and short asymmetric target variables in bps.

    Long and short labels deliberately use different reference prices:

    - long target: future mid versus current best bid,
    - short target: current best ask versus future mid.

    That mirrors the strategy's passive-entry / aggressive-exit asymmetry.
    """
    df = feature_frame
    timestamps = df["timestampms"].to_numpy(dtype=np.int64)
    best_bids = df["best_bid"].to_numpy(dtype=float)
    best_asks = df["best_ask"].to_numpy(dtype=float)
    horizon_ms = int(round(float(horizon_seconds) * 1000.0))
    future_lookup = timestamps + horizon_ms
    # ``searchsorted`` finds the first snapshot at or after the horizon so the
    # label is defined in event time without assuming perfectly regular spacing.
    future_index = np.searchsorted(timestamps, future_lookup, side="left")
    valid = future_index < len(df)
    future_mid = np.full(len(df), np.nan, dtype=float)
    future_mid[valid] = df["mid"].to_numpy(dtype=float)[future_index[valid]]

    df["future_mid"] = future_mid
    df["future_mid_return_bps"] = 1e4 * safe_divide_array(
        future_mid - df["mid"].to_numpy(dtype=float),
        df["mid"].to_numpy(dtype=float),
    )
    df["target_long_bps"] = 1e4 * safe_divide_array(future_mid - best_bids, best_bids)
    df["target_short_bps"] = 1e4 * safe_divide_array(best_asks - future_mid, best_asks)
    return df


def get_feature_columns(feature_frame: pd.DataFrame) -> list[str]:
    """Return numeric model features excluding identifiers and targets.

    The returned list is intentionally broad. A later filtering pass in the
    modeling layer removes known unstable raw-price and time-of-day columns.
    """
    excluded = {
        "timestampms",
        "seq",
        "event_index",
        "future_mid",
        "future_mid_return_bps",
        "target_long_bps",
        "target_short_bps",
    }
    return [
        column
        for column in feature_frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(feature_frame[column])
    ]


def build_feature_matrix(events: pd.DataFrame, config: FrameworkConfig) -> FeatureBuildArtifacts:
    """Reconstruct the order book sequentially and emit event-driven model features.

    Implementation notes:

    - the loop walks the parquet row by row in strict timestamp/sequence order,
    - rolling accumulators are updated online to preserve live semantics,
    - snapshots are emitted on a time gate but only after the book is valid,
    - vectorized trailing features and forward labels are added after the
      serial reconstruction phase.
    """
    depth_levels = tuple(sorted(set(config.depth_levels)))
    max_depth_level = max(depth_levels)
    rolling_window_ms = {int(window): int(window * 1000) for window in config.rolling_windows_seconds}

    trade_buy = {window: RollingSumWindow(window_ms) for window, window_ms in rolling_window_ms.items()}
    trade_sell = {window: RollingSumWindow(window_ms) for window, window_ms in rolling_window_ms.items()}
    trade_notional = {window: RollingSumWindow(window_ms) for window, window_ms in rolling_window_ms.items()}
    trade_count = {window: RollingSumWindow(window_ms) for window, window_ms in rolling_window_ms.items()}
    passive_bid = {window: RollingSumWindow(window_ms) for window, window_ms in rolling_window_ms.items()}
    passive_ask = {window: RollingSumWindow(window_ms) for window, window_ms in rolling_window_ms.items()}
    book_updates = {window: RollingSumWindow(window_ms) for window, window_ms in rolling_window_ms.items()}
    place_count = {window: RollingSumWindow(window_ms) for window, window_ms in rolling_window_ms.items()}
    cancel_count = {window: RollingSumWindow(window_ms) for window, window_ms in rolling_window_ms.items()}

    timestamps = events["ts"].to_numpy(dtype=np.int64)
    sequences = events["seq"].to_numpy(dtype=np.int64)
    action_codes = (
        events["action_code"].to_numpy(dtype=np.int8, copy=False)
        if "action_code" in events.columns
        else encode_category_codes(events["action"], ACTION_LABELS)
    )
    side_codes = (
        events["side_code"].to_numpy(dtype=np.int8, copy=False)
        if "side_code" in events.columns
        else encode_category_codes(events["side"], SIDE_LABELS)
    )
    prices = events["price"].to_numpy(copy=False)
    amounts = events["amount"].to_numpy(copy=False)
    remaining = events["remaining"].to_numpy(copy=False)

    book = LocalLimitOrderBook()
    rows: list[dict[str, float]] = []
    next_snapshot_ts: int | None = None

    for event_index in tqdm(range(len(events)), desc="Building features", unit="event"):
        timestamp_ms = int(timestamps[event_index])
        seq = int(sequences[event_index])
        action_code = int(action_codes[event_index])
        side_code = int(side_codes[event_index])
        action = ACTION_LABELS[action_code] if action_code >= 0 else ""
        side = SIDE_LABELS[side_code] if side_code >= 0 else ""
        price = float(prices[event_index])
        amount = float(amounts[event_index])
        remaining_size = float(remaining[event_index]) if not np.isnan(remaining[event_index]) else np.nan

        # Aggressive trade flow is tracked separately from passive book updates
        # because both matter for later toxicity, imbalance, and survival-style
        # liquidity features.
        if action_code == ACTION_TRADE:
            if side_code == SIDE_BUY:
                for accumulator in trade_buy.values():
                    accumulator.add(timestamp_ms, amount)
            elif side_code == SIDE_SELL:
                for accumulator in trade_sell.values():
                    accumulator.add(timestamp_ms, amount)
            for accumulator in trade_notional.values():
                accumulator.add(timestamp_ms, amount * price)
            for accumulator in trade_count.values():
                accumulator.add(timestamp_ms, 1.0)
        elif action_code == ACTION_PLACE:
            for accumulator in place_count.values():
                accumulator.add(timestamp_ms, 1.0)
        elif action_code == ACTION_CANCEL:
            for accumulator in cancel_count.values():
                accumulator.add(timestamp_ms, 1.0)

        # The LOB engine returns the visible size change so passive flow can be
        # accumulated without replaying the full book state each time.
        delta = book.apply_event(action=action, side=side, price=price, remaining=remaining_size)
        if delta.is_book_event:
            target_flow = passive_bid if side_code == SIDE_BID else passive_ask
            for accumulator in target_flow.values():
                accumulator.add(timestamp_ms, delta.delta)
            for accumulator in book_updates.values():
                accumulator.add(timestamp_ms, 1.0)

        # Snapshot emission is event-driven but throttled by a timestamp gate to
        # keep the model matrix manageable and the backtest signal cadence clear.
        if next_snapshot_ts is None:
            next_snapshot_ts = timestamp_ms
        if timestamp_ms < next_snapshot_ts:
            continue
        if not book.is_valid():
            next_snapshot_ts = timestamp_ms + int(config.snapshot_interval_ms)
            continue

        row = _base_snapshot_row(
            timestamp_ms=timestamp_ms,
            seq=seq,
            event_index=event_index,
            book=book,
            trade_buy=trade_buy,
            trade_sell=trade_sell,
            trade_notional=trade_notional,
            trade_count=trade_count,
            passive_bid=passive_bid,
            passive_ask=passive_ask,
            book_updates=book_updates,
            place_count=place_count,
            cancel_count=cancel_count,
            depth_levels=depth_levels,
            max_depth_level=max_depth_level,
        )
        rows.append(row)
        next_snapshot_ts = timestamp_ms + int(config.snapshot_interval_ms)

    feature_frame = pd.DataFrame(rows)
    if feature_frame.empty:
        raise ValueError("Feature builder produced no valid snapshots. Check the input data and config.")

    feature_frame = _add_vectorized_features(feature_frame, config=config)
    feature_frame = add_asymmetric_targets(
        feature_frame,
        horizon_seconds=config.prediction_horizon_seconds,
    )
    feature_frame = _finalize_feature_frame(feature_frame)
    feature_columns = get_feature_columns(feature_frame)
    return FeatureBuildArtifacts(feature_frame=feature_frame, feature_columns=feature_columns)
