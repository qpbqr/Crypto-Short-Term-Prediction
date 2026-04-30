"""Event-driven live-style backtester for asymmetric model scores.

This simulator intentionally preserves live constraints:

- signals are consumed in timestamp/sequence order,
- entry is passive at the best bid,
- fills occur only when actual sell trades hit the resting bid,
- exit is aggressive at the best ask,
- and only one long position may be open at a time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from .config import FrameworkConfig
from .data import iter_event_batches_arrow
from .lob import LocalLimitOrderBook
from .utils import ACTION_LABELS, SIDE_LABELS, encode_category_codes

EPS = 1e-12
ACTION_TRADE = ACTION_LABELS.index("TRADE")
SIDE_SELL = SIDE_LABELS.index("SELL")

TRADE_LOG_COLUMNS = [
    "entry_timestampms",
    "exit_timestampms",
    "entry_event_index",
    "exit_event_index",
    "entry_price",
    "exit_price",
    "entry_mid",
    "exit_mid",
    "quantity",
    "predicted_score_at_entry",
    "predicted_score_at_exit",
    "gross_realized_bps",
    "realized_bps",
    "notional_in",
    "notional_out",
    "pnl",
    "return_pct",
    "holding_time_seconds",
    "exit_reason",
    "won",
]

QUOTE_LOG_COLUMNS = [
    "timestampms",
    "seq",
    "event_index",
    "quote_action",
    "active_bid_quote",
    "long_signal_score",
    "short_signal_score",
    "best_bid",
    "best_ask",
    "mid",
    "entry_signal_threshold",
    "effective_exit_threshold",
    "holding_time_seconds",
]


@dataclass(slots=True)
class ActiveBidQuote:
    """Represents one live passive buy quote resting at the best bid."""

    price: float
    timestampms: int
    seq: int
    signal_score: float
    threshold: float


def _build_state_row(
    timestampms: int,
    seq: int,
    event_index: int,
    event_type: str,
    best_bid: float | None,
    best_ask: float | None,
    mid: float | None,
    cash: float,
    quantity: float,
    realized_pnl: float,
    active_quote: ActiveBidQuote | None,
    long_signal_score: float | None,
    short_signal_score: float | None,
    effective_exit_threshold: float | None,
    holding_time_seconds: float | None,
    initial_cash: float,
) -> dict[str, float | str]:
    """Create one backtest state observation.

    The state log is later used for both performance analytics and plots, so it
    records both trading state and contemporaneous market state.
    """
    mark_mid = float(mid) if mid is not None else np.nan
    total_equity = cash + quantity * (mark_mid if np.isfinite(mark_mid) else 0.0)
    return {
        "timestampms": int(timestampms),
        "seq": int(seq),
        "event_index": int(event_index),
        "event_type": event_type,
        "best_bid": np.nan if best_bid is None else float(best_bid),
        "best_ask": np.nan if best_ask is None else float(best_ask),
        "mid": mark_mid,
        "cash": float(cash),
        "quantity": float(quantity),
        "realized_pnl": float(realized_pnl),
        "total_equity": float(total_equity),
        "total_pnl": float(total_equity - initial_cash),
        "active_bid_quote": np.nan if active_quote is None else float(active_quote.price),
        "long_signal_score": np.nan if long_signal_score is None else float(long_signal_score),
        "short_signal_score": np.nan if short_signal_score is None else float(short_signal_score),
        "effective_exit_threshold": np.nan if effective_exit_threshold is None else float(effective_exit_threshold),
        "holding_time_seconds": np.nan if holding_time_seconds is None else float(holding_time_seconds),
    }


def _effective_exit_threshold(
    base_threshold: float,
    holding_time_seconds: float,
    inventory_lean: float,
    time_decay_start_seconds: float,
    max_hold_seconds: float,
    terminal_threshold: float,
) -> float:
    """Compute the risk-adjusted exit hurdle for an open long position.

    The exit hurdle starts from the calibrated short threshold, is leaned down
    by inventory pressure, and then decays toward zero as the max-hold deadline
    approaches.
    """
    leaned_threshold = base_threshold * (1.0 - inventory_lean)
    if holding_time_seconds <= time_decay_start_seconds:
        return float(max(leaned_threshold, 0.0))
    if holding_time_seconds >= max_hold_seconds:
        return 0.0

    decay_span = max(max_hold_seconds - time_decay_start_seconds, EPS)
    remaining_fraction = max(max_hold_seconds - holding_time_seconds, 0.0) / decay_span
    return float(max(leaned_threshold * remaining_fraction, 0.0))


def _close_trade(
    timestampms: int,
    seq: int,
    event_index: int,
    exit_price: float,
    exit_mid: float | None,
    exit_signal_score: float | None,
    exit_reason: str,
    cash: float,
    realized_pnl: float,
    quantity: float,
    open_trade: dict[str, float],
    fee_rate: float,
) -> tuple[float, float, dict[str, float], dict[str, float | str]]:
    """Close the active long position and return updated cash, PnL, and trade/state rows."""
    exit_notional = quantity * float(exit_price)
    exit_fee = exit_notional * fee_rate
    exit_value = exit_notional - exit_fee
    new_cash = cash + exit_value
    trade_pnl = exit_value - float(open_trade["entry_cost"])
    new_realized_pnl = realized_pnl + trade_pnl
    holding_time_seconds = (float(timestampms) - float(open_trade["entry_timestampms"])) / 1000.0
    gross_realized_bps = (float(exit_price) / float(open_trade["entry_price"]) - 1.0) * 1e4
    realized_bps = trade_pnl / float(open_trade["entry_cost"]) * 1e4 if open_trade["entry_cost"] > 0.0 else np.nan

    trade_row = {
        "entry_timestampms": open_trade["entry_timestampms"],
        "exit_timestampms": float(timestampms),
        "entry_event_index": open_trade["entry_event_index"],
        "exit_event_index": float(event_index),
        "entry_price": open_trade["entry_price"],
        "exit_price": float(exit_price),
        "entry_mid": open_trade["entry_mid"],
        "exit_mid": float(exit_mid) if exit_mid is not None else np.nan,
        "quantity": quantity,
        "predicted_score_at_entry": open_trade["predicted_score_at_entry"],
        "predicted_score_at_exit": np.nan if exit_signal_score is None else float(exit_signal_score),
        "gross_realized_bps": gross_realized_bps,
        "realized_bps": realized_bps,
        "notional_in": float(open_trade["entry_cost"]),
        "notional_out": exit_value,
        "pnl": trade_pnl,
        "return_pct": trade_pnl / float(open_trade["entry_cost"]) if open_trade["entry_cost"] > 0.0 else np.nan,
        "holding_time_seconds": holding_time_seconds,
        "exit_reason": exit_reason,
        "won": float(trade_pnl > 0.0),
    }
    state_row = {
        "timestampms": int(timestampms),
        "seq": int(seq),
        "event_index": int(event_index),
        "event_type": "sell_exit" if exit_reason == "signal" else "forced_exit",
        "best_bid": np.nan,
        "best_ask": np.nan,
        "mid": np.nan if exit_mid is None else float(exit_mid),
        "cash": float(new_cash),
        "quantity": 0.0,
        "realized_pnl": float(new_realized_pnl),
        "total_equity": float(new_cash),
        "total_pnl": np.nan,
        "active_bid_quote": np.nan,
        "long_signal_score": np.nan,
        "short_signal_score": np.nan if exit_signal_score is None else float(exit_signal_score),
        "effective_exit_threshold": np.nan,
        "holding_time_seconds": holding_time_seconds,
    }
    return new_cash, new_realized_pnl, trade_row, state_row


class _BacktestRunner:
    """Stateful event-by-event simulator reusable across input sources."""

    def __init__(
        self,
        signal_frame: pd.DataFrame,
        config: FrameworkConfig,
        signal_thresholds: dict[str, dict[str, float]] | None = None,
    ) -> None:
        if signal_frame.empty:
            raise ValueError("Signal frame is empty; nothing to backtest.")

        signal_frame = signal_frame.sort_values(["event_index", "seq"]).reset_index(drop=True)
        self.signal_event_index = signal_frame["event_index"].to_numpy(dtype=np.int64)
        self.signal_timestamp = signal_frame["timestampms"].to_numpy(dtype=np.int64)
        self.signal_seq = signal_frame["seq"].to_numpy(dtype=np.int64)
        long_score_column = next(
            column for column in ("pred_long_prob", "pred_long_score", "pred_long_bps") if column in signal_frame.columns
        )
        short_score_column = next(
            column for column in ("pred_short_prob", "pred_short_score", "pred_short_bps") if column in signal_frame.columns
        )
        self.long_scores = signal_frame[long_score_column].to_numpy(dtype=float)
        self.short_scores = signal_frame[short_score_column].to_numpy(dtype=float)
        self.entry_enabled = bool(
            (signal_thresholds or {}).get(
                "entry",
                (signal_thresholds or {}).get(
                    "long",
                    {"enabled": signal_frame["entry_signal_enabled"].iloc[0] if "entry_signal_enabled" in signal_frame.columns else 1},
                ),
            ).get("enabled", 1)
        )
        self.exit_enabled = bool(
            (signal_thresholds or {}).get(
                "short",
                {"enabled": signal_frame["exit_signal_enabled"].iloc[0] if "exit_signal_enabled" in signal_frame.columns else 1},
            ).get("enabled", 1)
        )
        self.entry_threshold = float(
            (signal_thresholds or {}).get(
                "entry",
                (signal_thresholds or {}).get(
                    "long",
                    {
                        "threshold": signal_frame["entry_signal_threshold"].iloc[0]
                        if "entry_signal_threshold" in signal_frame.columns
                        else config.buy_signal_threshold_bps
                    },
                ),
            )["threshold"]
        )
        self.exit_threshold = float(
            (signal_thresholds or {}).get(
                "short",
                {
                    "threshold": signal_frame["exit_signal_threshold"].iloc[0]
                    if "exit_signal_threshold" in signal_frame.columns
                    else config.sell_signal_threshold_bps
                },
            )["threshold"]
        )

        self.config = config
        self.book = LocalLimitOrderBook()
        self.signal_pointer = 0
        self.first_signal_event = int(self.signal_event_index[0])
        self.cash = float(config.initial_cash)
        self.quantity = 0.0
        self.realized_pnl = 0.0
        self.active_quote: ActiveBidQuote | None = None
        self.open_trade: dict[str, float] | None = None
        self.last_best_bid: float | None = None
        self.last_best_ask: float | None = None
        self.last_mid: float | None = None
        self.last_timestampms: int | None = None
        self.last_seq: int | None = None
        self.last_event_index: int | None = None

        self.state_rows: list[dict[str, float | str]] = []
        self.trade_rows: list[dict[str, float]] = []
        self.quote_rows: list[dict[str, float | str]] = []

    def process_event(
        self,
        event_index: int,
        timestampms: int,
        seq: int,
        action_code: int,
        side_code: int,
        price: float,
        remaining_size: float,
    ) -> None:
        """Advance the simulator by one normalized tape event."""
        self.last_timestampms = int(timestampms)
        self.last_seq = int(seq)
        self.last_event_index = int(event_index)

        if (
            event_index >= self.first_signal_event
            and self.active_quote is not None
            and self.quantity <= EPS
            and action_code == ACTION_TRADE
            and side_code == SIDE_SELL
            and price <= self.active_quote.price + EPS
        ):
            fill_price = float(self.active_quote.price)
            self.quantity = self.cash / (fill_price * (1.0 + self.config.fee_rate))
            entry_notional = self.quantity * fill_price
            entry_fee = entry_notional * self.config.fee_rate
            entry_cost = entry_notional + entry_fee
            self.cash = max(self.cash - entry_cost, 0.0)
            self.open_trade = {
                "entry_timestampms": float(timestampms),
                "entry_seq": float(seq),
                "entry_event_index": float(event_index),
                "entry_price": fill_price,
                "entry_mid": float(self.last_mid) if self.last_mid is not None else np.nan,
                "entry_quantity": self.quantity,
                "entry_cost": entry_cost,
                "predicted_score_at_entry": self.active_quote.signal_score,
            }
            self.state_rows.append(
                _build_state_row(
                    timestampms=timestampms,
                    seq=seq,
                    event_index=event_index,
                    event_type="buy_fill",
                    best_bid=self.last_best_bid,
                    best_ask=self.last_best_ask,
                    mid=self.last_mid,
                    cash=self.cash,
                    quantity=self.quantity,
                    realized_pnl=self.realized_pnl,
                    active_quote=self.active_quote,
                    long_signal_score=self.active_quote.signal_score,
                    short_signal_score=None,
                    effective_exit_threshold=None,
                    holding_time_seconds=0.0,
                    initial_cash=self.config.initial_cash,
                )
            )
            self.active_quote = None

        action = ACTION_LABELS[action_code] if action_code >= 0 else ""
        side = SIDE_LABELS[side_code] if side_code >= 0 else ""
        self.book.apply_event(action=action, side=side, price=price, remaining=remaining_size)
        if self.book.is_valid():
            self.last_best_bid = float(self.book.best_bid())
            self.last_best_ask = float(self.book.best_ask())
            self.last_mid = float(self.book.mid_price())

        if self.quantity > EPS and self.open_trade is not None and self.last_best_ask is not None:
            holding_time_seconds = (float(timestampms) - float(self.open_trade["entry_timestampms"])) / 1000.0
            if holding_time_seconds >= float(self.config.max_hold_seconds):
                self.cash, self.realized_pnl, trade_row, state_row = _close_trade(
                    timestampms=timestampms,
                    seq=seq,
                    event_index=event_index,
                    exit_price=float(self.last_best_ask),
                    exit_mid=self.last_mid,
                    exit_signal_score=None,
                    exit_reason="max_hold",
                    cash=self.cash,
                    realized_pnl=self.realized_pnl,
                    quantity=self.quantity,
                    open_trade=self.open_trade,
                    fee_rate=self.config.fee_rate,
                )
                self.quantity = 0.0
                self.open_trade = None
                state_row["best_bid"] = np.nan if self.last_best_bid is None else float(self.last_best_bid)
                state_row["best_ask"] = np.nan if self.last_best_ask is None else float(self.last_best_ask)
                state_row["total_pnl"] = float(state_row["total_equity"] - self.config.initial_cash)
                self.trade_rows.append(trade_row)
                self.state_rows.append(state_row)

        if event_index < self.first_signal_event:
            return

        while self.signal_pointer < len(self.signal_event_index) and self.signal_event_index[self.signal_pointer] == event_index:
            self._process_signal_at_current_event(event_index=event_index)

    def _process_signal_at_current_event(self, event_index: int) -> None:
        """Consume the next model signal aligned to the current event index."""
        current_long = float(self.long_scores[self.signal_pointer])
        current_short = float(self.short_scores[self.signal_pointer])
        current_mid = self.last_mid
        current_bid = self.last_best_bid
        current_ask = self.last_best_ask
        quote_action = "none"
        holding_time_seconds = None if self.open_trade is None else (
            float(self.signal_timestamp[self.signal_pointer]) - float(self.open_trade["entry_timestampms"])
        ) / 1000.0
        effective_exit_threshold = None if holding_time_seconds is None else _effective_exit_threshold(
            base_threshold=self.exit_threshold,
            holding_time_seconds=holding_time_seconds,
            inventory_lean=float(self.config.inventory_lean),
            time_decay_start_seconds=float(self.config.time_decay_start_seconds),
            max_hold_seconds=float(self.config.max_hold_seconds),
            terminal_threshold=float(self.config.round_trip_fee_bps),
        )

        if self.quantity <= EPS:
            if (
                self.entry_enabled
                and np.isfinite(current_long)
                and current_bid is not None
                and current_long >= self.entry_threshold
                and (not np.isfinite(current_short) or current_long >= current_short + float(self.config.entry_score_buffer))
            ):
                refreshed_quote = ActiveBidQuote(
                    price=float(current_bid),
                    timestampms=int(self.signal_timestamp[self.signal_pointer]),
                    seq=int(self.signal_seq[self.signal_pointer]),
                    signal_score=current_long,
                    threshold=self.entry_threshold,
                )
                quote_action = "set" if self.active_quote is None else "update"
                self.active_quote = refreshed_quote
            else:
                if self.active_quote is not None:
                    quote_action = "cancel"
                self.active_quote = None
        else:
            self.active_quote = None
            if (
                self.exit_enabled
                and np.isfinite(current_short)
                and current_ask is not None
                and effective_exit_threshold is not None
                and holding_time_seconds is not None
                and holding_time_seconds >= float(self.config.min_hold_seconds)
                and current_short >= effective_exit_threshold
                and current_short >= current_long
            ):
                self.cash, self.realized_pnl, trade_row, state_row = _close_trade(
                    timestampms=int(self.signal_timestamp[self.signal_pointer]),
                    seq=int(self.signal_seq[self.signal_pointer]),
                    event_index=event_index,
                    exit_price=float(current_ask),
                    exit_mid=current_mid,
                    exit_signal_score=current_short,
                    exit_reason="signal",
                    cash=self.cash,
                    realized_pnl=self.realized_pnl,
                    quantity=self.quantity,
                    open_trade=self.open_trade,
                    fee_rate=self.config.fee_rate,
                )
                self.quantity = 0.0
                self.open_trade = None
                state_row["best_bid"] = np.nan if current_bid is None else float(current_bid)
                state_row["best_ask"] = np.nan if current_ask is None else float(current_ask)
                state_row["long_signal_score"] = current_long
                state_row["effective_exit_threshold"] = effective_exit_threshold
                state_row["total_pnl"] = float(state_row["total_equity"] - self.config.initial_cash)
                self.trade_rows.append(trade_row)
                self.state_rows.append(state_row)

        self.quote_rows.append(
            {
                "timestampms": int(self.signal_timestamp[self.signal_pointer]),
                "seq": int(self.signal_seq[self.signal_pointer]),
                "event_index": int(event_index),
                "quote_action": quote_action,
                "active_bid_quote": np.nan if self.active_quote is None else float(self.active_quote.price),
                "long_signal_score": current_long,
                "short_signal_score": current_short,
                "best_bid": np.nan if current_bid is None else float(current_bid),
                "best_ask": np.nan if current_ask is None else float(current_ask),
                "mid": np.nan if current_mid is None else float(current_mid),
                "entry_signal_threshold": self.entry_threshold,
                "effective_exit_threshold": np.nan if effective_exit_threshold is None else float(effective_exit_threshold),
                "holding_time_seconds": np.nan if holding_time_seconds is None else float(holding_time_seconds),
            }
        )
        self.state_rows.append(
            _build_state_row(
                timestampms=int(self.signal_timestamp[self.signal_pointer]),
                seq=int(self.signal_seq[self.signal_pointer]),
                event_index=event_index,
                event_type="signal",
                best_bid=current_bid,
                best_ask=current_ask,
                mid=current_mid,
                cash=self.cash,
                quantity=self.quantity,
                realized_pnl=self.realized_pnl,
                active_quote=self.active_quote,
                long_signal_score=current_long,
                short_signal_score=current_short,
                effective_exit_threshold=effective_exit_threshold,
                holding_time_seconds=holding_time_seconds,
                initial_cash=self.config.initial_cash,
            )
        )
        self.signal_pointer += 1

    def finalize(self) -> dict[str, object]:
        """Close any residual position at the last processed ask and build outputs."""
        if (
            self.quantity > EPS
            and self.last_best_ask is not None
            and self.open_trade is not None
            and self.last_timestampms is not None
            and self.last_seq is not None
            and self.last_event_index is not None
        ):
            self.cash, self.realized_pnl, trade_row, state_row = _close_trade(
                timestampms=int(self.last_timestampms),
                seq=int(self.last_seq),
                event_index=int(self.last_event_index),
                exit_price=float(self.last_best_ask),
                exit_mid=self.last_mid,
                exit_signal_score=None,
                exit_reason="end_of_test",
                cash=self.cash,
                realized_pnl=self.realized_pnl,
                quantity=self.quantity,
                open_trade=self.open_trade,
                fee_rate=self.config.fee_rate,
            )
            self.trade_rows.append(trade_row)
            state_row["best_bid"] = np.nan if self.last_best_bid is None else float(self.last_best_bid)
            state_row["best_ask"] = np.nan if self.last_best_ask is None else float(self.last_best_ask)
            state_row["total_pnl"] = float(state_row["total_equity"] - self.config.initial_cash)
            self.state_rows.append(state_row)

        state_df = pd.DataFrame(self.state_rows).sort_values(["timestampms", "event_index", "seq"]).reset_index(drop=True)
        trade_df = pd.DataFrame(self.trade_rows, columns=TRADE_LOG_COLUMNS)
        quote_df = pd.DataFrame(self.quote_rows, columns=QUOTE_LOG_COLUMNS)
        return {
            "state_df": state_df,
            "trade_df": trade_df,
            "quote_df": quote_df,
        }


def run_event_driven_backtest(
    events: pd.DataFrame,
    signal_frame: pd.DataFrame,
    config: FrameworkConfig,
    signal_thresholds: dict[str, dict[str, float]] | None = None,
    show_progress: bool = True,
) -> dict[str, object]:
    """Replay the parquet event-by-event with passive bid entry and ask-side exit.

    ``signal_frame`` contains model outputs only for the holdout segment being
    traded. The raw event tape remains the execution source of truth.
    """
    runner = _BacktestRunner(signal_frame=signal_frame, config=config, signal_thresholds=signal_thresholds)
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
    remaining = events["remaining"].to_numpy(copy=False)

    with tqdm(total=len(events), desc="Backtesting", unit="event", disable=not show_progress) as progress:
        for event_index in range(len(events)):
            runner.process_event(
                event_index=event_index,
                timestampms=int(timestamps[event_index]),
                seq=int(sequences[event_index]),
                action_code=int(action_codes[event_index]),
                side_code=int(side_codes[event_index]),
                price=float(prices[event_index]),
                remaining_size=float(remaining[event_index]) if not np.isnan(remaining[event_index]) else np.nan,
            )
            progress.update(1)
    return runner.finalize()


def run_event_driven_backtest_from_parquet(
    data_path: str | Path,
    signal_frame: pd.DataFrame,
    config: FrameworkConfig,
    signal_thresholds: dict[str, dict[str, float]] | None = None,
    max_events: int | None = None,
    batch_size: int = 250_000,
    show_progress: bool = True,
) -> dict[str, object]:
    """Replay the parquet event-by-event without materializing the full tape."""
    runner = _BacktestRunner(signal_frame=signal_frame, config=config, signal_thresholds=signal_thresholds)
    parquet_file = pq.ParquetFile(data_path)
    total_events = int(max_events) if max_events is not None else int(parquet_file.metadata.num_rows)

    event_index = 0
    with tqdm(total=total_events, desc="Backtesting", unit="event", disable=not show_progress) as progress:
        for batch in iter_event_batches_arrow(data_path, max_events=max_events, batch_size=batch_size):
            batch_rows = len(batch["ts"])
            for batch_idx in range(batch_rows):
                runner.process_event(
                    event_index=event_index,
                    timestampms=int(batch["ts"][batch_idx]),
                    seq=int(batch["seq"][batch_idx]),
                    action_code=int(batch["action_code"][batch_idx]),
                    side_code=int(batch["side_code"][batch_idx]),
                    price=float(batch["price"][batch_idx]),
                    remaining_size=float(batch["remaining"][batch_idx]) if not np.isnan(batch["remaining"][batch_idx]) else np.nan,
                )
                event_index += 1
            progress.update(batch_rows)
    return runner.finalize()
