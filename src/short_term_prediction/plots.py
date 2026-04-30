"""Visualization helpers for backtest results.

The plots are intentionally simple and file-based so long runs can complete in
headless environments and still leave behind inspectable artifacts.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def _ordered_fold_labels(frame: pd.DataFrame) -> list[str]:
    """Return fold labels in numeric order when fold metadata is present."""
    if "fold" not in frame.columns or frame["fold"].nunique(dropna=True) <= 1:
        return ["default"]
    order_frame = frame[["fold", "fold_number"]].drop_duplicates()
    order_frame["fold_number"] = order_frame["fold_number"].fillna(float("inf"))
    order_frame = order_frame.sort_values(["fold_number", "fold"], ignore_index=True)
    return order_frame["fold"].astype(str).tolist()


def _subplot_shape(n_panels: int) -> tuple[int, int]:
    """Choose a compact subplot grid for the requested panel count."""
    if n_panels <= 1:
        return 1, 1
    if n_panels == 2:
        return 1, 2
    if n_panels <= 4:
        return 2, 2
    rows = (n_panels + 1) // 2
    return rows, 2


def _fold_state_frame(state_df: pd.DataFrame, fold_label: str) -> pd.DataFrame:
    """Return the state slice for one fold, or the full frame for single runs."""
    if "fold" not in state_df.columns or fold_label == "default":
        return state_df
    return state_df[state_df["fold"] == fold_label]


def _fold_trade_frame(trade_df: pd.DataFrame, fold_label: str) -> pd.DataFrame:
    """Return the trade slice for one fold, or the full frame for single runs."""
    if trade_df.empty or "fold" not in trade_df.columns or fold_label == "default":
        return trade_df
    return trade_df[trade_df["fold"] == fold_label]


def _fold_title(base_title: str, fold_label: str) -> str:
    """Build a fold-aware panel title."""
    return base_title if fold_label == "default" else f"{base_title} ({fold_label.replace('_', ' ').title()})"


def _plot_pnl_and_mid_axis(ax_left: plt.Axes, state_df: pd.DataFrame, title: str) -> None:
    """Render one PnL-vs-mid panel."""
    plot_df = state_df.sort_values("timestampms").drop_duplicates("timestampms", keep="last").copy()
    plot_df["dt"] = pd.to_datetime(plot_df["timestampms"], unit="ms")

    ax_left.plot(plot_df["dt"], plot_df["total_pnl"], color="tab:blue", linewidth=1.5)
    ax_left.set_ylabel("PnL (USD)", color="tab:blue")
    ax_left.tick_params(axis="y", labelcolor="tab:blue")
    ax_left.grid(True, alpha=0.25)

    ax_right = ax_left.twinx()
    ax_right.plot(plot_df["dt"], plot_df["mid"], color="tab:orange", linewidth=1.0, alpha=0.75)
    ax_right.set_ylabel("BTC Mid", color="tab:orange")
    ax_right.tick_params(axis="y", labelcolor="tab:orange")

    ax_left.set_title(title)
    ax_left.set_xlabel("Time")


def plot_pnl_and_mid(state_df: pd.DataFrame, output_path: str) -> None:
    """Plot cumulative PnL against the BTC mid-price."""
    if state_df.empty:
        return

    fold_labels = _ordered_fold_labels(state_df)
    rows, cols = _subplot_shape(len(fold_labels))
    fig, axes = plt.subplots(rows, cols, figsize=(14 * cols, 6 * rows), squeeze=False)
    axes_flat = axes.reshape(-1)

    for axis, fold_label in zip(axes_flat, fold_labels):
        fold_state = _fold_state_frame(state_df, fold_label)
        _plot_pnl_and_mid_axis(axis, fold_state, _fold_title("Cumulative PnL vs BTC Mid-Price", fold_label))

    for axis in axes_flat[len(fold_labels) :]:
        axis.set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_execution_axis(ax: plt.Axes, state_df: pd.DataFrame, trade_df: pd.DataFrame, title: str) -> None:
    """Render one execution scatter panel."""
    plot_df = state_df.sort_values("timestampms").drop_duplicates("timestampms", keep="last").copy()
    plot_df["dt"] = pd.to_datetime(plot_df["timestampms"], unit="ms")
    ax.plot(plot_df["dt"], plot_df["mid"], color="0.35", linewidth=1.0, label="BTC Mid")

    if not trade_df.empty:
        trade_plot = trade_df.copy()
        trade_plot["entry_dt"] = pd.to_datetime(trade_plot["entry_timestampms"], unit="ms")
        trade_plot["exit_dt"] = pd.to_datetime(trade_plot["exit_timestampms"], unit="ms")
        ax.scatter(trade_plot["entry_dt"], trade_plot["entry_price"], color="tab:green", s=18, label="Buy Fill", zorder=3)
        ax.scatter(trade_plot["exit_dt"], trade_plot["exit_price"], color="tab:red", s=18, label="Sell Exit", zorder=3)

    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")


def plot_execution_scatter(state_df: pd.DataFrame, trade_df: pd.DataFrame, output_path: str) -> None:
    """Plot buy and sell execution points on top of the mid-price curve."""
    if state_df.empty:
        return

    fold_labels = _ordered_fold_labels(state_df)
    rows, cols = _subplot_shape(len(fold_labels))
    fig, axes = plt.subplots(rows, cols, figsize=(14 * cols, 6 * rows), squeeze=False)
    axes_flat = axes.reshape(-1)

    for axis, fold_label in zip(axes_flat, fold_labels):
        fold_state = _fold_state_frame(state_df, fold_label)
        fold_trade = _fold_trade_frame(trade_df, fold_label)
        _plot_execution_axis(axis, fold_state, fold_trade, _fold_title("Buy/Sell Executions on Mid-Price", fold_label))

    for axis in axes_flat[len(fold_labels) :]:
        axis.set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_inventory_axis(ax_left: plt.Axes, state_df: pd.DataFrame, title: str) -> None:
    """Render one inventory and equity panel."""
    plot_df = state_df.sort_values("timestampms").drop_duplicates("timestampms", keep="last").copy()
    plot_df["dt"] = pd.to_datetime(plot_df["timestampms"], unit="ms")

    ax_left.step(plot_df["dt"], plot_df["quantity"], where="post", color="tab:green", linewidth=1.5)
    ax_left.set_ylabel("BTC Inventory", color="tab:green")
    ax_left.tick_params(axis="y", labelcolor="tab:green")
    ax_left.grid(True, alpha=0.25)

    ax_right = ax_left.twinx()
    ax_right.plot(plot_df["dt"], plot_df["total_equity"], color="tab:blue", linewidth=1.0, alpha=0.8)
    ax_right.set_ylabel("Equity (USD)", color="tab:blue")
    ax_right.tick_params(axis="y", labelcolor="tab:blue")

    ax_left.set_title(title)
    ax_left.set_xlabel("Time")


def plot_inventory_timeseries(state_df: pd.DataFrame, output_path: str) -> None:
    """Plot inventory and equity through the test period."""
    if state_df.empty:
        return

    fold_labels = _ordered_fold_labels(state_df)
    rows, cols = _subplot_shape(len(fold_labels))
    fig, axes = plt.subplots(rows, cols, figsize=(14 * cols, 6 * rows), squeeze=False)
    axes_flat = axes.reshape(-1)

    for axis, fold_label in zip(axes_flat, fold_labels):
        fold_state = _fold_state_frame(state_df, fold_label)
        _plot_inventory_axis(axis, fold_state, _fold_title("Inventory and Equity Through Test", fold_label))

    for axis in axes_flat[len(fold_labels) :]:
        axis.set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
