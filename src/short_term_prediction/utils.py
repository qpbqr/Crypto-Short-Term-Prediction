"""Shared numerical and file-system helpers.

These helpers are kept deliberately small so the core research logic in the
other modules remains readable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EPS = 1e-12
ACTION_LABELS = ("INITIAL_SNAPSHOT", "PLACE", "CANCEL", "TRADE", "FILL_UPDATE")
SIDE_LABELS = ("BID", "ASK", "BUY", "SELL")


def ensure_dir(path: str | Path) -> Path:
    """Create a directory when needed and return it as a ``Path``."""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Return ``numerator / denominator`` with a deterministic fallback near zero."""
    if abs(float(denominator)) <= EPS:
        return float(default)
    return float(numerator) / float(denominator)


def safe_divide_array(numerator: np.ndarray, denominator: np.ndarray, default: float = 0.0) -> np.ndarray:
    """Elementwise division with a fixed fallback where the denominator is near zero."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    out = np.full(np.broadcast_shapes(numerator.shape, denominator.shape), default, dtype=float)
    return np.divide(numerator, denominator, out=out, where=np.abs(denominator) > EPS)


def encode_category_codes(series: pd.Series, categories: tuple[str, ...]) -> np.ndarray:
    """Encode a categorical-like series into compact integer codes."""
    return pd.Categorical(series, categories=categories).codes.astype(np.int8, copy=False)


def slope_from_levels(levels: list[tuple[float, float]]) -> float:
    """Measure how quickly displayed depth accumulates away from the touch."""
    if len(levels) <= 1:
        return 0.0

    base_price = float(levels[0][0])
    weighted_sizes: list[float] = []
    for price, size in levels[1:]:
        distance = abs(float(price) - base_price)
        if distance > EPS:
            weighted_sizes.append(float(size) / distance)
    if not weighted_sizes:
        return 0.0
    return float(np.mean(weighted_sizes))


def max_drawdown_from_equity(equity_curve: np.ndarray) -> float:
    """Compute the worst peak-to-trough drawdown on an equity curve."""
    equity_curve = np.asarray(equity_curve, dtype=float)
    if equity_curve.size == 0:
        return np.nan
    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = safe_divide_array(equity_curve - running_peak, running_peak)
    return float(np.min(drawdowns))


def annualized_information_ratio(equity_series: pd.Series) -> float:
    """Annualize the information ratio from a 1-second equity series."""
    if equity_series.empty:
        return np.nan
    returns = equity_series.pct_change().dropna()
    if returns.empty:
        return np.nan
    std = float(returns.std(ddof=0))
    if std <= EPS:
        return np.nan
    seconds_per_year = 365.0 * 24.0 * 60.0 * 60.0
    return float(returns.mean() / std * np.sqrt(seconds_per_year))


def json_dump(payload: dict[str, Any], path: str | Path) -> None:
    """Write JSON to disk with stable formatting."""
    path_obj = Path(path)
    path_obj.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
