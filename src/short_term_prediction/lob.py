"""Local limit-order-book reconstruction.

The LOB engine is intentionally minimal: it tracks only the visible book state
needed for touch, depth, imbalance, slope, and microprice features. It does not
attempt exchange-specific queue position accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log

import numpy as np

from .utils import EPS, safe_div, slope_from_levels

BOOK_ACTIONS = {"INITIAL_SNAPSHOT", "PLACE", "CANCEL", "FILL_UPDATE"}


@dataclass(slots=True, frozen=True)
class BookDelta:
    """Delta emitted when a quote-side event updates the reconstructed book."""

    is_book_event: bool = False
    side: str = ""
    price: float = 0.0
    previous_size: float = 0.0
    new_size: float = 0.0
    delta: float = 0.0


class LocalLimitOrderBook:
    """Simple two-sided in-memory order book used by the serial event loop.

    The book consumes normalized event rows one at a time and exposes derived
    touch-level and multi-level summaries used by both features and backtesting.
    """

    def __init__(self) -> None:
        self.book: dict[str, dict[float, float]] = {"BID": {}, "ASK": {}}
        self._best_bid: float | None = None
        self._best_ask: float | None = None
        self._inside_initial_snapshot = False

    def apply_event(self, action: str, side: str, price: float, remaining: float | None) -> BookDelta:
        """Apply one book event and return the visible size delta at that level."""
        action = str(action).upper()
        side = str(side).upper()
        if action == "INITIAL_SNAPSHOT":
            if not self._inside_initial_snapshot:
                self.book = {"BID": {}, "ASK": {}}
                self._best_bid = None
                self._best_ask = None
                self._inside_initial_snapshot = True
        else:
            self._inside_initial_snapshot = False
        if action not in BOOK_ACTIONS or side not in self.book or remaining is None or np.isnan(remaining):
            return BookDelta()

        price = float(price)
        new_size = max(float(remaining), 0.0)
        previous_size = float(self.book[side].get(price, 0.0))
        delta = new_size - previous_size
        if new_size <= EPS:
            self.book[side].pop(price, None)
            self._refresh_best_if_needed(side=side, touched_price=price)
        else:
            self.book[side][price] = new_size
            self._promote_best_if_needed(side=side, touched_price=price)
        self.prune_crossed_book(anchor_side=side)
        return BookDelta(
            is_book_event=True,
            side=side,
            price=price,
            previous_size=previous_size,
            new_size=new_size,
            delta=delta,
        )

    def prune_crossed_book(self, anchor_side: str) -> None:
        """Drop stale opposite-side levels until the book is uncrossed again."""
        anchor_side = anchor_side.upper()
        while self._best_bid is not None and self._best_ask is not None:
            if self._best_ask > self._best_bid:
                return
            if anchor_side == "ASK":
                self.book["BID"].pop(self._best_bid, None)
                self._refresh_best("BID")
            else:
                self.book["ASK"].pop(self._best_ask, None)
                self._refresh_best("ASK")

    def best_bid(self) -> float | None:
        """Return the highest bid price currently displayed."""
        return self._best_bid

    def best_ask(self) -> float | None:
        """Return the lowest ask price currently displayed."""
        return self._best_ask

    def is_valid(self) -> bool:
        """A valid book must contain both sides with positive spread."""
        best_bid = self.best_bid()
        best_ask = self.best_ask()
        return best_bid is not None and best_ask is not None and best_ask > best_bid

    def mid_price(self) -> float | None:
        """Return the top-of-book mid price."""
        if not self.is_valid():
            return None
        return 0.5 * (self.best_bid() + self.best_ask())

    def spread(self) -> float | None:
        """Return the current quoted spread."""
        if not self.is_valid():
            return None
        return self.best_ask() - self.best_bid()

    def top_levels(self, side: str, levels: int) -> list[tuple[float, float]]:
        """Return the top ``levels`` quotes for one side of the book."""
        side = side.upper()
        if side == "BID":
            prices = sorted(self.book["BID"], reverse=True)[:levels]
            return [(price, self.book["BID"][price]) for price in prices]
        if side == "ASK":
            prices = sorted(self.book["ASK"])[:levels]
            return [(price, self.book["ASK"][price]) for price in prices]
        return []

    def total_depth(self, side: str, levels: int) -> float:
        """Return summed visible size across the requested number of levels."""
        return float(sum(size for _, size in self.top_levels(side, levels)))

    def _refresh_best(self, side: str) -> None:
        """Recompute the cached best price for the requested side."""
        if side == "BID":
            self._best_bid = max(self.book["BID"]) if self.book["BID"] else None
        else:
            self._best_ask = min(self.book["ASK"]) if self.book["ASK"] else None

    def _refresh_best_if_needed(self, side: str, touched_price: float) -> None:
        """Refresh the cached best level only when the touched price was the best."""
        if side == "BID":
            if self._best_bid is not None and abs(touched_price - self._best_bid) <= EPS:
                self._refresh_best("BID")
        else:
            if self._best_ask is not None and abs(touched_price - self._best_ask) <= EPS:
                self._refresh_best("ASK")

    def _promote_best_if_needed(self, side: str, touched_price: float) -> None:
        """Promote a touched price into the cache when it improves the touch."""
        if side == "BID":
            if self._best_bid is None or touched_price >= self._best_bid:
                self._best_bid = touched_price
        else:
            if self._best_ask is None or touched_price <= self._best_ask:
                self._best_ask = touched_price

    def weighted_imbalance(self, levels: int) -> float:
        """Compute weighted price imbalance using inverse-rank depth weights."""
        bid_levels = self.top_levels("BID", levels)
        ask_levels = self.top_levels("ASK", levels)
        max_len = max(len(bid_levels), len(ask_levels))
        if max_len == 0:
            return 0.0
        weights = 1.0 / np.arange(1, max_len + 1, dtype=float)
        bid_value = sum(size * weights[idx] for idx, (_, size) in enumerate(bid_levels))
        ask_value = sum(size * weights[idx] for idx, (_, size) in enumerate(ask_levels))
        return safe_div(bid_value - ask_value, bid_value + ask_value)

    def book_pressure(self, levels: int) -> float:
        """Return a log-depth-ratio pressure measure for the requested depth."""
        bid_depth = self.total_depth("BID", levels)
        ask_depth = self.total_depth("ASK", levels)
        return float(log((bid_depth + EPS) / (ask_depth + EPS)))

    def curve_slope(self, side: str, levels: int) -> float:
        """Return a slope summary for one side of the visible curve."""
        return slope_from_levels(self.top_levels(side, levels))

    def microprice(self) -> float | None:
        """Return the queue-weighted microprice."""
        if not self.is_valid():
            return None
        best_bid = self.best_bid()
        best_ask = self.best_ask()
        bid_size = float(self.book["BID"].get(best_bid, 0.0))
        ask_size = float(self.book["ASK"].get(best_ask, 0.0))
        if bid_size <= EPS and ask_size <= EPS:
            return self.mid_price()
        return safe_div(best_ask * bid_size + best_bid * ask_size, bid_size + ask_size, default=self.mid_price() or 0.0)
