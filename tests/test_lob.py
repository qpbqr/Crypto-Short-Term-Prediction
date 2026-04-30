from short_term_prediction.lob import LocalLimitOrderBook


def test_order_book_tracks_touch_depth_and_microprice():
    book = LocalLimitOrderBook()

    bid_delta = book.apply_event("INITIAL_SNAPSHOT", "BID", 100.0, 2.0)
    ask_delta = book.apply_event("INITIAL_SNAPSHOT", "ASK", 101.0, 1.0)
    book.apply_event("PLACE", "BID", 99.0, 3.0)

    assert bid_delta.is_book_event
    assert ask_delta.delta == 1.0
    assert book.is_valid()
    assert book.best_bid() == 100.0
    assert book.best_ask() == 101.0
    assert book.mid_price() == 100.5
    assert book.total_depth("BID", 2) == 5.0
    assert book.microprice() == (101.0 * 2.0 + 100.0 * 1.0) / 3.0


def test_order_book_cancel_removes_best_level():
    book = LocalLimitOrderBook()
    book.apply_event("INITIAL_SNAPSHOT", "BID", 100.0, 2.0)
    book.apply_event("INITIAL_SNAPSHOT", "ASK", 101.0, 1.0)
    book.apply_event("PLACE", "BID", 99.0, 3.0)

    delta = book.apply_event("CANCEL", "BID", 100.0, 0.0)

    assert delta.previous_size == 2.0
    assert delta.new_size == 0.0
    assert book.best_bid() == 99.0
