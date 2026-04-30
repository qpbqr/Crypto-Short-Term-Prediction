import pandas as pd
import pytest

from short_term_prediction.data import iter_event_batches_arrow, load_event_data, summarize_event_data, summarize_event_data_from_parquet
from short_term_prediction.utils import ACTION_LABELS, SIDE_LABELS


def _write_events(tmp_path, rows):
    path = tmp_path / "events.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_load_event_data_normalizes_labels_to_codes(tmp_path):
    path = _write_events(
        tmp_path,
        [
            {"ts": 1, "seq": 1, "action": " place ", "side": " bid ", "price": 100.0, "amount": 1.0, "remaining": 1.0},
            {"ts": 2, "seq": 2, "action": "TRADE", "side": "sell", "price": 100.0, "amount": 0.5, "remaining": 0.0},
        ],
    )

    events = load_event_data(path)

    assert events["action_code"].tolist() == [ACTION_LABELS.index("PLACE"), ACTION_LABELS.index("TRADE")]
    assert events["side_code"].tolist() == [SIDE_LABELS.index("BID"), SIDE_LABELS.index("SELL")]
    assert events["price"].dtype == "float32"


def test_load_event_data_rejects_duplicate_timestamp_sequence(tmp_path):
    path = _write_events(
        tmp_path,
        [
            {"ts": 1, "seq": 1, "action": "PLACE", "side": "BID", "price": 100.0, "amount": 1.0, "remaining": 1.0},
            {"ts": 1, "seq": 1, "action": "PLACE", "side": "ASK", "price": 101.0, "amount": 1.0, "remaining": 1.0},
        ],
    )

    with pytest.raises(ValueError, match="duplicated"):
        load_event_data(path)


def test_load_event_data_rejects_non_monotonic_timestamps(tmp_path):
    path = _write_events(
        tmp_path,
        [
            {"ts": 2, "seq": 1, "action": "PLACE", "side": "BID", "price": 100.0, "amount": 1.0, "remaining": 1.0},
            {"ts": 1, "seq": 2, "action": "PLACE", "side": "ASK", "price": 101.0, "amount": 1.0, "remaining": 1.0},
        ],
    )

    with pytest.raises(ValueError, match="not monotonic"):
        load_event_data(path)


def test_summarize_event_data_handles_encoded_columns(tmp_path):
    path = _write_events(
        tmp_path,
        [
            {"ts": 1, "seq": 1, "action": "PLACE", "side": "BID", "price": 100.0, "amount": 1.0, "remaining": 1.0},
            {"ts": 2, "seq": 2, "action": "TRADE", "side": "SELL", "price": 100.0, "amount": 0.5, "remaining": 0.0},
        ],
    )
    events = load_event_data(path)

    summary = summarize_event_data(events)

    assert summary["row_count"] == 2
    assert summary["action_counts"] == {"PLACE": 1, "TRADE": 1}
    assert summary["side_counts"] == {"BID": 1, "SELL": 1}


def test_iter_batches_and_parquet_summary_match_loaded_data(tmp_path):
    path = _write_events(
        tmp_path,
        [
            {"ts": 1, "seq": 1, "action": "PLACE", "side": "BID", "price": 100.0, "amount": 1.0, "remaining": 1.0},
            {"ts": 2, "seq": 2, "action": "PLACE", "side": "ASK", "price": 101.0, "amount": 1.0, "remaining": 1.0},
            {"ts": 3, "seq": 3, "action": "TRADE", "side": "BUY", "price": 101.0, "amount": 0.25, "remaining": 0.0},
        ],
    )

    batches = list(iter_event_batches_arrow(path, batch_size=2))
    summary = summarize_event_data_from_parquet(path)

    assert [len(batch["ts"]) for batch in batches] == [2, 1]
    assert summary["row_count"] == 3
    assert summary["action_counts"] == {"PLACE": 2, "TRADE": 1}
