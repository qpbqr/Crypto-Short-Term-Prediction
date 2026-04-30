"""Market data loading helpers.

The project assumes a strict event-time ordering discipline. Any accidental
reordering at load time would invalidate:

- local order-book reconstruction,
- forward target creation,
- chronological train/validation/test splitting,
- and the event-driven backtest.

For that reason this module performs explicit monotonicity and duplicate checks
 after normalizing the raw parquet columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .utils import ACTION_LABELS, SIDE_LABELS

REQUIRED_COLUMNS = ("ts", "seq", "action", "side", "price", "amount", "remaining")
ACTION_CODE_MAP = {label: idx for idx, label in enumerate(ACTION_LABELS)}
SIDE_CODE_MAP = {label: idx for idx, label in enumerate(SIDE_LABELS)}


def _normalize_label_column(series: pd.Series) -> pd.Series:
    """Normalize action/side labels without expanding categorical columns.

    Using the categorical fast-path avoids unnecessary memory blowups on the
    full 50M+ event dataset.
    """
    if pd.api.types.is_categorical_dtype(series.dtype):
        return series.cat.rename_categories(lambda value: str(value).upper().strip())
    return series.astype("string").str.upper().str.strip()


def _encode_arrow_string_array(array, mapping: dict[str, int]) -> np.ndarray:
    """Encode one Arrow string array into compact integer label codes.

    The function dictionary-encodes each batch first, then maps the unique
    dictionary values to the framework's canonical label codes. This avoids
    materializing an object/string NumPy array for every row in the parquet.
    """
    encoded = pc.dictionary_encode(array)
    indices = encoded.indices.to_numpy(zero_copy_only=False)
    dictionary = encoded.dictionary.to_pylist()
    lookup = np.full(len(dictionary), -1, dtype=np.int16)
    for idx, value in enumerate(dictionary):
        if value is None:
            continue
        lookup[idx] = int(mapping.get(str(value).upper().strip(), -1))
    codes = lookup[indices]
    if array.null_count:
        null_mask = pc.is_null(array).to_numpy(zero_copy_only=False)
        codes[null_mask] = -1
    return codes.astype(np.int8, copy=False)


def _load_event_data_arrow(path: str | Path, max_events: int | None = None) -> pd.DataFrame:
    """Load the parquet through Arrow in batches to avoid string-object blowups."""
    parquet_file = pq.ParquetFile(path)
    target_rows = int(max_events) if max_events is not None else int(parquet_file.metadata.num_rows)

    ts_buffer = np.empty(target_rows, dtype=np.int64)
    seq_buffer = np.empty(target_rows, dtype=np.int64)
    action_code_buffer = np.empty(target_rows, dtype=np.int8)
    side_code_buffer = np.empty(target_rows, dtype=np.int8)
    price_buffer = np.empty(target_rows, dtype=np.float32)
    amount_buffer = np.empty(target_rows, dtype=np.float32)
    remaining_buffer = np.empty(target_rows, dtype=np.float32)

    cursor = 0
    prev_ts: int | None = None
    prev_seq: int | None = None

    for batch in parquet_file.iter_batches(batch_size=250_000, columns=list(REQUIRED_COLUMNS), use_threads=True):
        ts_values = batch.column(0).to_numpy(zero_copy_only=False)
        seq_values = batch.column(1).to_numpy(zero_copy_only=False)
        action_codes = _encode_arrow_string_array(batch.column(2), ACTION_CODE_MAP)
        side_codes = _encode_arrow_string_array(batch.column(3), SIDE_CODE_MAP)
        price_values = batch.column(4).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        amount_values = batch.column(5).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        remaining_values = batch.column(6).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

        valid_mask = (
            np.isfinite(ts_values)
            & np.isfinite(seq_values)
            & np.isfinite(price_values)
            & np.isfinite(amount_values)
            & (action_codes >= 0)
            & (side_codes >= 0)
        )
        if not np.any(valid_mask):
            continue

        ts_valid = ts_values[valid_mask].astype(np.int64, copy=False)
        seq_valid = seq_values[valid_mask].astype(np.int64, copy=False)
        action_valid = action_codes[valid_mask]
        side_valid = side_codes[valid_mask]
        price_valid = price_values[valid_mask]
        amount_valid = amount_values[valid_mask]
        remaining_valid = remaining_values[valid_mask]

        if prev_ts is not None:
            first_ts = int(ts_valid[0])
            first_seq = int(seq_valid[0])
            if first_ts < prev_ts or (first_ts == prev_ts and first_seq < prev_seq):
                raise ValueError("Event data is not monotonic in parquet order; external sorting is required.")

        duplicate_count = int(np.sum((ts_valid[1:] == ts_valid[:-1]) & (seq_valid[1:] == seq_valid[:-1])))
        if duplicate_count:
            raise ValueError(f"Found {duplicate_count} duplicated (ts, seq) pairs in the event data.")
        ts_violations = int(np.sum(ts_valid[1:] < ts_valid[:-1]))
        if ts_violations:
            raise ValueError(f"Event timestamps are not monotonic: {ts_violations} violations.")
        seq_violations = int(np.sum((ts_valid[1:] == ts_valid[:-1]) & (seq_valid[1:] < seq_valid[:-1])))
        if seq_violations:
            raise ValueError(f"Sequence ordering is invalid inside timestamp buckets: {seq_violations} violations.")

        take = len(ts_valid)
        if cursor + take > target_rows:
            take = target_rows - cursor
            if take <= 0:
                break
            ts_valid = ts_valid[:take]
            seq_valid = seq_valid[:take]
            action_valid = action_valid[:take]
            side_valid = side_valid[:take]
            price_valid = price_valid[:take]
            amount_valid = amount_valid[:take]
            remaining_valid = remaining_valid[:take]

        ts_buffer[cursor : cursor + take] = ts_valid
        seq_buffer[cursor : cursor + take] = seq_valid
        action_code_buffer[cursor : cursor + take] = action_valid
        side_code_buffer[cursor : cursor + take] = side_valid
        price_buffer[cursor : cursor + take] = price_valid
        amount_buffer[cursor : cursor + take] = amount_valid
        remaining_buffer[cursor : cursor + take] = remaining_valid
        cursor += take
        prev_ts = int(ts_valid[-1])
        prev_seq = int(seq_valid[-1])

        if cursor >= target_rows:
            break

    return pd.DataFrame(
        {
            "ts": ts_buffer[:cursor],
            "seq": seq_buffer[:cursor],
            "action_code": action_code_buffer[:cursor],
            "side_code": side_code_buffer[:cursor],
            "price": price_buffer[:cursor],
            "amount": amount_buffer[:cursor],
            "remaining": remaining_buffer[:cursor],
        }
    )


def iter_event_batches_arrow(
    path: str | Path,
    max_events: int | None = None,
    batch_size: int = 250_000,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield normalized event batches directly from parquet.

    Each yielded batch is already filtered to the valid event subset and uses
    the same compact dtypes as ``load_event_data``. This keeps downstream
    consumers consistent while allowing streaming code paths to avoid building a
    full in-memory DataFrame.
    """
    parquet_file = pq.ParquetFile(path)
    target_rows = int(max_events) if max_events is not None else int(parquet_file.metadata.num_rows)

    emitted = 0
    prev_ts: int | None = None
    prev_seq: int | None = None

    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=list(REQUIRED_COLUMNS), use_threads=True):
        ts_values = batch.column(0).to_numpy(zero_copy_only=False)
        seq_values = batch.column(1).to_numpy(zero_copy_only=False)
        action_codes = _encode_arrow_string_array(batch.column(2), ACTION_CODE_MAP)
        side_codes = _encode_arrow_string_array(batch.column(3), SIDE_CODE_MAP)
        price_values = batch.column(4).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        amount_values = batch.column(5).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        remaining_values = batch.column(6).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

        valid_mask = (
            np.isfinite(ts_values)
            & np.isfinite(seq_values)
            & np.isfinite(price_values)
            & np.isfinite(amount_values)
            & (action_codes >= 0)
            & (side_codes >= 0)
        )
        if not np.any(valid_mask):
            continue

        ts_valid = ts_values[valid_mask].astype(np.int64, copy=False)
        seq_valid = seq_values[valid_mask].astype(np.int64, copy=False)
        action_valid = action_codes[valid_mask]
        side_valid = side_codes[valid_mask]
        price_valid = price_values[valid_mask]
        amount_valid = amount_values[valid_mask]
        remaining_valid = remaining_values[valid_mask]

        if prev_ts is not None:
            first_ts = int(ts_valid[0])
            first_seq = int(seq_valid[0])
            if first_ts < prev_ts or (first_ts == prev_ts and first_seq < prev_seq):
                raise ValueError("Event data is not monotonic in parquet order; external sorting is required.")

        duplicate_count = int(np.sum((ts_valid[1:] == ts_valid[:-1]) & (seq_valid[1:] == seq_valid[:-1])))
        if duplicate_count:
            raise ValueError(f"Found {duplicate_count} duplicated (ts, seq) pairs in the event data.")
        ts_violations = int(np.sum(ts_valid[1:] < ts_valid[:-1]))
        if ts_violations:
            raise ValueError(f"Event timestamps are not monotonic: {ts_violations} violations.")
        seq_violations = int(np.sum((ts_valid[1:] == ts_valid[:-1]) & (seq_valid[1:] < seq_valid[:-1])))
        if seq_violations:
            raise ValueError(f"Sequence ordering is invalid inside timestamp buckets: {seq_violations} violations.")

        take = len(ts_valid)
        if emitted + take > target_rows:
            take = target_rows - emitted
            if take <= 0:
                break
            ts_valid = ts_valid[:take]
            seq_valid = seq_valid[:take]
            action_valid = action_valid[:take]
            side_valid = side_valid[:take]
            price_valid = price_valid[:take]
            amount_valid = amount_valid[:take]
            remaining_valid = remaining_valid[:take]

        yield {
            "ts": ts_valid,
            "seq": seq_valid,
            "action_code": action_valid,
            "side_code": side_valid,
            "price": price_valid,
            "amount": amount_valid,
            "remaining": remaining_valid,
        }

        emitted += take
        prev_ts = int(ts_valid[-1])
        prev_seq = int(seq_valid[-1])
        if emitted >= target_rows:
            break


def load_event_data(path: str | Path, max_events: int | None = None) -> pd.DataFrame:
    """Load and normalize the raw BTC event stream.

    Sequence handling matters here: rows are sorted by ``ts`` and then ``seq`` with
    a stable sort so exchange-provided sequencing is preserved and no event
    re-ordering is introduced by the research pipeline.
    """
    return _load_event_data_arrow(path=path, max_events=max_events).reset_index(drop=True)


def summarize_event_data_from_parquet(path: str | Path, max_events: int | None = None) -> dict[str, object]:
    """Summarize the valid event stream without materializing the full DataFrame."""
    parquet_file = pq.ParquetFile(path)
    target_rows = int(max_events) if max_events is not None else int(parquet_file.metadata.num_rows)

    row_count = 0
    start_timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None
    action_counts = np.zeros(len(ACTION_LABELS), dtype=np.int64)
    side_counts = np.zeros(len(SIDE_LABELS), dtype=np.int64)

    for batch in parquet_file.iter_batches(batch_size=250_000, columns=list(REQUIRED_COLUMNS), use_threads=True):
        ts_values = batch.column(0).to_numpy(zero_copy_only=False)
        seq_values = batch.column(1).to_numpy(zero_copy_only=False)
        action_codes = _encode_arrow_string_array(batch.column(2), ACTION_CODE_MAP)
        side_codes = _encode_arrow_string_array(batch.column(3), SIDE_CODE_MAP)
        price_values = batch.column(4).to_numpy(zero_copy_only=False)
        amount_values = batch.column(5).to_numpy(zero_copy_only=False)

        valid_mask = (
            np.isfinite(ts_values)
            & np.isfinite(seq_values)
            & np.isfinite(price_values)
            & np.isfinite(amount_values)
            & (action_codes >= 0)
            & (side_codes >= 0)
        )
        if not np.any(valid_mask):
            continue

        ts_valid = ts_values[valid_mask].astype(np.int64, copy=False)
        action_valid = action_codes[valid_mask]
        side_valid = side_codes[valid_mask]

        take = len(ts_valid)
        if row_count + take > target_rows:
            take = target_rows - row_count
            if take <= 0:
                break
            ts_valid = ts_valid[:take]
            action_valid = action_valid[:take]
            side_valid = side_valid[:take]

        if take == 0:
            break

        if start_timestamp_ms is None:
            start_timestamp_ms = int(ts_valid[0])
        end_timestamp_ms = int(ts_valid[take - 1])

        action_counts += np.bincount(action_valid, minlength=len(ACTION_LABELS))[: len(ACTION_LABELS)]
        side_counts += np.bincount(side_valid, minlength=len(SIDE_LABELS))[: len(SIDE_LABELS)]
        row_count += take
        if row_count >= target_rows:
            break

    return {
        "row_count": int(row_count),
        "start_timestamp_ms": start_timestamp_ms,
        "end_timestamp_ms": end_timestamp_ms,
        "action_counts": {
            ACTION_LABELS[idx]: int(count)
            for idx, count in enumerate(action_counts)
            if int(count) > 0
        },
        "side_counts": {
            SIDE_LABELS[idx]: int(count)
            for idx, count in enumerate(side_counts)
            if int(count) > 0
        },
    }


def summarize_event_data(df: pd.DataFrame) -> dict[str, object]:
    """Return a compact summary of the loaded event set."""
    action_counts: dict[str, int]
    side_counts: dict[str, int]
    if "action_code" in df.columns:
        action_series = df["action_code"].value_counts().sort_index()
        action_counts = {
            ACTION_LABELS[int(code)]: int(count)
            for code, count in action_series.items()
            if int(code) >= 0
        }
    else:
        action_counts = df["action"].value_counts().sort_index().to_dict()
    if "side_code" in df.columns:
        side_series = df["side_code"].value_counts().sort_index()
        side_counts = {
            SIDE_LABELS[int(code)]: int(count)
            for code, count in side_series.items()
            if int(code) >= 0
        }
    else:
        side_counts = df["side"].value_counts().sort_index().to_dict()
    return {
        "row_count": int(len(df)),
        "start_timestamp_ms": int(df["ts"].iloc[0]) if not df.empty else None,
        "end_timestamp_ms": int(df["ts"].iloc[-1]) if not df.empty else None,
        "action_counts": action_counts,
        "side_counts": side_counts,
    }
