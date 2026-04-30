import json

import numpy as np
import pandas as pd

from short_term_prediction.utils import (
    annualized_information_ratio,
    encode_category_codes,
    ensure_dir,
    json_dump,
    max_drawdown_from_equity,
    safe_div,
    safe_divide_array,
    slope_from_levels,
)


def test_numeric_helpers_handle_edge_cases():
    assert safe_div(1.0, 0.0, default=-1.0) == -1.0
    np.testing.assert_allclose(safe_divide_array(np.array([1.0, 2.0]), np.array([0.0, 2.0]), default=-1.0), [-1.0, 1.0])
    assert slope_from_levels([(100.0, 1.0), (99.0, 2.0), (98.0, 6.0)]) == 2.5
    assert max_drawdown_from_equity(np.array([100.0, 120.0, 90.0])) == -0.25


def test_category_and_filesystem_helpers(tmp_path):
    codes = encode_category_codes(pd.Series(["BID", "ASK", "UNKNOWN"]), ("BID", "ASK"))
    assert codes.tolist() == [0, 1, -1]

    output_dir = ensure_dir(tmp_path / "nested")
    output_path = output_dir / "payload.json"
    json_dump({"b": 2, "a": 1}, output_path)

    assert json.loads(output_path.read_text(encoding="utf-8")) == {"a": 1, "b": 2}


def test_information_ratio_degenerate_inputs_return_nan():
    assert np.isnan(annualized_information_ratio(pd.Series(dtype=float)))
    assert np.isnan(annualized_information_ratio(pd.Series([100.0, 100.0], index=pd.date_range("2024-01-01", periods=2, freq="s"))))
