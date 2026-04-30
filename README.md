# Crypto Short-Term Prediction

Crypto Short-Term Prediction is a Python research package for short-horizon
BTC mid-price prediction from Gemini exchange tick-by-tick data. It rebuilds a
local limit order book from raw market events, creates event-time
microstructure features, trains asymmetric long/short prediction models, and
evaluates the signals with an event-driven backtest.

## What The Project Does

The pipeline is organized around a live-style market-data workflow:

1. Load Gemini BTC event data from parquet.
2. Validate event ordering and normalize action/side labels.
3. Reconstruct the visible limit order book event by event.
4. Emit timestamped feature snapshots from information available at that time.
5. Add forward asymmetric long and short targets.
6. Train prediction models on chronological train/validation/test splits.
7. Calibrate trading thresholds on validation data.
8. Replay the raw event tape to backtest frozen test-split signals.

The default experiment uses:

- BTC tick-by-tick Gemini exchange data.
- 120-second prediction horizon.
- 1-second feature snapshot cadence.
- LightGBM hurdle classifiers for long and short signals.
- Chronological fold validation.
- Passive bid entry and aggressive ask exit in the backtest.

## Repository Layout

```text
.
|-- README.md
|-- pyproject.toml
|-- data/
|   `-- README.md
|-- docs/
|   `-- methodology.md
|-- scripts/
|   |-- run_experiment.py
|   `-- run_optuna_search.py
|-- src/
|   `-- short_term_prediction/
|       |-- __init__.py
|       |-- backtester.py
|       |-- config.py
|       |-- data.py
|       |-- features.py
|       |-- lob.py
|       |-- metrics.py
|       |-- modeling.py
|       |-- optuna_search.py
|       |-- pipeline.py
|       |-- plots.py
|       `-- utils.py
`-- tests/
    |-- test_backtester.py
    |-- test_cli.py
    |-- test_config.py
    |-- test_data.py
    |-- test_features.py
    |-- test_lob.py
    |-- test_metrics.py
    |-- test_modeling.py
    |-- test_plots.py
    |-- test_splits.py
    `-- test_utils.py
```

Core modules:

- `data.py`: parquet loading, validation, label normalization, and streaming batches.
- `lob.py`: visible limit order book reconstruction.
- `features.py`: event-time feature snapshots and forward targets.
- `modeling.py`: time-series splits, model fitting, calibration, and diagnostics.
- `backtester.py`: event-driven passive-entry and aggressive-exit simulation.
- `pipeline.py`: end-to-end experiment orchestration.

## Data

The dataset is Gemini exchange API tick-by-tick BTC market data.

Download the parquet file from:

```text
https://drive.google.com/file/d/1pPWzafYAhOnT65SFO2Zf8y3v04dp7biX/view?usp=drive_link
```

Place the downloaded file at:

```text
data/raw/0313to0322 bitcoin.parquet
```

The expected columns are:

- `ts`
- `seq`
- `action`
- `side`
- `price`
- `amount`
- `remaining`

Large raw data files are not stored in Git. See `data/README.md` for the data
schema and local file layout.

## Installation

Use Python 3.10 or newer.

```bash
python -m pip install -e ".[dev]"
```

This installs the package in editable mode with the test dependencies.

## Running Tests

Run the unit tests:

```bash
python -m pytest
```

Run tests with coverage:

```bash
python -m pytest --cov=src --cov-report=term-missing
```

The tests use synthetic data fixtures, so they do not require the full Gemini
parquet file.

## Running The Main Experiment

After placing the data file under `data/raw/`, run:

```bash
python scripts/run_experiment.py
```

The default run writes artifacts to:

```text
output/03130322_v1/
```

The feature cache is shared across run versions and is written to:

```text
output/_cache/
```

If the cache does not exist or its metadata does not match the current
configuration and data file, the feature matrix is rebuilt automatically. A
full rebuild can take a long time on the complete tick-by-tick dataset.

## Fast Smoke Run

For a smaller functional check:

```bash
python scripts/run_experiment.py --max-events 50000 --model-type ridge --fold-validation none --prediction-horizon-seconds 10 --run-version smoke
```

This runs the same pipeline on a capped subset of events with the linear
baseline model and writes results to:

```text
output/smoke/
```

## Output Artifacts

Each run writes a versioned output directory:

```text
output/<run_version>/
```

Typical files:

- `config.json`
- `data_summary.json`
- `feature_cache_reference.json`
- `scored_snapshots.csv`
- `validation_signals.csv`
- `test_signals.csv`
- `model_metrics.csv`
- `feature_importance.csv`
- `feature_target_correlation.csv`
- `signal_calibration.csv`
- `state_log.csv`
- `trade_log.csv`
- `quote_log.csv`
- `backtest_metrics.csv`
- `trade_markouts.csv`
- `pnl_vs_mid.png`
- `execution_scatter.png`
- `inventory_timeseries.png`

Generated outputs are ignored by Git and can be regenerated from the input data.

## Optuna Search

Run the parameter search with:

```bash
python scripts/run_optuna_search.py --trials 50
```

For a shorter search:

```bash
python scripts/run_optuna_search.py --trials 5 --max-events 50000
```

The search uses the same feature cache when compatible and writes trial results
to the active run output directory.

## Methodology

See `docs/methodology.md` for details on:

- event ordering,
- limit order book reconstruction,
- feature engineering,
- asymmetric label construction,
- chronological splitting and purge gaps,
- leakage prevention,
- model training and threshold calibration,
- event-driven backtest accounting.
