# Crypto Short-Term Prediction

Event-driven short-term BTC mid-price prediction and backtesting framework built
from Gemini exchange tick-by-tick market data.

The project reconstructs a local limit order book from raw event data, builds
microstructure features, trains asymmetric long/short prediction models, and
evaluates the resulting signals in a live-style event-driven backtest.

Final repository:

```text
https://github.com/qpbqr/Crypto-Short-Term-Prediction
```

## Project Overview

The pipeline has four main stages:

1. Load and normalize Gemini tick-by-tick event data.
2. Reconstruct the local limit order book and emit event-time feature snapshots.
3. Train long and short models on asymmetric forward targets.
4. Replay the raw event tape to simulate passive entry and aggressive exit.

The default configuration uses a 120-second prediction horizon and a hurdle
classification objective:

- the long model predicts whether the long-side raw edge clears a modeling hurdle,
- the short model predicts whether the short-side raw edge clears the same hurdle,
- validation data calibrates execution thresholds,
- the final backtest consumes only frozen test-split signals.

This is a computational research project. The main grading focus is
reproducibility, code quality, unit testing, documentation, and leakage-free
pipeline design rather than maximizing predictive accuracy.

## Repository Layout

```text
.
├── README.md
├── pyproject.toml
├── src/
│   └── short_term_prediction/
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── lob.py
│       ├── modeling.py
│       ├── backtester.py
│       ├── metrics.py
│       ├── plots.py
│       ├── pipeline.py
│       ├── optuna_search.py
│       └── utils.py
├── scripts/
│   ├── run_experiment.py
│   └── run_optuna_search.py
├── tests/
├── docs/
│   └── methodology.md
└── data/
    └── README.md
```

Important modules:

- `data.py`: parquet loading, label normalization, ordering checks, and streaming batches.
- `lob.py`: local in-memory limit order book.
- `features.py`: event-time snapshots, feature engineering, and forward target creation.
- `modeling.py`: chronological splits, model training, threshold calibration, diagnostics.
- `backtester.py`: event-driven passive-entry / aggressive-exit simulator.
- `pipeline.py`: end-to-end experiment orchestration.

## Dataset

The dataset is Gemini exchange API tick-by-tick BTC market data stored as a
parquet file.

Download link:

```text
https://drive.google.com/file/d/1pPWzafYAhOnT65SFO2Zf8y3v04dp7biX/view?usp=drive_link
```

After downloading, place the file here:

```text
data/raw/0313to0322 bitcoin.parquet
```

Large parquet files are intentionally not committed to GitHub. The repository
expects the local data file to contain these columns:

- `ts`
- `seq`
- `action`
- `side`
- `price`
- `amount`
- `remaining`

See `data/README.md` for more details.

## Installation

Use Python 3.10 or newer. The project was verified with Python 3.12.

```bash
python -m pip install -e ".[dev]"
```

This installs the package in editable mode and includes the testing tools.

## Run Tests

Run the full test suite:

```bash
python -m pytest
```

Run tests with coverage:

```bash
python -m pytest --cov=src --cov-report=term-missing
```

Current verification status:

```text
28 passed
87% coverage
```

The tests use small synthetic fixtures and do not require the full Gemini
parquet file.

## Reproduce the Main Results

First download the dataset and place it at:

```text
data/raw/0313to0322 bitcoin.parquet
```

Then run:

```bash
python scripts/run_experiment.py
```

The full run can take a long time because it reconstructs features from a large
tick-by-tick event file. The run writes versioned outputs to:

```text
output/03130322_v1/
```

The reusable production feature cache is:

```text
output/_cache/
```

If `output/_cache/feature_matrix.parquet` and
`output/_cache/feature_metadata.json` do not exist or do not match the current
configuration, the feature matrix is rebuilt automatically.

## Smoke Run

For a faster functional check, use a small event cap and the ridge baseline:

```bash
python scripts/run_experiment.py --max-events 50000 --model-type ridge --run-version smoke
```

This writes outputs to:

```text
output/smoke/
```

The smoke run is useful for checking installation and file-writing behavior. It
is not the main reported experiment.

## Output Files

Each full run writes run-specific artifacts under:

```text
output/<run_version>/
```

Typical files include:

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

Large generated outputs are ignored by Git. They can be regenerated by running
the experiment after placing the dataset at the required local path.

## Optuna Search

Parameter search is available through:

```bash
python scripts/run_optuna_search.py --trials 50
```

For a shorter check:

```bash
python scripts/run_optuna_search.py --trials 5 --max-events 50000
```

The search reuses the feature cache when compatible and writes ranked trial
results to the active run output directory.

## Reproducibility Notes

- Event ordering is deterministic and checked during loading.
- Feature snapshots are built only from information available at or before the
  snapshot timestamp.
- Forward labels are added only after feature construction.
- Train, validation, and test splits are chronological with purge gaps.
- Validation is used for threshold calibration; test performance is reported
  only on frozen test-split signals.
- The event-driven backtest replays raw tape events rather than assuming fills
  from the feature dataframe.

More detail is available in `docs/methodology.md`.

## GitHub Submission Notes

The final GitHub repository should include source code, tests, scripts,
documentation, `pyproject.toml`, and `.gitignore`.

The following files and directories should not be committed:

- `data/raw/*.parquet`
- `output/`
- `.coverage`
- `.pytest_cache/`
- `__pycache__/`
- `*.egg-info/`
