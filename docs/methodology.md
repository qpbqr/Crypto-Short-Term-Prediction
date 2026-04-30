# Methodology

This project predicts short-horizon BTC mid-price movement from Gemini exchange
tick-by-tick data. The implementation follows an event-driven research design:
market events are replayed in order, features are computed from historical
state only, prediction targets are added after feature construction, and the
backtest consumes raw tape events rather than assuming fills from snapshots.

## Data Source and Schema

The input data comes from the Gemini exchange API and records tick-by-tick
events for BTC market activity. The expected local file is:

```text
data/raw/0313to0322 bitcoin.parquet
```

The required columns are:

- `ts`: event timestamp in milliseconds.
- `seq`: exchange sequence number or sequence-like event ordering key.
- `action`: event type such as `INITIAL_SNAPSHOT`, `PLACE`, `CANCEL`, `TRADE`, or `FILL_UPDATE`.
- `side`: book or trade side such as `BID`, `ASK`, `BUY`, or `SELL`.
- `price`: event price.
- `amount`: event size.
- `remaining`: visible remaining size at the affected book level.

The loader normalizes string labels, filters invalid rows, checks duplicated
`(ts, seq)` pairs, and verifies monotonic timestamp and sequence ordering.

## Event Ordering

Correct event order is a first-class assumption. The local book, feature
snapshots, forward labels, train/test splits, and backtest all depend on a
consistent event-time sequence.

The data loader enforces:

- monotonic timestamps,
- non-decreasing sequence numbers within a timestamp bucket,
- no duplicate `(ts, seq)` pairs,
- canonical action and side codes.

If these checks fail, the pipeline raises an error rather than silently sorting
or repairing the data. This avoids creating features from an event order that
may not match the actual market tape.

## Limit Order Book Reconstruction

The `LocalLimitOrderBook` engine replays book-side events one row at a time.
It tracks visible bid and ask depth, best bid, best ask, spread, mid price,
microprice, weighted imbalance, book pressure, and simple book-curve slopes.

The book consumes:

- `INITIAL_SNAPSHOT`
- `PLACE`
- `CANCEL`
- `FILL_UPDATE`

Trade events are tracked separately as aggressive flow. A feature snapshot is
emitted only after the book is valid, meaning both sides exist and the quoted
spread is positive.

## Snapshot Generation

Feature snapshots are emitted at a configurable event-time cadence. The default
is:

```text
snapshot_interval_ms = 1000
```

Each snapshot uses only information available at or before the snapshot event.
The feature builder walks the tape sequentially, updates rolling accumulators,
updates the local book, and emits a snapshot only when the timestamp gate is
reached.

## Feature Engineering

Feature families include:

- top-of-book and multi-level depth,
- weighted price imbalance,
- book pressure,
- bid and ask curve slopes,
- spread and relative spread,
- microprice edge,
- rolling buy and sell trade volume,
- trade imbalance and VPIN-style flow imbalance,
- passive bid and ask book flow,
- cancel/place/update intensity,
- liquidity pressure and queue survival features,
- rolling volatility, range, and mean-reversion state,
- momentum and VWAP-gap features.

Rolling features are backward-looking. They are calculated from trailing event
windows or trailing time windows and do not use future observations.

## Label Construction

After the feature matrix is built, forward labels are added. The project uses
asymmetric raw edge labels:

```text
target_long_bps  = ((Mid[t+h] - BestBid[t]) / BestBid[t]) * 10000
target_short_bps = ((BestAsk[t] - Mid[t+h]) / BestAsk[t]) * 10000
```

The default prediction horizon is:

```text
h = 120 seconds
```

Labels use future mid prices only as prediction targets. Future values are not
included in the feature matrix used for model fitting.

Rows without valid future labels are dropped before model training.

## Time-Series Splitting

The split is chronological and deterministic. The default fractions are:

```text
train:      65%
validation: 15%
test:       20%
```

A purge gap equal to the prediction horizon is applied at split boundaries.
This prevents a feature row near the end of one segment from having a forward
label window that overlaps the next segment.

The framework also supports expanding-window fold validation with two or four
folds.

## Leakage Prevention

The implementation includes several leakage controls:

- feature construction is sequential and backward-looking,
- labels are created after feature generation,
- target columns and future return columns are excluded from model features,
- train/validation/test splits are chronological,
- purge gaps remove boundary overlap,
- imputers and scalers are fit inside the training pipeline,
- validation calibrates thresholds, while test data is used only for final
  evaluation.

The unit tests include checks for target exclusion, chronological splitting,
purge behavior, feature alignment, and backtest timing.

## Modeling

The default objective is hurdle classification. Raw long and short targets are
converted into binary labels based on whether each side clears a configurable
modeling hurdle.

Supported model families are:

- LightGBM for the default nonlinear model path,
- ridge/logistic linear baselines for faster smoke tests.

The modeling layer filters selected raw price-level and time-of-day features so
the model focuses on microstructure state rather than memorizing absolute price
or sample-specific time effects.

## Threshold Calibration

Model scores are not traded directly. Validation data is used to select entry
and exit thresholds. The calibration procedure favors thresholds that:

- keep enough validation signals,
- maintain positive validation edge when required,
- balance selected-rate targets against turnover penalties.

If a side cannot pass the validation criteria, it can be disabled for the final
test backtest.

## Event-Driven Backtest

The backtest replays the raw event tape rather than assuming fills from the
snapshot dataframe.

When flat, the strategy may post a passive bid at the current best bid if the
long score clears the calibrated entry threshold and is stronger than the short
score by the configured buffer.

A passive quote fills only when a real sell trade occurs at or through the
quoted bid:

```text
action == TRADE
side == SELL
trade_price <= quoted_bid
```

Once long, the strategy exits aggressively at the current best ask if the short
score clears the effective exit threshold and minimum holding time has passed.
Positions can also be forced out at the maximum holding time or at the end of
the test period.

The simulator starts with cash only, allows at most one long position, applies
entry and exit fees, and records state, quote, and trade logs.

## Metrics and Outputs

The project reports:

- model metrics,
- signal calibration diagnostics,
- feature importance,
- feature/target correlations,
- backtest PnL,
- win rate,
- trade count,
- traded notional,
- drawdown,
- information ratio,
- trade markouts,
- PnL, execution, and inventory plots.

Outputs are written to:

```text
output/<run_version>/
```

The production feature cache is:

```text
output/_cache/
```

## Reproducibility

The package centralizes runtime assumptions in `FrameworkConfig`, writes the
active configuration to each run directory, and hashes feature-cache validity
against the data file and feature-related settings. Tests cover the main
pipeline components with small deterministic fixtures so core behavior can be
checked without the full market data file.
