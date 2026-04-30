# Data

This directory documents the local data layout used by the package. Large raw
market data files are kept outside version control.

## Dataset Source

The dataset is Gemini exchange API tick-by-tick BTC market data.

Download link:

```text
https://drive.google.com/file/d/1pPWzafYAhOnT65SFO2Zf8y3v04dp7biX/view?usp=drive_link
```

After downloading, place the parquet file at:

```text
data/raw/0313to0322 bitcoin.parquet
```

The default `FrameworkConfig` expects exactly this path unless `--data-path` is
provided on the command line.

## Required Columns

The parquet file must contain:

- `ts`
- `seq`
- `action`
- `side`
- `price`
- `amount`
- `remaining`

Expected action values include:

- `INITIAL_SNAPSHOT`
- `PLACE`
- `CANCEL`
- `TRADE`
- `FILL_UPDATE`

Expected side values include:

- `BID`
- `ASK`
- `BUY`
- `SELL`

The loader normalizes labels to uppercase and strips whitespace.

## Local Files

The project `.gitignore` excludes raw parquet files:

```text
data/raw/*.parquet
```

Download the dataset before running the full experiment. The tests use
synthetic fixtures and do not require the full parquet file.

## Feature Cache

The feature cache is not stored under `data/`. It is written to:

```text
output/_cache/
```

The cache is regenerated automatically when the input data or feature-related
configuration changes.
