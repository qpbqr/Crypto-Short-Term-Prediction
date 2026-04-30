# Data

This directory stores local data files used by the project. Large market data
files are not committed to GitHub.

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

## Ignored Files

The project `.gitignore` excludes:

```text
data/raw/*.parquet
```

This keeps the GitHub repository lightweight while still allowing reviewers to
download the real dataset and reproduce the results locally.

## Feature Cache

The production feature cache is not stored under `data/`. It is written to:

```text
output/_cache/
```

If an old directory such as `output/cache_smoke/` exists, it should be treated
only as a previous smoke-test artifact. It is not the production cache and
should not be renamed to `output/_cache/`.
