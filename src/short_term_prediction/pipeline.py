"""Run the event-driven asymmetric mid-price prediction framework.

This is the orchestration entry point that ties together:

- event loading,
- feature cache management,
- model training,
- holdout backtesting,
- metrics/plots/output persistence.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .backtester import run_event_driven_backtest_from_parquet
from .config import FrameworkConfig, build_config_from_args
from .data import load_event_data, summarize_event_data_from_parquet
from .features import (
    FeatureBuildArtifacts,
    build_feature_matrix,
    get_feature_columns,
    optimize_feature_frame_dtypes,
)
from .metrics import build_backtest_metrics, build_trade_markouts
from .modeling import train_asymmetric_models
from .plots import plot_execution_scatter, plot_inventory_timeseries, plot_pnl_and_mid
from .utils import ensure_dir, json_dump


FEATURE_CACHE_VERSION = 5
FEATURE_CACHE_DIRNAME = "_cache"


@dataclass(slots=True)
class RunArtifacts:
    """Filesystem locations produced by one experiment run."""

    output_dir: Path
    cache_dir: Path
    config_path: Path
    data_summary_path: Path
    model_metrics_path: Path
    backtest_metrics_path: Path


def _run_output_dir(config: FrameworkConfig) -> Path:
    """Return the versioned output directory for one research run."""
    return Path(config.output_dir) / config.run_version


def _feature_cache_dir(config: FrameworkConfig) -> Path:
    """Return the shared feature-cache directory.

    The cache is intentionally separated from the versioned run directory so
    changing ``run_version`` does not force an unnecessary feature rebuild.
    """
    return Path(config.output_dir) / FEATURE_CACHE_DIRNAME


def _feature_cache_payload(config: FrameworkConfig) -> dict[str, object]:
    """Return the cache key for the persisted feature parquet.

    Any config field that changes the feature matrix shape, values, or labels
    must appear here so stale caches are not silently reused.
    """
    data_path = Path(config.data_path).resolve()
    stat = data_path.stat()
    return {
        "cache_version": FEATURE_CACHE_VERSION,
        "data_path": str(data_path),
        "data_size_bytes": int(stat.st_size),
        "data_mtime_ns": int(stat.st_mtime_ns),
        "max_events": config.max_events,
        "prediction_horizon_seconds": float(config.prediction_horizon_seconds),
        "snapshot_interval_ms": int(config.snapshot_interval_ms),
        "depth_levels": list(config.depth_levels),
        "rolling_windows_seconds": list(config.rolling_windows_seconds),
        "liquidity_pressure_window_seconds": int(config.liquidity_pressure_window_seconds),
        "volatility_gate_window_seconds": int(config.volatility_gate_window_seconds),
        "mean_reversion_window_seconds": int(config.mean_reversion_window_seconds),
    }


def _load_or_build_feature_matrix(
    events: pd.DataFrame | None,
    config: FrameworkConfig,
    cache_dir: Path,
) -> FeatureBuildArtifacts:
    """Load the cached feature matrix when compatible, otherwise rebuild it."""
    feature_path = cache_dir / "feature_matrix.parquet"
    metadata_path = cache_dir / "feature_metadata.json"
    cache_payload = _feature_cache_payload(config)

    if feature_path.exists() and metadata_path.exists():
        try:
            cached_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            if cached_payload == cache_payload:
                print(f"Loading cached feature matrix: {feature_path}")
                feature_frame = pd.read_parquet(feature_path)
                float64_before = int((feature_frame.dtypes == "float64").sum())
                feature_frame = optimize_feature_frame_dtypes(feature_frame)
                float64_after = int((feature_frame.dtypes == "float64").sum())
                if float64_after < float64_before:
                    print(f"Compacting cached feature matrix dtypes and rewriting: {feature_path}")
                    feature_frame.to_parquet(feature_path, index=False)
                feature_columns = get_feature_columns(feature_frame)
                return FeatureBuildArtifacts(feature_frame=feature_frame, feature_columns=feature_columns)
            print("Feature cache metadata mismatch. Rebuilding feature matrix.")
        except Exception as exc:
            print(f"Failed to read feature cache metadata ({exc}). Rebuilding feature matrix.")

    if events is None:
        raise FileNotFoundError(f"Compatible feature cache not found at {feature_path}.")

    print("Building feature matrix from raw events")
    feature_artifacts = build_feature_matrix(events=events, config=config)
    feature_artifacts.feature_frame.to_parquet(feature_path, index=False)
    json_dump(cache_payload, metadata_path)
    return feature_artifacts


def parse_args() -> argparse.Namespace:
    """Parse simple runtime overrides."""
    parser = argparse.ArgumentParser(description="Event-driven asymmetric BTC mid-price framework")
    parser.add_argument("--data-path", type=Path, default=None, help="Input event parquet path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for run outputs and feature cache.")
    parser.add_argument("--run-version", type=str, default=None, help="Versioned output subdirectory name.")
    parser.add_argument("--max-events", type=int, default=None, help="Optional event cap for smoke tests.")
    parser.add_argument("--model-type", type=str, default=None, choices=["lightgbm", "ridge"], help="Regression model.")
    parser.add_argument("--prediction-horizon-seconds", type=float, default=None, help="Forward target horizon.")
    parser.add_argument("--snapshot-interval-ms", type=int, default=None, help="Feature/signal cadence.")
    parser.add_argument("--buy-threshold-bps", type=float, default=None, help="Long-model entry threshold in bps.")
    parser.add_argument("--sell-threshold-bps", type=float, default=None, help="Short-model exit threshold in bps.")
    parser.add_argument(
        "--fold-validation",
        type=str,
        default=None,
        choices=["none", "2", "4"],
        help="Optional expanding-window time-series fold validation count. Use 'none' for one chronological split.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> FrameworkConfig:
    """Apply CLI overrides to the default framework configuration."""
    return build_config_from_args(args)


def _annotate_backtest_frame(frame: pd.DataFrame, fold: str, fold_number: int) -> pd.DataFrame:
    """Attach fold identifiers to a backtest output frame."""
    annotated = frame.copy()
    annotated["fold"] = fold
    annotated["fold_number"] = fold_number
    return annotated


def _append_average_backtest_row(metrics_frame: pd.DataFrame) -> pd.DataFrame:
    """Append one fold-averaged row when multiple backtest folds exist."""
    if metrics_frame.empty or metrics_frame["fold"].nunique(dropna=True) <= 1:
        return metrics_frame

    average_row = {
        column: metrics_frame[column].mean()
        for column in metrics_frame.columns
        if column not in {"fold", "fold_number", "period_start", "period_end"}
        and pd.api.types.is_numeric_dtype(metrics_frame[column])
    }
    average_row.update({"fold": "average", "fold_number": np.nan, "period_start": pd.NaT, "period_end": pd.NaT})
    combined = pd.concat([metrics_frame, pd.DataFrame([average_row])], ignore_index=True, sort=False)
    sort_key = combined["fold_number"].fillna(float("inf"))
    return (
        combined.assign(_fold_sort=sort_key)
        .sort_values(["_fold_sort", "period_start"], ignore_index=True)
        .drop(columns="_fold_sort")
    )


def _run_backtests_for_folds(
    fold_results: list[dict[str, object]],
    config: FrameworkConfig,
    markout_reference: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run one backtest per test fold and combine the outputs."""
    state_frames: list[pd.DataFrame] = []
    trade_frames: list[pd.DataFrame] = []
    quote_frames: list[pd.DataFrame] = []
    metrics_frames: list[pd.DataFrame] = []
    trade_markout_frames: list[pd.DataFrame] = []
    multi_fold = len(fold_results) > 1

    for fold_index, fold_result in enumerate(fold_results, start=1):
        fold_label = str(fold_result["fold"])
        fold_number = int(fold_result["fold_number"])
        if multi_fold:
            print(f"Backtesting {fold_label} ({fold_index}/{len(fold_results)})")

        backtest_result = run_event_driven_backtest_from_parquet(
            data_path=config.data_path,
            signal_frame=fold_result["test_frame"],
            config=config,
            signal_thresholds=fold_result["signal_thresholds"],
            max_events=config.max_events,
            show_progress=not multi_fold,
        )
        state_df = _annotate_backtest_frame(backtest_result["state_df"], fold=fold_label, fold_number=fold_number)
        trade_df = _annotate_backtest_frame(backtest_result["trade_df"], fold=fold_label, fold_number=fold_number)
        quote_df = _annotate_backtest_frame(backtest_result["quote_df"], fold=fold_label, fold_number=fold_number)

        metrics_df = build_backtest_metrics(state_df=state_df, trade_df=trade_df, initial_cash=config.initial_cash)
        metrics_df["fold"] = fold_label
        metrics_df["fold_number"] = fold_number
        metrics_df["period_start"] = (
            pd.to_datetime(state_df["timestampms"].min(), unit="ms") if not state_df.empty else pd.NaT
        )
        metrics_df["period_end"] = pd.to_datetime(state_df["timestampms"].max(), unit="ms") if not state_df.empty else pd.NaT

        trade_markouts_df = build_trade_markouts(trade_df=trade_df, reference_frame=markout_reference)
        trade_markouts_df["fold"] = fold_label
        trade_markouts_df["fold_number"] = fold_number

        state_frames.append(state_df)
        trade_frames.append(trade_df)
        quote_frames.append(quote_df)
        metrics_frames.append(metrics_df)
        trade_markout_frames.append(trade_markouts_df)

    combined_metrics = pd.concat(metrics_frames, ignore_index=True)
    combined_metrics = _append_average_backtest_row(combined_metrics)
    return (
        pd.concat(state_frames, ignore_index=True),
        pd.concat(trade_frames, ignore_index=True),
        pd.concat(quote_frames, ignore_index=True),
        combined_metrics,
        pd.concat(trade_markout_frames, ignore_index=True),
    )


def run_experiment(config: FrameworkConfig) -> RunArtifacts:
    """Run feature building, dual-model training, and event-driven backtesting.

    The function writes every major intermediate artifact to disk so the
    research workflow remains inspectable even after a long batch run finishes.
    """
    ensure_dir(config.output_dir)
    output_dir = ensure_dir(_run_output_dir(config))
    cache_dir = ensure_dir(_feature_cache_dir(config))

    print("Running event-driven asymmetric BTC framework")
    print(f"Input parquet: {config.data_path}")
    print(f"Run version: {config.run_version}")
    print(f"Run output dir: {output_dir}")
    print(f"Feature cache dir: {cache_dir}")
    print(f"Model type: {config.model_type}")
    print(f"Horizon: {config.prediction_horizon_seconds:.2f}s")
    print(f"Snapshot interval: {config.snapshot_interval_ms}ms")
    print(f"Fold validation: {config.fold_validation or 'default'}")

    data_summary = summarize_event_data_from_parquet(config.data_path, max_events=config.max_events)
    json_dump(data_summary, output_dir / "data_summary.json")
    json_dump(config.to_dict(), output_dir / "config.json")

    # Feature construction is the slowest stage on the full dataset, so the
    # cached parquet is the default path once a compatible build exists.
    try:
        feature_artifacts = _load_or_build_feature_matrix(events=None, config=config, cache_dir=cache_dir)
    except FileNotFoundError:
        print("Feature cache unavailable. Loading raw events to rebuild the feature matrix.")
        events = load_event_data(config.data_path, max_events=config.max_events)
        feature_artifacts = _load_or_build_feature_matrix(events=events, config=config, cache_dir=cache_dir)
        del events
        gc.collect()
    feature_frame = feature_artifacts.feature_frame
    markout_reference = feature_frame[["timestampms", "mid"]].copy()
    json_dump(
        {
            "run_version": config.run_version,
            "feature_cache_path": str(cache_dir / "feature_matrix.parquet"),
            "feature_cache_metadata_path": str(cache_dir / "feature_metadata.json"),
            "run_output_dir": str(output_dir),
        },
        output_dir / "feature_cache_reference.json",
    )

    training_result = train_asymmetric_models(feature_frame=feature_frame, config=config)
    scored_frame = training_result.pop("scored_frame")
    validation_frame = training_result.pop("validation_frame", None)
    test_frame = training_result["test_frame"]
    fold_results = training_result.get("fold_results", [])
    scored_frame.to_csv(output_dir / "scored_snapshots.csv", index=False)
    if validation_frame is not None:
        validation_frame.to_csv(output_dir / "validation_signals.csv", index=False)
    test_frame.to_csv(output_dir / "test_signals.csv", index=False)
    training_result["metrics_frame"].to_csv(output_dir / "model_metrics.csv", index=False)
    training_result["importance_frame"].to_csv(output_dir / "feature_importance.csv", index=False)
    training_result["calibration_frame"].to_csv(output_dir / "signal_calibration.csv", index=False)
    training_result["feature_correlation_frame"].to_csv(output_dir / "feature_target_correlation.csv", index=False)

    signal_thresholds = training_result.get("signal_thresholds")
    training_result.pop("long_model", None)
    training_result.pop("short_model", None)
    del scored_frame
    del validation_frame
    del feature_artifacts
    del feature_frame
    gc.collect()

    # The backtest consumes only the frozen test-split signals. Validation is
    # used for threshold selection but never for the final reported performance.
    if not fold_results:
        fold_results = [
            {
                "fold": "default",
                "fold_number": 0,
                "test_frame": test_frame,
                "signal_thresholds": signal_thresholds,
            }
        ]
    state_df, trade_df, quote_df, metrics_df, trade_markouts_df = _run_backtests_for_folds(
        fold_results=fold_results,
        config=config,
        markout_reference=markout_reference,
    )
    state_df.to_csv(output_dir / "state_log.csv", index=False)
    trade_df.to_csv(output_dir / "trade_log.csv", index=False)
    quote_df.to_csv(output_dir / "quote_log.csv", index=False)

    metrics_df.to_csv(output_dir / "backtest_metrics.csv", index=False)
    trade_markouts_df.to_csv(output_dir / "trade_markouts.csv", index=False)

    plot_pnl_and_mid(state_df=state_df, output_path=str(output_dir / "pnl_vs_mid.png"))
    plot_execution_scatter(state_df=state_df, trade_df=trade_df, output_path=str(output_dir / "execution_scatter.png"))
    plot_inventory_timeseries(state_df=state_df, output_path=str(output_dir / "inventory_timeseries.png"))

    print("\nBacktest metrics")
    print(metrics_df.to_string(index=False))
    print("\nSaved outputs")
    for path in [
        output_dir / "config.json",
        output_dir / "data_summary.json",
        output_dir / "feature_cache_reference.json",
        output_dir / "scored_snapshots.csv",
        output_dir / "validation_signals.csv",
        output_dir / "test_signals.csv",
        output_dir / "model_metrics.csv",
        output_dir / "feature_importance.csv",
        output_dir / "signal_calibration.csv",
        output_dir / "feature_target_correlation.csv",
        output_dir / "state_log.csv",
        output_dir / "trade_log.csv",
        output_dir / "trade_markouts.csv",
        output_dir / "quote_log.csv",
        output_dir / "backtest_metrics.csv",
        output_dir / "pnl_vs_mid.png",
        output_dir / "execution_scatter.png",
        output_dir / "inventory_timeseries.png",
    ]:
        print(f" - {Path(path)}")
    print(f" - {cache_dir / 'feature_matrix.parquet'}")
    print(f" - {cache_dir / 'feature_metadata.json'}")
    return RunArtifacts(
        output_dir=output_dir,
        cache_dir=cache_dir,
        config_path=output_dir / "config.json",
        data_summary_path=output_dir / "data_summary.json",
        model_metrics_path=output_dir / "model_metrics.csv",
        backtest_metrics_path=output_dir / "backtest_metrics.csv",
    )


def main() -> None:
    """CLI entry point for one end-to-end experiment run."""
    run_experiment(build_config(parse_args()))


if __name__ == "__main__":
    main()
