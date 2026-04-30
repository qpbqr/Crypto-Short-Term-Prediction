"""Configuration for the event-driven BTC mid-price research framework.

This module centralizes every runtime assumption that affects one of four
stages in the project:

1. Raw event loading and LOB reconstruction.
2. Snapshot feature construction and forward-label generation.
3. Model fitting and validation-threshold calibration.
4. Event-driven execution simulation and Optuna-based parameter search.

Keeping these values in one dataclass is important for reproducibility because
the feature cache key, the model targets, and the backtest semantics all depend
on the same configuration object.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "0313to0322 bitcoin.parquet"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"


@dataclass(slots=True)
class FrameworkConfig:
    """Central configuration used by feature building, training, and backtesting.

    The most important groups of settings are:

    - Horizon settings: define the forecast window and the purge gap used in the
      chronological train/validation/test split.
    - Execution settings: define fees, inventory controls, and how quickly the
      simulated strategy is allowed to exit.
    - Modeling settings: define the objective family, feature blacklist, and
      model hyperparameters.
    - Caching settings: determine whether an existing feature parquet remains
      valid for the current run.
    """

    data_path: Path = DEFAULT_DATA_PATH
    output_dir: Path = DEFAULT_OUTPUT_DIR
    run_version: str = "03130322_v1"
    model_type: str = "lightgbm"
    signal_objective: str = "hurdle_classifier"
    prediction_horizon_seconds: float = 120.0
    snapshot_interval_ms: int = 1000
    depth_levels: tuple[int, ...] = (1, 3, 5)
    rolling_windows_seconds: tuple[int, ...] = (30, 60, 120, 300)
    train_fraction: float = 0.65
    validation_fraction: float = 0.15
    fold_validation: str | None = 2
    fee_rate: float = 0.0004
    round_trip_fee_bps: float | None = None
    initial_cash: float = 1000.0
    buy_signal_threshold_bps: float = 0.0
    sell_signal_threshold_bps: float = 0.0
    inventory_lean: float = 0.5
    min_hold_seconds: float = 30.0
    time_decay_start_seconds: float = 90.0
    max_hold_seconds: float = 180.0
    liquidity_pressure_window_seconds: int = 30
    volatility_gate_window_seconds: int = 120
    mean_reversion_window_seconds: int = 300
    signal_hurdle_bps: float = 2.0
    execution_edge_floor_bps: float | None = None
    entry_execution_edge_floor_bps: float | None = None
    exit_execution_edge_floor_bps: float | None = None
    min_validation_signals: int = 250
    entry_score_buffer: float = 0.02
    validation_target_selected_rate: float = 0.04
    validation_min_selected_rate: float = 0.005
    validation_max_selected_rate: float = 0.15
    exit_validation_target_selected_rate: float | None = None
    exit_validation_max_selected_rate: float | None = None
    validation_turnover_penalty: float = 0.50
    require_positive_validation_edge: bool = True
    feature_blacklist_exact: tuple[str, ...] = (
        "best_bid",
        "best_ask",
        "mid",
        "microprice",
        "log_mid",
        "mid_ma_300s",
    )
    feature_blacklist_prefixes: tuple[str, ...] = ("tod_",)
    max_events: int | None = None
    random_state: int = 7
    lightgbm_params: dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "regression",
            "n_estimators": 300,
            "learning_rate": 0.04,
            "num_leaves": 31,
            "subsample": 0.7,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "min_child_samples": 200,
            "random_state": 7,
            "n_jobs": -1,
        }
    )
    ridge_alpha: float = 5.0
    early_stopping_rounds: int = 50

    def __post_init__(self) -> None:
        """Keep execution-cost reporting internally consistent.

        ``fee_rate`` is specified per side in decimal return units. The
        framework derives ``round_trip_fee_bps`` for reporting and backtest
        diagnostics only. The training labels and signal calibration are based
        on raw targets, so changing fees should not change model predictions or
        whether a signal exists in principle.
        """
        self.data_path = Path(self.data_path)
        self.output_dir = Path(self.output_dir)
        self.run_version = str(self.run_version).strip()
        if not self.run_version:
            raise ValueError("run_version must be a non-empty string.")
        if self.fold_validation is not None:
            self.fold_validation = str(self.fold_validation).strip()
            if self.fold_validation not in {"2", "4"}:
                raise ValueError("fold_validation must be None, '2', or '4'.")
        round_trip_fee_bps = 2.0 * float(self.fee_rate) * 1e4
        if self.round_trip_fee_bps is None:
            self.round_trip_fee_bps = round_trip_fee_bps
        if float(self.signal_hurdle_bps) < 0.0:
            raise ValueError("signal_hurdle_bps must be non-negative.")
        if self.execution_edge_floor_bps is None:
            self.execution_edge_floor_bps = max(float(self.signal_hurdle_bps), 0.50 * float(self.round_trip_fee_bps))
        if float(self.execution_edge_floor_bps) < float(self.signal_hurdle_bps):
            raise ValueError("execution_edge_floor_bps must be at least signal_hurdle_bps.")
        if self.entry_execution_edge_floor_bps is None:
            self.entry_execution_edge_floor_bps = float(self.signal_hurdle_bps)
        if float(self.entry_execution_edge_floor_bps) < 0.0:
            raise ValueError("entry_execution_edge_floor_bps must be non-negative.")
        if float(self.entry_execution_edge_floor_bps) > float(self.execution_edge_floor_bps):
            raise ValueError("entry_execution_edge_floor_bps cannot exceed execution_edge_floor_bps.")
        if self.exit_execution_edge_floor_bps is None:
            self.exit_execution_edge_floor_bps = float(self.signal_hurdle_bps)
        if float(self.exit_execution_edge_floor_bps) < 0.0:
            raise ValueError("exit_execution_edge_floor_bps must be non-negative.")
        if float(self.exit_execution_edge_floor_bps) > float(self.execution_edge_floor_bps):
            raise ValueError("exit_execution_edge_floor_bps cannot exceed execution_edge_floor_bps.")
        if not (0.0 < float(self.validation_min_selected_rate) <= 1.0):
            raise ValueError("validation_min_selected_rate must be in (0, 1].")
        if not (float(self.validation_min_selected_rate) <= float(self.validation_target_selected_rate) <= 1.0):
            raise ValueError("validation_target_selected_rate must be in [validation_min_selected_rate, 1].")
        if not (float(self.validation_target_selected_rate) <= float(self.validation_max_selected_rate) <= 1.0):
            raise ValueError(
                "validation_max_selected_rate must be in [validation_target_selected_rate, 1]."
            )
        if self.exit_validation_target_selected_rate is None:
            self.exit_validation_target_selected_rate = max(float(self.validation_target_selected_rate), 0.06)
        if self.exit_validation_max_selected_rate is None:
            self.exit_validation_max_selected_rate = max(float(self.validation_max_selected_rate), 0.18)
        if not (
            float(self.validation_min_selected_rate)
            <= float(self.exit_validation_target_selected_rate)
            <= float(self.exit_validation_max_selected_rate)
            <= 1.0
        ):
            raise ValueError(
                "exit validation selected-rate parameters must satisfy "
                "validation_min_selected_rate <= exit_validation_target_selected_rate <= "
                "exit_validation_max_selected_rate <= 1."
            )
        if float(self.validation_turnover_penalty) < 0.0:
            raise ValueError("validation_turnover_penalty must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the current configuration."""
        payload = asdict(self)
        payload["data_path"] = str(self.data_path)
        payload["output_dir"] = str(self.output_dir)
        return payload


def build_config_from_args(args: Any) -> FrameworkConfig:
    """Build a framework config from an argparse-like namespace."""
    config = FrameworkConfig()
    if getattr(args, "data_path", None) is not None:
        config.data_path = Path(args.data_path)
    if getattr(args, "output_dir", None) is not None:
        config.output_dir = Path(args.output_dir)
    if getattr(args, "run_version", None) is not None:
        config.run_version = str(args.run_version)
    if getattr(args, "max_events", None) is not None:
        config.max_events = int(args.max_events)
    if getattr(args, "model_type", None) is not None:
        config.model_type = str(args.model_type)
    if getattr(args, "prediction_horizon_seconds", None) is not None:
        config.prediction_horizon_seconds = float(args.prediction_horizon_seconds)
    if getattr(args, "snapshot_interval_ms", None) is not None:
        config.snapshot_interval_ms = int(args.snapshot_interval_ms)
    if getattr(args, "buy_threshold_bps", None) is not None:
        config.buy_signal_threshold_bps = float(args.buy_threshold_bps)
    if getattr(args, "sell_threshold_bps", None) is not None:
        config.sell_signal_threshold_bps = float(args.sell_threshold_bps)
    if getattr(args, "fold_validation", None) is not None:
        fold_validation = str(args.fold_validation).strip().lower()
        config.fold_validation = None if fold_validation == "none" else fold_validation
    config.__post_init__()
    return config
