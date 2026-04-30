"""Optuna search over the standard BTC strategy run.

This search deliberately runs trials serially. Optuna's built-in ``n_jobs``
uses threads, and the event-driven backtest is a long Python loop that is
effectively GIL-bound. In practice that combination tends to produce stale
console output and worse wall-clock time rather than real speed-up.

The search still reuses the cached feature matrix and the preloaded event tape
across all trials, so serial execution avoids the console stalls without
reloading the full dataset each time.
"""

from __future__ import annotations

import argparse
import gc
from copy import deepcopy
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .backtester import run_event_driven_backtest
from .config import FrameworkConfig, build_config_from_args
from .data import load_event_data
from .metrics import build_backtest_metrics
from .modeling import train_asymmetric_models
from .pipeline import _feature_cache_dir, _load_or_build_feature_matrix, _run_output_dir
from .utils import ensure_dir, json_dump

DEFAULT_OPTUNA_TRIALS = 50
DEFAULT_OPTUNA_PARALLEL_JOBS = 1
PER_TRIAL_LIGHTGBM_THREADS = 1


def _require_optuna():
    """Import Optuna only when a search is actually executed."""
    try:
        import optuna
    except ImportError as exc:
        raise ImportError("optuna is required to run the search module. Install it with `pip install optuna`.") from exc
    return optuna


def parse_args() -> argparse.Namespace:
    """Parse Optuna search arguments."""
    parser = argparse.ArgumentParser(description="Optuna search for the BTC short-term strategy")
    parser.add_argument("--data-path", type=Path, default=None, help="Input event parquet path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for search outputs and feature cache.")
    parser.add_argument("--run-version", type=str, default=None, help="Versioned output subdirectory name.")
    parser.add_argument("--trials", type=int, default=DEFAULT_OPTUNA_TRIALS, help="Number of Optuna trials to run.")
    parser.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_OPTUNA_PARALLEL_JOBS,
        help="Requested parallel workers. The search currently forces serial execution for stability.",
    )
    parser.add_argument("--max-events", type=int, default=None, help="Optional event cap for faster search.")
    parser.add_argument("--study-name", type=str, default="btc_strategy_search", help="Name of the Optuna study.")
    return parser.parse_args()


def _clone_config(base_config: FrameworkConfig) -> FrameworkConfig:
    """Clone a config while keeping mutable fields detached."""
    cloned = deepcopy(base_config)
    cloned.lightgbm_params = dict(base_config.lightgbm_params)
    return cloned


def _suggest_config(trial: optuna.Trial, base_config: FrameworkConfig) -> tuple[FrameworkConfig, int]:
    """Suggest a bounded, practical search space for the dual-model stack."""
    config = _clone_config(base_config)
    config.signal_objective = "hurdle_classifier"
    config.fold_validation = None
    config.signal_hurdle_bps = trial.suggest_float("signal_hurdle_bps", 1.0, 5.0)
    config.entry_execution_edge_floor_bps = trial.suggest_float(
        "entry_execution_edge_floor_bps",
        1.0,
        float(config.signal_hurdle_bps),
    )
    config.exit_execution_edge_floor_bps = trial.suggest_float(
        "exit_execution_edge_floor_bps",
        1.0,
        float(config.signal_hurdle_bps),
    )
    execution_floor_lower = max(float(config.signal_hurdle_bps), 0.5 * float(config.round_trip_fee_bps))
    execution_floor_upper = max(execution_floor_lower + 1.0, float(config.round_trip_fee_bps) + 2.0)
    config.execution_edge_floor_bps = trial.suggest_float(
        "execution_edge_floor_bps",
        execution_floor_lower,
        execution_floor_upper,
    )
    config.min_validation_signals = trial.suggest_int("min_validation_signals", 100, 1200, step=100)
    config.validation_target_selected_rate = trial.suggest_float("validation_target_selected_rate", 0.02, 0.08)
    config.validation_min_selected_rate = trial.suggest_float(
        "validation_min_selected_rate",
        0.001,
        min(float(config.validation_target_selected_rate), 0.02),
    )
    config.validation_max_selected_rate = trial.suggest_float(
        "validation_max_selected_rate",
        max(float(config.validation_target_selected_rate), 0.08),
        0.20,
    )
    config.exit_validation_target_selected_rate = trial.suggest_float(
        "exit_validation_target_selected_rate",
        max(float(config.validation_target_selected_rate), 0.04),
        0.12,
    )
    config.exit_validation_max_selected_rate = trial.suggest_float(
        "exit_validation_max_selected_rate",
        max(float(config.exit_validation_target_selected_rate), 0.12),
        0.25,
    )
    config.validation_turnover_penalty = trial.suggest_float("validation_turnover_penalty", 0.25, 1.0)

    min_hold = trial.suggest_int("min_hold_seconds", 20, 75)
    time_decay_start = trial.suggest_int("time_decay_start_seconds", max(min_hold + 20, 60), 150)
    max_hold = trial.suggest_int("max_hold_seconds", max(time_decay_start + 20, 120), 240)

    config.min_hold_seconds = float(min_hold)
    config.time_decay_start_seconds = float(time_decay_start)
    config.max_hold_seconds = float(max_hold)
    config.inventory_lean = trial.suggest_float("inventory_lean", 0.0, 1.0)
    config.entry_score_buffer = trial.suggest_float("entry_score_buffer", 0.0, 0.10)

    config.lightgbm_params["n_jobs"] = PER_TRIAL_LIGHTGBM_THREADS
    config.lightgbm_params["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.08, log=True)
    config.lightgbm_params["num_leaves"] = trial.suggest_int("num_leaves", 15, 63)
    config.lightgbm_params["min_child_samples"] = trial.suggest_int("min_child_samples", 50, 400)
    config.lightgbm_params["reg_alpha"] = trial.suggest_float("reg_alpha", 0.01, 2.0, log=True)
    config.lightgbm_params["reg_lambda"] = trial.suggest_float("reg_lambda", 0.1, 5.0, log=True)
    config.lightgbm_params["subsample"] = trial.suggest_float("subsample", 0.6, 0.95)
    config.lightgbm_params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 0.95)
    min_validation_trades = trial.suggest_int("min_validation_trades", 4, 15)
    return config, min_validation_trades


def _safe_best_value(study: optuna.Study) -> float | None:
    """Return the best completed study value when available."""
    try:
        return float(study.best_value)
    except ValueError:
        return None


def _set_progress_stage(
    progress_bar: tqdm,
    study: optuna.Study,
    current_trial: int,
    total_trials: int,
    stage: str,
    last_value: float | None = None,
) -> None:
    """Refresh the Optuna progress bar with the current trial stage."""
    best_value = _safe_best_value(study)
    progress_bar.set_postfix(
        trial=f"{current_trial}/{total_trials}",
        stage=stage,
        best="nan" if best_value is None else f"{best_value:,.2f}",
        last="nan" if last_value is None else f"{last_value:,.2f}",
    )
    progress_bar.refresh()


def main() -> None:
    """Run the Optuna study and persist the ranked trials plus best params."""
    args = parse_args()
    optuna = _require_optuna()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    base_config = build_config_from_args(args)
    base_config.fold_validation = None

    ensure_dir(base_config.output_dir)
    output_dir = ensure_dir(_run_output_dir(base_config))
    cache_dir = ensure_dir(_feature_cache_dir(base_config))

    print("Running Optuna search")
    print(f"Study name: {args.study_name}")
    print(f"Trials: {args.trials}")
    print(f"Requested parallel workers: {args.jobs}")
    print("Using parallel workers: 1")
    print("Parallelism note: Optuna threaded workers were disabled because the Python backtest loop is GIL-bound.")

    events = load_event_data(base_config.data_path, max_events=base_config.max_events)
    feature_artifacts = _load_or_build_feature_matrix(events=events, config=base_config, cache_dir=cache_dir)
    feature_frame = feature_artifacts.feature_frame
    del feature_artifacts
    gc.collect()

    sampler = optuna.samplers.TPESampler(seed=base_config.random_state)
    study = optuna.create_study(direction="maximize", study_name=args.study_name, sampler=sampler)
    progress_bar = tqdm(total=args.trials, desc="Optuna search", unit="trial")

    def objective(trial: optuna.Trial) -> float:
        """Evaluate one parameter set on the standard full split and test backtest."""
        trial_number = int(trial.number) + 1
        _set_progress_stage(progress_bar, study, trial_number, args.trials, stage="train")
        progress_bar.write(f"Trial {trial_number}/{args.trials}: training")

        trial_config, min_validation_trades = _suggest_config(trial, base_config)
        training_result = train_asymmetric_models(feature_frame=feature_frame, config=trial_config)
        test_signal_frame = training_result["test_frame"]
        signal_thresholds = training_result["signal_thresholds"]

        _set_progress_stage(progress_bar, study, trial_number, args.trials, stage="backtest")
        backtest = run_event_driven_backtest(
            events=events,
            signal_frame=test_signal_frame,
            config=trial_config,
            signal_thresholds=signal_thresholds,
            show_progress=False,
        )
        metrics_row = build_backtest_metrics(
            state_df=backtest["state_df"],
            trade_df=backtest["trade_df"],
            initial_cash=trial_config.initial_cash,
        ).iloc[0]

        net_pnl = float(metrics_row["net_pnl"]) if pd.notna(metrics_row["net_pnl"]) else 0.0
        trade_count = int(metrics_row["trade_count"]) if pd.notna(metrics_row["trade_count"]) else 0
        profit_per_trade = float(metrics_row["profit_per_trade_net"]) if pd.notna(metrics_row["profit_per_trade_net"]) else 0.0
        total_traded_notional = (
            float(metrics_row["total_traded_notional"]) if pd.notna(metrics_row["total_traded_notional"]) else 0.0
        )
        roe = float(metrics_row["net_return_pct"]) if pd.notna(metrics_row["net_return_pct"]) else 0.0
        tuning_score = float((max(total_traded_notional, 0.0) ** 0.5) * ((1.0 + roe) ** 2))
        objective_value = tuning_score if trade_count >= min_validation_trades else -1e6 + tuning_score

        trial.set_user_attr("net_pnl", net_pnl)
        trial.set_user_attr("trade_count", trade_count)
        trial.set_user_attr("profit_per_trade_net", profit_per_trade)
        trial.set_user_attr("total_traded_notional", total_traded_notional)
        trial.set_user_attr("roe", roe)
        trial.set_user_attr("tuning_score", tuning_score)
        trial.set_user_attr("objective_value", objective_value)
        trial.set_user_attr("entry_threshold", float(signal_thresholds["long"]["threshold"]))
        trial.set_user_attr("exit_threshold", float(signal_thresholds["short"]["threshold"]))
        trial.set_user_attr("entry_enabled", int(signal_thresholds["long"].get("enabled", 1.0)))
        trial.set_user_attr("exit_enabled", int(signal_thresholds["short"].get("enabled", 1.0)))

        training_result.pop("long_model", None)
        training_result.pop("short_model", None)
        del training_result, backtest
        gc.collect()

        progress_bar.write(
            f"Trial {trial_number}/{args.trials} complete: score={objective_value:,.2f}, pnl={net_pnl:,.4f}, trades={trade_count}"
        )
        _set_progress_stage(progress_bar, study, trial_number, args.trials, stage="complete", last_value=objective_value)
        return objective_value

    def _progress_callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        """Advance the progress bar after each completed trial."""
        progress_bar.update(1)
        last_value = float(trial.value) if trial.value is not None else None
        _set_progress_stage(progress_bar, study, int(trial.number) + 1, args.trials, stage="queued", last_value=last_value)

    try:
        study.optimize(
            objective,
            n_trials=args.trials,
            callbacks=[_progress_callback],
            n_jobs=1,
            gc_after_trial=True,
        )
    finally:
        progress_bar.close()

    trials_frame = study.trials_dataframe()
    trials_path = output_dir / "optuna_trials.csv"
    trials_frame.to_csv(trials_path, index=False)

    ranked_trials = []
    for trial in study.trials:
        row = {
            "rank_score": float(trial.value) if trial.value is not None else float("-inf"),
            "trial_number": int(trial.number),
            "state": str(trial.state),
            "objective_value": trial.user_attrs.get("objective_value"),
            "tuning_score": trial.user_attrs.get("tuning_score"),
            "roe": trial.user_attrs.get("roe"),
            "total_traded_notional": trial.user_attrs.get("total_traded_notional"),
            "net_pnl": trial.user_attrs.get("net_pnl"),
            "trade_count": trial.user_attrs.get("trade_count"),
            "profit_per_trade_net": trial.user_attrs.get("profit_per_trade_net"),
            "entry_threshold": trial.user_attrs.get("entry_threshold"),
            "exit_threshold": trial.user_attrs.get("exit_threshold"),
            "entry_enabled": trial.user_attrs.get("entry_enabled"),
            "exit_enabled": trial.user_attrs.get("exit_enabled"),
        }
        row.update({f"param_{key}": value for key, value in trial.params.items()})
        ranked_trials.append(row)

    ranked_frame = pd.DataFrame(ranked_trials).sort_values(
        ["rank_score", "tuning_score"],
        ascending=[False, False],
        ignore_index=True,
    )
    ranked_path = output_dir / "optuna_trials_ranked.csv"
    ranked_frame.to_csv(ranked_path, index=False)

    best_payload = {
        "best_value": float(study.best_value),
        "best_params": dict(study.best_params),
        "study_name": args.study_name,
        "trials": int(args.trials),
        "requested_parallel_jobs": int(args.jobs),
        "parallel_jobs": 1,
        "parallelism_note": "Forced serial execution because the Optuna objective includes a GIL-bound Python backtest loop.",
        "max_events": base_config.max_events,
    }
    best_path = output_dir / "optuna_best_params.json"
    json_dump(best_payload, best_path)

    print(f"Saved trials: {Path(trials_path)}")
    print(f"Saved ranked trials: {Path(ranked_path)}")
    print(f"Saved best params: {Path(best_path)}")
    print(best_payload)


if __name__ == "__main__":
    main()
