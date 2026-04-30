"""Dual-model training utilities for raw-edge regression and hurdle classification.

The current default research path is a hurdle-classification workflow:

- the long model predicts whether the raw long target clears a modeling hurdle,
- the short model predicts whether the raw short target clears the same hurdle,
- validation is used to convert probabilities into trading thresholds,
- test predictions are then passed to the event-driven backtester.

Execution fees are intentionally excluded from labels and signal calibration.
They are applied only in the event-driven backtest when realized PnL is
computed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

from .config import FrameworkConfig
from .features import get_feature_columns


@dataclass(slots=True)
class ChronologicalSplit:
    """Chronological train/validation/test split with time purge gaps.

    Purge gaps prevent label leakage when a snapshot near a split boundary has a
    forward horizon that overlaps the next dataset segment.
    """

    train_idx: np.ndarray
    valid_idx: np.ndarray
    test_idx: np.ndarray
    fold_label: str = "default"
    fold_number: int = 0


class FittedPredictor:
    """Thin wrapper that normalizes scoring and feature-importance access."""

    def __init__(
        self,
        model_type: str,
        task: str,
        model,
        imputer: SimpleImputer | None = None,
        fitted_feature_columns: list[str] | None = None,
    ) -> None:
        self.model_type = model_type
        self.task = task
        self.model = model
        self.imputer = imputer
        self.fitted_feature_columns = fitted_feature_columns

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return predictions or positive-class probabilities."""
        if self.fitted_feature_columns is not None:
            features = features.loc[:, self.fitted_feature_columns]
        if self.model_type == "lightgbm":
            transformed = self.imputer.transform(features)
            if self.task == "binary_classifier":
                return self.model.predict_proba(transformed)[:, 1]
            return self.model.predict(transformed)
        if self.task == "binary_classifier":
            return self.model.predict_proba(features)[:, 1]
        return self.model.predict(features)

    def feature_importance(self, feature_columns: list[str], model_name: str) -> pd.DataFrame:
        """Return feature importance in a consistent DataFrame format."""
        if self.model_type == "lightgbm":
            importance = self.model.booster_.feature_importance(importance_type="gain")
        elif self.task == "binary_classifier":
            importance = np.abs(self.model.named_steps["logistic"].coef_).reshape(-1)
        else:
            importance = np.abs(self.model.named_steps["ridge"].coef_)
        return pd.DataFrame(
            {
                "model": model_name,
                "feature": feature_columns,
                "importance": importance,
            }
        ).sort_values("importance", ascending=False, ignore_index=True)


def _filter_feature_columns(feature_columns: list[str], config: FrameworkConfig) -> list[str]:
    """Remove unstable raw-price and time-of-day features from the model input.

    This is a deliberately opinionated research guardrail. The blacklist keeps
    the model focused on microstructure and regime state rather than trivially
    learning the absolute BTC price level or short sample-specific time effects.
    """
    filtered: list[str] = []
    for column in feature_columns:
        if column in config.feature_blacklist_exact:
            continue
        if any(column.startswith(prefix) for prefix in config.feature_blacklist_prefixes):
            continue
        filtered.append(column)
    return filtered


def build_chronological_split(
    timestamps: np.ndarray,
    train_fraction: float,
    validation_fraction: float,
    purge_ms: int,
) -> ChronologicalSplit:
    """Split the dataset sequentially with purge gaps around the holdout boundaries."""
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if timestamps.size < 100:
        raise ValueError("Not enough feature rows to build a stable train/validation/test split.")

    n_rows = len(timestamps)
    train_cut = max(int(n_rows * train_fraction), 1)
    valid_cut = max(int(n_rows * (train_fraction + validation_fraction)), train_cut + 1)
    valid_cut = min(valid_cut, n_rows - 1)

    # Validation and test begin only after the forward horizon has passed the
    # previous segment boundary, which blocks direct target overlap leakage.
    train_end_ts = timestamps[train_cut - 1]
    valid_start = int(np.searchsorted(timestamps, train_end_ts + purge_ms, side="right"))
    valid_end = max(valid_cut, valid_start + 1)
    valid_end = min(valid_end, n_rows - 1)
    valid_end_ts = timestamps[valid_end - 1]
    test_start = int(np.searchsorted(timestamps, valid_end_ts + purge_ms, side="right"))
    if test_start >= n_rows:
        test_start = valid_end

    train_idx = np.arange(0, train_cut, dtype=int)
    valid_idx = np.arange(valid_start, valid_end, dtype=int)
    test_idx = np.arange(test_start, n_rows, dtype=int)
    if len(valid_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Chronological split left an empty validation or test segment.")
    return ChronologicalSplit(train_idx=train_idx, valid_idx=valid_idx, test_idx=test_idx)


def _validation_share(train_fraction: float, validation_fraction: float) -> float:
    """Return the validation share inside the pre-test history window."""
    pre_test_fraction = float(train_fraction) + float(validation_fraction)
    if pre_test_fraction <= 0.0:
        raise ValueError("train_fraction + validation_fraction must be positive.")
    if validation_fraction <= 0.0:
        raise ValueError("validation_fraction must be positive for fold validation.")
    return float(validation_fraction) / pre_test_fraction


def build_time_series_fold_splits(
    timestamps: np.ndarray,
    train_fraction: float,
    validation_fraction: float,
    purge_ms: int,
    n_folds: int,
) -> list[ChronologicalSplit]:
    """Build expanding-window folds with disjoint chronological test periods.

    Each fold uses all prior history for train/validation and the next
    chronological chunk as the test segment. The validation slice is carved out
    of the history window using the same train/validation proportion as the
    default single split.
    """
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if timestamps.size < max(100, 25 * int(n_folds)):
        raise ValueError("Not enough feature rows to build the requested time-series folds.")

    validation_share = _validation_share(train_fraction=train_fraction, validation_fraction=validation_fraction)
    # Reserve one extra warm-up chunk so the first fold has enough history for
    # both training and validation after purge gaps are applied.
    chunks = [chunk for chunk in np.array_split(np.arange(len(timestamps), dtype=int), int(n_folds) + 2) if len(chunk) > 0]
    if len(chunks) < int(n_folds) + 2:
        raise ValueError("Unable to build time-series folds with the available timestamps.")

    splits: list[ChronologicalSplit] = []
    for fold_number in range(1, int(n_folds) + 1):
        test_chunk = chunks[fold_number + 1]
        history_end = int(test_chunk[0])
        test_end = int(test_chunk[-1]) + 1
        if history_end < 3:
            raise ValueError("Fold validation needs more pre-test history before the first test segment.")

        validation_count = max(int(round(history_end * validation_share)), 1)
        train_cut = max(history_end - validation_count, 1)

        train_end_ts = timestamps[train_cut - 1]
        valid_start = int(np.searchsorted(timestamps[:history_end], train_end_ts + purge_ms, side="right"))
        valid_end = history_end
        valid_end_ts = timestamps[valid_end - 1]
        test_start = int(np.searchsorted(timestamps, valid_end_ts + purge_ms, side="right"))

        train_idx = np.arange(0, train_cut, dtype=int)
        valid_idx = np.arange(valid_start, valid_end, dtype=int)
        test_idx = np.arange(test_start, test_end, dtype=int)
        if len(valid_idx) == 0 or len(test_idx) == 0:
            raise ValueError(f"Fold {fold_number} became empty after applying purge gaps.")

        splits.append(
            ChronologicalSplit(
                train_idx=train_idx,
                valid_idx=valid_idx,
                test_idx=test_idx,
                fold_label=f"fold_{fold_number}",
                fold_number=fold_number,
            )
        )
    return splits


def _lightgbm_params(config: FrameworkConfig, task: str) -> dict[str, object]:
    """Return LightGBM parameters for the requested task."""
    params = dict(config.lightgbm_params)
    params["random_state"] = config.random_state
    params["objective"] = "binary" if task == "binary_classifier" else "regression"
    return params


def _fit_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    config: FrameworkConfig,
    task: str,
) -> FittedPredictor:
    """Train a LightGBM model with median imputation and early stopping.

    Median imputation is used because the feature matrix intentionally contains
    NaNs from trailing-window warm-up periods and sanitized degenerate moments.
    """
    if lgb is None:
        raise ImportError("lightgbm is required when config.model_type='lightgbm'.")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train_arr = imputer.fit_transform(X_train)
    X_valid_arr = imputer.transform(X_valid)

    params = _lightgbm_params(config=config, task=task)
    if task == "binary_classifier":
        model = lgb.LGBMClassifier(**params)
    else:
        model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train_arr,
        y_train.to_numpy(dtype=float if task == "regression" else int),
        eval_set=[(X_valid_arr, y_valid.to_numpy(dtype=float if task == "regression" else int))],
        callbacks=[
            lgb.early_stopping(config.early_stopping_rounds),
            lgb.log_evaluation(0),
        ],
    )
    return FittedPredictor(
        model_type="lightgbm",
        task=task,
        model=model,
        imputer=imputer,
        fitted_feature_columns=list(X_train.columns),
    )


def _fit_linear_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: FrameworkConfig,
    task: str,
) -> FittedPredictor:
    """Train a linear baseline model for the requested task."""
    if task == "binary_classifier":
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("logistic", LogisticRegression(max_iter=1000, random_state=config.random_state)),
            ]
        )
    else:
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=config.ridge_alpha)),
            ]
        )
    pipeline.fit(X_train, y_train.to_numpy(dtype=float if task == "regression" else int))
    return FittedPredictor(
        model_type="ridge",
        task=task,
        model=pipeline,
        fitted_feature_columns=list(X_train.columns),
    )


def fit_predictor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    config: FrameworkConfig,
    task: str,
) -> FittedPredictor:
    """Dispatch to the configured model family for the requested task."""
    if config.model_type.lower() == "lightgbm":
        return _fit_lightgbm(
            X_train=X_train,
            y_train=y_train,
            X_valid=X_valid,
            y_valid=y_valid,
            config=config,
            task=task,
        )
    if config.model_type.lower() == "ridge":
        return _fit_linear_baseline(X_train=X_train, y_train=y_train, config=config, task=task)
    raise ValueError(f"Unsupported model_type={config.model_type!r}. Use 'lightgbm' or 'ridge'.")


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC AUC when both classes are present."""
    if np.unique(y_true).size < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))


def _safe_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute average precision when positives are present."""
    if np.sum(y_true) == 0:
        return np.nan
    return float(average_precision_score(y_true, y_score))


def _regression_metric_row(model_name: str, split_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | str]:
    """Build a compact regression metric row."""
    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(valid_mask):
        return {
            "metric_type": "regression",
            "model": model_name,
            "split": split_name,
            "mae": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
            "correlation": np.nan,
            "sign_hit_rate": np.nan,
        }
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]
    corr = np.corrcoef(y_true, y_pred)[0, 1] if y_true.size > 1 else np.nan
    r2 = float(r2_score(y_true, y_pred)) if y_true.size > 1 else np.nan
    return {
        "metric_type": "regression",
        "model": model_name,
        "split": split_name,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2,
        "correlation": float(corr) if np.isfinite(corr) else np.nan,
        "sign_hit_rate": float(np.mean(np.sign(y_true) == np.sign(y_pred))),
    }


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Create a compact monotonic grid of probability thresholds.

    The grid is based on quantiles rather than a dense linspace because the
    score distribution is often highly concentrated around a narrow range.
    """
    quantiles = np.linspace(0.50, 0.999, 60)
    thresholds = np.unique(np.quantile(scores, quantiles))
    thresholds = thresholds[np.isfinite(thresholds)]
    if thresholds.size == 0:
        return np.array([0.5], dtype=float)
    return thresholds.astype(float, copy=False)


def _selected_rate_penalty(selected_rate: float, target_selected_rate: float, penalty_exponent: float) -> float:
    """Softly penalize thresholds that stray too far from the target coverage."""
    if penalty_exponent <= 0.0:
        return 1.0
    safe_selected_rate = max(float(selected_rate), 1e-12)
    safe_target_rate = max(float(target_selected_rate), 1e-12)
    rate_ratio = max(safe_selected_rate / safe_target_rate, safe_target_rate / safe_selected_rate)
    return float(rate_ratio**penalty_exponent)


def _target_floor_candidates(primary_floor_bps: float, hurdle_bps: float) -> list[float]:
    """Return progressively relaxed economic floors for threshold calibration.

    The first attempt uses the full execution floor. If that produces no viable
    threshold, the search relaxes toward the modeling hurdle instead of forcing
    the strategy fully flat.
    """
    candidates = [float(primary_floor_bps)]
    if primary_floor_bps > hurdle_bps:
        midpoint = max(float(hurdle_bps), 0.5 * (float(primary_floor_bps) + float(hurdle_bps)))
        for candidate in (midpoint, float(hurdle_bps)):
            if all(abs(candidate - existing) > 1e-12 for existing in candidates):
                candidates.append(float(candidate))
    return candidates


def _select_probability_threshold(
    scores: np.ndarray,
    raw_targets_bps: np.ndarray,
    target_floor_bps: float,
    min_signals: int,
    require_positive_edge: bool,
    target_selected_rate: float,
    min_selected_rate: float,
    max_selected_rate: float,
    selected_rate_penalty_exponent: float,
    candidate_target_floors: list[float] | None = None,
) -> dict[str, float]:
    """Choose a validation probability threshold using raw-target edge with coverage control.

    A threshold is considered viable only if:

    - enough validation signals survive,
    - the selected rows beat the modeling floor on average,
    - and the resulting rule has the best mean-excess-times-coverage trade-off.
    """
    valid_mask = np.isfinite(scores) & np.isfinite(raw_targets_bps)
    scores = scores[valid_mask]
    raw_targets_bps = raw_targets_bps[valid_mask]
    if scores.size == 0:
        return {
            "threshold": 0.5,
            "selected_count": 0.0,
            "selected_rate": 0.0,
            "mean_target_bps": np.nan,
            "mean_excess_bps": np.nan,
            "hit_rate": np.nan,
            "requested_target_floor_bps": float(target_floor_bps),
            "used_target_floor_bps": np.nan,
            "selected_rate_penalty": np.nan,
            "objective": np.nan,
            "enabled": 0.0,
        }

    candidates = _candidate_thresholds(scores)
    relaxed_min_signals = max(25, min_signals // 5)
    min_rate_count = max(int(np.ceil(float(min_selected_rate) * len(scores))), 1)
    best_summary: dict[str, float] | None = None
    floor_candidates = candidate_target_floors or [float(target_floor_bps)]

    for current_floor_bps in floor_candidates:
        best_summary = None
        for min_count in (min_signals, relaxed_min_signals, 1):
            required_count = max(int(min_count), min_rate_count)
            for threshold in candidates:
                selected = scores >= threshold
                count = int(np.sum(selected))
                if count < required_count:
                    continue
                selected_rate = float(count / len(scores))
                if selected_rate > float(max_selected_rate):
                    continue
                selected_targets = raw_targets_bps[selected]
                mean_target = float(np.mean(selected_targets))
                mean_excess = mean_target - float(current_floor_bps)
                if require_positive_edge and mean_excess <= 0.0:
                    continue
                hit_rate = float(np.mean(selected_targets > current_floor_bps))
                selected_rate_penalty = _selected_rate_penalty(
                    selected_rate=selected_rate,
                    target_selected_rate=float(target_selected_rate),
                    penalty_exponent=float(selected_rate_penalty_exponent),
                )
                objective = mean_excess * np.sqrt(count) / selected_rate_penalty
                summary = {
                    "threshold": float(threshold),
                    "selected_count": float(count),
                    "selected_rate": selected_rate,
                    "mean_target_bps": mean_target,
                    "mean_excess_bps": mean_excess,
                    "hit_rate": hit_rate,
                    "requested_target_floor_bps": float(target_floor_bps),
                    "used_target_floor_bps": float(current_floor_bps),
                    "selected_rate_penalty": float(selected_rate_penalty),
                    "objective": objective,
                    "enabled": 1.0,
                }
                if best_summary is None:
                    best_summary = summary
                    continue
                if summary["objective"] > best_summary["objective"] + 1e-12:
                    best_summary = summary
                    continue
                if (
                    abs(summary["objective"] - best_summary["objective"]) <= 1e-12
                    and summary["mean_excess_bps"] > best_summary["mean_excess_bps"]
                ):
                    best_summary = summary
            if best_summary is not None:
                break
        if best_summary is not None:
            break

    if best_summary is None:
        base_rate = float(np.mean(raw_targets_bps > target_floor_bps))
        return {
            "threshold": float(np.inf),
            "selected_count": 0.0,
            "selected_rate": 0.0,
            "mean_target_bps": np.nan,
            "mean_excess_bps": np.nan,
            "hit_rate": base_rate,
            "requested_target_floor_bps": float(target_floor_bps),
            "used_target_floor_bps": np.nan,
            "selected_rate_penalty": np.nan,
            "objective": np.nan,
            "enabled": 0.0,
        }
    return best_summary


def _classification_metric_row(
    model_name: str,
    split_name: str,
    y_true_hit: np.ndarray,
    y_score: np.ndarray,
    raw_target_bps: np.ndarray,
    hurdle_bps: float,
    calibration_floor_bps: float,
    threshold: float,
) -> dict[str, float | str]:
    """Build classification metrics aligned with the modeling hurdle.

    ``selected_mean_target_bps`` is the most trading-relevant field here because
    it tells us what the raw forward edge looks like once the threshold is
    applied to a split.
    """
    valid_mask = np.isfinite(y_true_hit) & np.isfinite(y_score) & np.isfinite(raw_target_bps)
    if not np.any(valid_mask):
        return {
            "metric_type": "classification",
            "model": model_name,
            "split": split_name,
            "hurdle_bps": hurdle_bps,
            "calibration_floor_bps": calibration_floor_bps,
            "threshold": threshold,
            "auc": np.nan,
            "average_precision": np.nan,
            "brier": np.nan,
            "positive_rate": np.nan,
            "selected_rate": np.nan,
            "selected_count": 0,
            "precision_at_threshold": np.nan,
            "recall_at_threshold": np.nan,
            "selected_mean_target_bps": np.nan,
            "selected_mean_excess_bps": np.nan,
            "selected_mean_excess_vs_hurdle_bps": np.nan,
        }
    y_true_hit = y_true_hit[valid_mask].astype(int)
    y_score = y_score[valid_mask]
    raw_target_bps = raw_target_bps[valid_mask]
    selected = y_score >= threshold
    selected_count = int(np.sum(selected))
    precision = float(np.mean(y_true_hit[selected])) if selected_count else np.nan
    recall = float(np.sum(y_true_hit[selected]) / max(np.sum(y_true_hit), 1)) if np.sum(y_true_hit) else np.nan
    selected_mean_target = float(np.mean(raw_target_bps[selected])) if selected_count else np.nan
    return {
        "metric_type": "classification",
        "model": model_name,
        "split": split_name,
        "hurdle_bps": hurdle_bps,
        "calibration_floor_bps": calibration_floor_bps,
        "threshold": float(threshold),
        "auc": _safe_auc(y_true_hit, y_score),
        "average_precision": _safe_average_precision(y_true_hit, y_score),
        "brier": float(brier_score_loss(y_true_hit, y_score)),
        "positive_rate": float(np.mean(y_true_hit)),
        "selected_rate": float(np.mean(selected)),
        "selected_count": selected_count,
        "precision_at_threshold": precision,
        "recall_at_threshold": recall,
        "selected_mean_target_bps": selected_mean_target,
        "selected_mean_excess_bps": (
            selected_mean_target - float(calibration_floor_bps) if np.isfinite(selected_mean_target) else np.nan
        ),
        "selected_mean_excess_vs_hurdle_bps": (
            selected_mean_target - float(hurdle_bps) if np.isfinite(selected_mean_target) else np.nan
        ),
    }


def _build_calibration_frame(signal_thresholds: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Flatten validation-derived signal thresholds into a DataFrame."""
    rows = []
    for model_name, summary in signal_thresholds.items():
        row = {"model": model_name}
        row.update(summary)
        rows.append(row)
    return pd.DataFrame(rows)


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute a Pearson correlation with finite-value guards."""
    valid = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(valid)) < 3:
        return np.nan
    corr = np.corrcoef(x[valid], y[valid])[0, 1]
    return float(corr) if np.isfinite(corr) else np.nan


def _build_feature_correlation_frame(
    modeling_frame: pd.DataFrame,
    feature_columns: list[str],
    test_idx: np.ndarray,
) -> pd.DataFrame:
    """Rank features by test-set correlation with the horizon future return and raw targets.

    This is a research diagnostic rather than a model input. It helps identify
    which factor families have standalone directional content on the test set.
    """
    test_frame = modeling_frame.iloc[test_idx].reset_index(drop=True)
    future_return = test_frame["future_mid_return_bps"].to_numpy(dtype=float)
    long_target = test_frame["target_long_bps"].to_numpy(dtype=float)
    short_target = test_frame["target_short_bps"].to_numpy(dtype=float)

    rows = []
    for feature in feature_columns:
        values = test_frame[feature].to_numpy(dtype=float)
        corr_future = _safe_corr(values, future_return)
        corr_long = _safe_corr(values, long_target)
        corr_short = _safe_corr(values, short_target)
        rows.append(
            {
                "feature": feature,
                "test_corr_future_mid_return_bps": corr_future,
                "test_corr_target_long_bps": corr_long,
                "test_corr_target_short_bps": corr_short,
                "abs_test_corr_future_mid_return_bps": abs(corr_future) if np.isfinite(corr_future) else np.nan,
            }
        )
    correlation_frame = pd.DataFrame(rows)
    correlation_frame = correlation_frame.sort_values(
        "abs_test_corr_future_mid_return_bps",
        ascending=False,
        ignore_index=True,
    )
    correlation_frame["future_return_corr_rank"] = np.arange(1, len(correlation_frame) + 1, dtype=int)
    return correlation_frame


def _add_fold_metadata(frame: pd.DataFrame, split: ChronologicalSplit) -> pd.DataFrame:
    """Attach fold identifiers to an output frame."""
    annotated = frame.copy()
    annotated["fold"] = split.fold_label
    annotated["fold_number"] = split.fold_number
    return annotated


def _append_average_metric_rows(metrics_frame: pd.DataFrame) -> pd.DataFrame:
    """Append fold-averaged metric rows when multiple folds are present."""
    if metrics_frame.empty or metrics_frame["fold"].nunique(dropna=True) <= 1:
        return metrics_frame

    numeric_columns = [
        column
        for column in metrics_frame.columns
        if column not in {"fold", "fold_number", "metric_type", "model", "split"}
        and pd.api.types.is_numeric_dtype(metrics_frame[column])
    ]
    average_frame = (
        metrics_frame.groupby(["metric_type", "model", "split"], dropna=False)[numeric_columns]
        .mean()
        .reset_index()
    )
    average_frame["fold"] = "average"
    average_frame["fold_number"] = np.nan

    combined = pd.concat([metrics_frame, average_frame], ignore_index=True, sort=False)
    if "fold_number" in combined.columns:
        sort_key = combined["fold_number"].fillna(float("inf"))
        combined = (
            combined.assign(_fold_sort=sort_key)
            .sort_values(["_fold_sort", "metric_type", "model", "split"], ignore_index=True)
            .drop(columns="_fold_sort")
        )
    return combined


def _train_hurdle_classifiers(
    modeling_frame: pd.DataFrame,
    feature_columns: list[str],
    split: ChronologicalSplit,
    config: FrameworkConfig,
) -> dict[str, object]:
    """Train long/short hurdle classifiers and calibrate raw-target thresholds."""
    X = modeling_frame[feature_columns]
    train_features = X.iloc[split.train_idx]
    valid_features = X.iloc[split.valid_idx]

    hurdle_bps = float(config.signal_hurdle_bps)
    entry_floor_bps = float(config.entry_execution_edge_floor_bps)
    exit_floor_bps = float(config.exit_execution_edge_floor_bps)
    long_calibration_floor_candidates = _target_floor_candidates(
        primary_floor_bps=entry_floor_bps,
        hurdle_bps=hurdle_bps,
    )
    short_calibration_floor_candidates = _target_floor_candidates(
        primary_floor_bps=exit_floor_bps,
        hurdle_bps=hurdle_bps,
    )
    # The hurdle labels ask a binary trading question on the raw target only.
    # Transaction costs are applied later in the backtest, not inside the
    # label definition.
    long_hurdle_hit = (modeling_frame["target_long_bps"] > hurdle_bps).astype(np.int8, copy=False)
    short_hurdle_hit = (modeling_frame["target_short_bps"] > hurdle_bps).astype(np.int8, copy=False)

    long_model = fit_predictor(
        X_train=train_features,
        y_train=long_hurdle_hit.iloc[split.train_idx],
        X_valid=valid_features,
        y_valid=long_hurdle_hit.iloc[split.valid_idx],
        config=config,
        task="binary_classifier",
    )
    short_model = fit_predictor(
        X_train=train_features,
        y_train=short_hurdle_hit.iloc[split.train_idx],
        X_valid=valid_features,
        y_valid=short_hurdle_hit.iloc[split.valid_idx],
        config=config,
        task="binary_classifier",
    )

    scored_frame = modeling_frame[
        [
            "timestampms",
            "seq",
            "event_index",
            "best_bid",
            "best_ask",
            "mid",
            "target_long_bps",
            "target_short_bps",
        ]
    ].copy()
    scored_frame["long_hurdle_hit"] = long_hurdle_hit.to_numpy(dtype=np.int8, copy=False)
    scored_frame["short_hurdle_hit"] = short_hurdle_hit.to_numpy(dtype=np.int8, copy=False)
    scored_frame["pred_long_prob"] = long_model.predict(X)
    scored_frame["pred_short_prob"] = short_model.predict(X)
    scored_frame["split"] = "train"
    scored_frame.loc[split.valid_idx, "split"] = "validation"
    scored_frame.loc[split.test_idx, "split"] = "test"

    # Thresholds are chosen exclusively on validation, then frozen for test.
    signal_thresholds = {
        "long": _select_probability_threshold(
            scores=scored_frame["pred_long_prob"].iloc[split.valid_idx].to_numpy(dtype=float),
            raw_targets_bps=scored_frame["target_long_bps"].iloc[split.valid_idx].to_numpy(dtype=float),
            target_floor_bps=entry_floor_bps,
            min_signals=config.min_validation_signals,
            require_positive_edge=bool(config.require_positive_validation_edge),
            target_selected_rate=float(config.validation_target_selected_rate),
            min_selected_rate=float(config.validation_min_selected_rate),
            max_selected_rate=float(config.validation_max_selected_rate),
            selected_rate_penalty_exponent=float(config.validation_turnover_penalty),
            candidate_target_floors=long_calibration_floor_candidates,
        ),
        "short": _select_probability_threshold(
            scores=scored_frame["pred_short_prob"].iloc[split.valid_idx].to_numpy(dtype=float),
            raw_targets_bps=scored_frame["target_short_bps"].iloc[split.valid_idx].to_numpy(dtype=float),
            target_floor_bps=exit_floor_bps,
            min_signals=config.min_validation_signals,
            require_positive_edge=bool(config.require_positive_validation_edge),
            target_selected_rate=float(config.exit_validation_target_selected_rate),
            min_selected_rate=float(config.validation_min_selected_rate),
            max_selected_rate=float(config.exit_validation_max_selected_rate),
            selected_rate_penalty_exponent=float(config.validation_turnover_penalty),
            candidate_target_floors=short_calibration_floor_candidates,
        ),
    }

    metric_rows = []
    for split_name, split_idx in {
        "train": split.train_idx,
        "validation": split.valid_idx,
        "test": split.test_idx,
    }.items():
        metric_rows.append(
            _classification_metric_row(
                "long",
                split_name,
                scored_frame["long_hurdle_hit"].iloc[split_idx].to_numpy(dtype=int),
                scored_frame["pred_long_prob"].iloc[split_idx].to_numpy(dtype=float),
                scored_frame["target_long_bps"].iloc[split_idx].to_numpy(dtype=float),
                hurdle_bps=hurdle_bps,
                calibration_floor_bps=float(signal_thresholds["long"].get("used_target_floor_bps", entry_floor_bps)),
                threshold=float(signal_thresholds["long"]["threshold"]),
            )
        )
        metric_rows.append(
            _classification_metric_row(
                "short",
                split_name,
                scored_frame["short_hurdle_hit"].iloc[split_idx].to_numpy(dtype=int),
                scored_frame["pred_short_prob"].iloc[split_idx].to_numpy(dtype=float),
                scored_frame["target_short_bps"].iloc[split_idx].to_numpy(dtype=float),
                hurdle_bps=hurdle_bps,
                calibration_floor_bps=float(signal_thresholds["short"].get("used_target_floor_bps", exit_floor_bps)),
                threshold=float(signal_thresholds["short"]["threshold"]),
            )
        )

    importance_frame = pd.concat(
        [
            long_model.feature_importance(feature_columns, model_name="long"),
            short_model.feature_importance(feature_columns, model_name="short"),
        ],
        ignore_index=True,
    )

    test_frame = scored_frame.loc[split.test_idx].reset_index(drop=True).copy()
    validation_frame = scored_frame.loc[split.valid_idx].reset_index(drop=True).copy()
    validation_frame["entry_signal_threshold"] = float(signal_thresholds["long"]["threshold"])
    validation_frame["exit_signal_threshold"] = float(signal_thresholds["short"]["threshold"])
    validation_frame["entry_signal_enabled"] = int(signal_thresholds["long"].get("enabled", 1.0))
    validation_frame["exit_signal_enabled"] = int(signal_thresholds["short"].get("enabled", 1.0))
    test_frame["entry_signal_threshold"] = float(signal_thresholds["long"]["threshold"])
    test_frame["exit_signal_threshold"] = float(signal_thresholds["short"]["threshold"])
    test_frame["entry_signal_enabled"] = int(signal_thresholds["long"].get("enabled", 1.0))
    test_frame["exit_signal_enabled"] = int(signal_thresholds["short"].get("enabled", 1.0))

    return {
        "metrics_frame": _add_fold_metadata(pd.DataFrame(metric_rows), split=split),
        "importance_frame": _add_fold_metadata(importance_frame, split=split),
        "scored_frame": _add_fold_metadata(scored_frame, split=split),
        "validation_frame": _add_fold_metadata(validation_frame, split=split),
        "test_frame": _add_fold_metadata(test_frame, split=split),
        "signal_thresholds": signal_thresholds,
        "calibration_frame": _add_fold_metadata(_build_calibration_frame(signal_thresholds), split=split),
        "feature_correlation_frame": _add_fold_metadata(
            _build_feature_correlation_frame(
                modeling_frame=modeling_frame,
                feature_columns=feature_columns,
                test_idx=split.test_idx,
            ),
            split=split,
        ),
        "long_model": long_model,
        "short_model": short_model,
        "score_columns": {"long": "pred_long_prob", "short": "pred_short_prob"},
    }


def _train_regressors(
    modeling_frame: pd.DataFrame,
    feature_columns: list[str],
    split: ChronologicalSplit,
    config: FrameworkConfig,
) -> dict[str, object]:
    """Train long/short regressors and keep fixed score thresholds.

    This path is retained as a baseline. The default live path uses hurdle
    classification because it aligns more directly with trade/no-trade logic.
    """
    X = modeling_frame[feature_columns]
    train_features = X.iloc[split.train_idx]
    valid_features = X.iloc[split.valid_idx]

    long_model = fit_predictor(
        X_train=train_features,
        y_train=modeling_frame["target_long_bps"].iloc[split.train_idx],
        X_valid=valid_features,
        y_valid=modeling_frame["target_long_bps"].iloc[split.valid_idx],
        config=config,
        task="regression",
    )
    short_model = fit_predictor(
        X_train=train_features,
        y_train=modeling_frame["target_short_bps"].iloc[split.train_idx],
        X_valid=valid_features,
        y_valid=modeling_frame["target_short_bps"].iloc[split.valid_idx],
        config=config,
        task="regression",
    )

    scored_frame = modeling_frame[
        [
            "timestampms",
            "seq",
            "event_index",
            "best_bid",
            "best_ask",
            "mid",
            "target_long_bps",
            "target_short_bps",
        ]
    ].copy()
    scored_frame["pred_long_score"] = long_model.predict(X)
    scored_frame["pred_short_score"] = short_model.predict(X)
    scored_frame["split"] = "train"
    scored_frame.loc[split.valid_idx, "split"] = "validation"
    scored_frame.loc[split.test_idx, "split"] = "test"

    metric_rows = []
    for split_name, split_idx in {
        "train": split.train_idx,
        "validation": split.valid_idx,
        "test": split.test_idx,
    }.items():
        metric_rows.append(
            _regression_metric_row(
                "long",
                split_name,
                scored_frame["target_long_bps"].iloc[split_idx].to_numpy(dtype=float),
                scored_frame["pred_long_score"].iloc[split_idx].to_numpy(dtype=float),
            )
        )
        metric_rows.append(
            _regression_metric_row(
                "short",
                split_name,
                scored_frame["target_short_bps"].iloc[split_idx].to_numpy(dtype=float),
                scored_frame["pred_short_score"].iloc[split_idx].to_numpy(dtype=float),
            )
        )

    importance_frame = pd.concat(
        [
            long_model.feature_importance(feature_columns, model_name="long"),
            short_model.feature_importance(feature_columns, model_name="short"),
        ],
        ignore_index=True,
    )

    test_frame = scored_frame.loc[split.test_idx].reset_index(drop=True).copy()
    validation_frame = scored_frame.loc[split.valid_idx].reset_index(drop=True).copy()
    signal_thresholds = {
        "long": {"threshold": float(config.buy_signal_threshold_bps), "enabled": 1.0},
        "short": {"threshold": float(config.sell_signal_threshold_bps), "enabled": 1.0},
    }
    validation_frame["entry_signal_threshold"] = float(config.buy_signal_threshold_bps)
    validation_frame["exit_signal_threshold"] = float(config.sell_signal_threshold_bps)
    validation_frame["entry_signal_enabled"] = 1
    validation_frame["exit_signal_enabled"] = 1
    test_frame["entry_signal_threshold"] = float(config.buy_signal_threshold_bps)
    test_frame["exit_signal_threshold"] = float(config.sell_signal_threshold_bps)
    test_frame["entry_signal_enabled"] = 1
    test_frame["exit_signal_enabled"] = 1

    return {
        "metrics_frame": _add_fold_metadata(pd.DataFrame(metric_rows), split=split),
        "importance_frame": _add_fold_metadata(importance_frame, split=split),
        "scored_frame": _add_fold_metadata(scored_frame, split=split),
        "validation_frame": _add_fold_metadata(validation_frame, split=split),
        "test_frame": _add_fold_metadata(test_frame, split=split),
        "signal_thresholds": signal_thresholds,
        "calibration_frame": _add_fold_metadata(_build_calibration_frame(signal_thresholds), split=split),
        "feature_correlation_frame": _add_fold_metadata(
            _build_feature_correlation_frame(
                modeling_frame=modeling_frame,
                feature_columns=feature_columns,
                test_idx=split.test_idx,
            ),
            split=split,
        ),
        "long_model": long_model,
        "short_model": short_model,
        "score_columns": {"long": "pred_long_score", "short": "pred_short_score"},
    }


def _train_split(
    modeling_frame: pd.DataFrame,
    feature_columns: list[str],
    split: ChronologicalSplit,
    config: FrameworkConfig,
) -> dict[str, object]:
    """Train the configured objective on one chronological split."""
    if config.signal_objective == "hurdle_classifier":
        return _train_hurdle_classifiers(
            modeling_frame=modeling_frame,
            feature_columns=feature_columns,
            split=split,
            config=config,
        )
    if config.signal_objective == "regression":
        return _train_regressors(
            modeling_frame=modeling_frame,
            feature_columns=feature_columns,
            split=split,
            config=config,
        )
    raise ValueError(
        f"Unsupported signal_objective={config.signal_objective!r}. Use 'hurdle_classifier' or 'regression'."
    )


def train_asymmetric_models(feature_frame: pd.DataFrame, config: FrameworkConfig) -> dict[str, object]:
    """Train distinct long and short models and return scored snapshots.

    The returned payload always includes:

    - evaluation scored snapshots,
    - validation and test signal frames,
    - model metrics,
    - feature importance and feature/target correlation diagnostics,
    - frozen thresholds used by the backtester.
    """
    modeling_frame = (
        feature_frame.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["target_long_bps", "target_short_bps"])
        .reset_index(drop=True)
    )
    # Non-finite values are sanitized before fitting so cached feature matrices
    # remain usable even if earlier runs were built before a feature fix.
    feature_columns = _filter_feature_columns(
        [
            column
            for column in get_feature_columns(modeling_frame)
            if modeling_frame[column].notna().any()
        ],
        config=config,
    )
    if not feature_columns:
        raise ValueError("Feature filtering removed every model column.")
    timestamps = modeling_frame["timestampms"].to_numpy(dtype=np.int64)
    purge_ms = int(round(config.prediction_horizon_seconds * 1000.0))
    if config.fold_validation is None:
        splits = [
            build_chronological_split(
                timestamps=timestamps,
                train_fraction=config.train_fraction,
                validation_fraction=config.validation_fraction,
                purge_ms=purge_ms,
            )
        ]
    else:
        splits = build_time_series_fold_splits(
            timestamps=timestamps,
            train_fraction=config.train_fraction,
            validation_fraction=config.validation_fraction,
            purge_ms=purge_ms,
            n_folds=int(config.fold_validation),
        )

    fold_results: list[dict[str, object]] = []
    metrics_frames: list[pd.DataFrame] = []
    importance_frames: list[pd.DataFrame] = []
    scored_frames: list[pd.DataFrame] = []
    validation_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    feature_correlation_frames: list[pd.DataFrame] = []
    single_split_result: dict[str, object] | None = None
    last_score_columns: dict[str, str] | None = None

    for split in splits:
        split_result = _train_split(
            modeling_frame=modeling_frame,
            feature_columns=feature_columns,
            split=split,
            config=config,
        )
        if len(splits) == 1:
            single_split_result = split_result
        metrics_frames.append(split_result["metrics_frame"])
        importance_frames.append(split_result["importance_frame"])
        scored_frames.append(split_result["scored_frame"])
        validation_frames.append(split_result["validation_frame"])
        test_frames.append(split_result["test_frame"])
        calibration_frames.append(split_result["calibration_frame"])
        feature_correlation_frames.append(split_result["feature_correlation_frame"])
        last_score_columns = split_result["score_columns"]
        fold_results.append(
            {
                "fold": split.fold_label,
                "fold_number": split.fold_number,
                "split": split,
                "validation_frame": split_result["validation_frame"],
                "test_frame": split_result["test_frame"],
                "signal_thresholds": split_result["signal_thresholds"],
            }
        )

    metrics_frame = pd.concat(metrics_frames, ignore_index=True)
    metrics_frame = _append_average_metric_rows(metrics_frame)

    combined_scored = pd.concat(scored_frames, ignore_index=True)
    if len(splits) > 1:
        combined_scored = combined_scored[combined_scored["split"].isin(["validation", "test"])].reset_index(drop=True)

    result: dict[str, object] = {
        "metrics_frame": metrics_frame,
        "importance_frame": pd.concat(importance_frames, ignore_index=True),
        "scored_frame": combined_scored,
        "validation_frame": pd.concat(validation_frames, ignore_index=True),
        "test_frame": pd.concat(test_frames, ignore_index=True),
        "calibration_frame": pd.concat(calibration_frames, ignore_index=True),
        "feature_correlation_frame": pd.concat(feature_correlation_frames, ignore_index=True),
        "feature_columns": feature_columns,
        "splits": splits,
        "fold_results": fold_results,
        "score_columns": last_score_columns or {},
    }

    if len(splits) == 1:
        assert single_split_result is not None
        result.update(
            {
                "signal_thresholds": single_split_result["signal_thresholds"],
                "long_model": single_split_result["long_model"],
                "short_model": single_split_result["short_model"],
                "split": splits[0],
            }
        )
    else:
        result.update({"signal_thresholds": None, "long_model": None, "short_model": None, "split": None})
    return result
