"""Vectorized forecast metrics over per-window backtest rows.

Expected row columns: y_true, point, lo90, hi90, cutoff_value, horizon
(1..H step), plus model/scope grouping keys for the aggregate table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DIRECTION_HORIZON = 4
DIRECTION_EPSILON = 2.0
_REQUIRED_COLUMNS = ("y_true", "point", "lo90", "hi90")

METRIC_COLUMNS = (
    "model",
    "scope",
    "n_forecasts",
    "n_series",
    "mae",
    "rmse",
    "directional_accuracy",
    "directional_accuracy_3class",
    "coverage_90",
    "mean_interval_width",
)


def mae(df: pd.DataFrame) -> float:
    valid = _valid(df)
    return float((valid["point"] - valid["y_true"]).abs().mean())


def rmse(df: pd.DataFrame) -> float:
    valid = _valid(df)
    return float(np.sqrt(((valid["point"] - valid["y_true"]) ** 2).mean()))


def directional_accuracy(df: pd.DataFrame, *, horizon: int = DIRECTION_HORIZON) -> float:
    """Share of windows where the sign of the `horizon`-week move is predicted."""
    valid = _valid(df, extra=("cutoff_value", "horizon"))
    at_horizon = valid[valid["horizon"] == horizon]
    if at_horizon.empty:
        return float("nan")
    true_sign = np.sign(at_horizon["y_true"] - at_horizon["cutoff_value"])
    predicted_sign = np.sign(at_horizon["point"] - at_horizon["cutoff_value"])
    return float((true_sign == predicted_sign).mean())


def directional_accuracy_3class(
    df: pd.DataFrame,
    *,
    epsilon: float = DIRECTION_EPSILON,
    horizon: int = DIRECTION_HORIZON,
) -> float:
    """Share of windows where the dead-zone direction class (up/flat/down) is predicted."""
    valid = _valid(df, extra=("cutoff_value", "horizon"))
    at_horizon = valid[valid["horizon"] == horizon]
    if at_horizon.empty:
        return float("nan")
    true_delta = at_horizon["y_true"] - at_horizon["cutoff_value"]
    predicted_delta = at_horizon["point"] - at_horizon["cutoff_value"]
    true_class = np.where(true_delta > epsilon, 1, np.where(true_delta < -epsilon, -1, 0))
    predicted_class = np.where(
        predicted_delta > epsilon, 1, np.where(predicted_delta < -epsilon, -1, 0)
    )
    return float((true_class == predicted_class).mean())


def interval_coverage(df: pd.DataFrame) -> float:
    valid = _valid(df)
    covered = (valid["lo90"] <= valid["y_true"]) & (valid["y_true"] <= valid["hi90"])
    return float(covered.mean())


def mean_interval_width(df: pd.DataFrame) -> float:
    valid = _valid(df)
    return float((valid["hi90"] - valid["lo90"]).mean())


def aggregate_metrics(
    windows: pd.DataFrame,
    *,
    direction_horizon: int = DIRECTION_HORIZON,
    direction_epsilon: float = DIRECTION_EPSILON,
) -> pd.DataFrame:
    """One metrics row per (model, scope).

    ``direction_horizon`` must match the harness horizon, otherwise directional
    accuracy would silently evaluate to NaN.
    """
    if windows.empty:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    if not (windows["horizon"] == direction_horizon).any():
        raise ValueError(
            f"No rows at direction_horizon={direction_horizon}; "
            f"present horizons: {sorted(windows['horizon'].unique())}"
        )
    rows = [
        {
            "model": model,
            "scope": scope,
            "n_forecasts": len(_valid(group)),
            "n_series": group["keyword"].nunique(),
            "mae": mae(group),
            "rmse": rmse(group),
            "directional_accuracy": directional_accuracy(group, horizon=direction_horizon),
            "directional_accuracy_3class": directional_accuracy_3class(
                group, epsilon=direction_epsilon, horizon=direction_horizon
            ),
            "coverage_90": interval_coverage(group),
            "mean_interval_width": mean_interval_width(group),
        }
        for (model, scope), group in windows.groupby(["model", "scope"], sort=True)
    ]
    return pd.DataFrame(rows, columns=list(METRIC_COLUMNS))


def _valid(df: pd.DataFrame, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    required = list(_REQUIRED_COLUMNS) + list(extra)
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Missing metric columns: {sorted(missing)}")
    return df.dropna(subset=required)
