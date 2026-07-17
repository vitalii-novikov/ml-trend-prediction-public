"""Scale-invariant per-series transforms for weekly trend histories (Stage 7).

Features are ratios, z-scores, slopes, and volatilities normalized by the
series' own mean level, plus own-history shape features (argmax position,
windowed diff-sign persistence) that depend only on relative ordering, not level.
Either way, multiplying the whole history by a positive constant leaves the
feature vector unchanged (up to float noise; the unit test asserts a 1e-9
relative tolerance). Absolute index levels never enter the feature vector —
the global model must not learn cross-trend level comparisons.
"""

from __future__ import annotations

import numpy as np

DEFAULT_LAGS = (1, 2, 4, 8, 12)
DEFAULT_WINDOWS = (4, 8, 16, 26, 52)
# Log-ratio smoothing in units of the series' own mean level: keeps ratios
# defined through zero weeks while preserving exact scale invariance.
LOG_SMOOTHING_ALPHA = 0.05
# Pure divide-by-zero guard for exactly-constant windows (in mean-normalized
# units). Deliberately NOT a quantization-noise filter: near-flat windows keep
# their large-but-finite z-scores, and LightGBM splits are insensitive to the
# magnitude of monotone extremes (unlike the analog model's z-reprojection,
# which needs the 0.5-index-point epsilon in analog_knn.py).
RELATIVE_STD_FLOOR = 1e-9
# Trailing diff-count for direction_persistence_w4. Shares the same numeric
# label as DEFAULT_WINDOWS[0], but this feature counts diffs, not points.
# A raw consecutive-diff run resets to 0 on a single noisy/flat week, which
# left the original monotonic-run feature nearly unused by the model
# (evaluated empirically: gain rank 41-43/45 across horizons). A window-based
# signed fraction of same-direction moves tolerates one-off noise while
# staying scale-invariant.
DIRECTION_PERSISTENCE_WINDOW = 4


def feature_names(
    lags: tuple[int, ...] = DEFAULT_LAGS,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
) -> tuple[str, ...]:
    """Stable feature-vector layout for matrix alignment at fit/predict."""
    names = ["weeks_since_alltime_high", "direction_persistence_w4"]
    for lag in lags:
        names.append(f"delta_lag{lag}")
        names.append(f"log_ratio_lag{lag}")
    for window in windows:
        names.append(f"z_last_w{window}")
        names.append(f"rel_ma_w{window}")
        names.append(f"slope_w{window}")
        names.append(f"volatility_w{window}")
    return tuple(names)


def history_features(
    values: np.ndarray,
    *,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
) -> dict[str, float]:
    """Scale-invariant features of one weekly history (oldest to newest).

    Values must be non-negative and finite; insufficient history yields NaN
    for the affected features (LightGBM handles NaN natively).
    """
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("history must be a non-empty 1-D array")
    if not np.isfinite(y).all():
        raise ValueError("history values must be finite")
    if (y < 0).any():
        raise ValueError("history values must be non-negative")

    # Tie policy: np.argmax returns the FIRST occurrence of the max — a series
    # currently sitting on a repeated plateau high reports weeks-since-first-high,
    # not 0.0. Intentional (test_all_zero_series_degrades_to_flat_features depends
    # on it), not a bug — see test_weeks_since_alltime_high_ties_to_first_occurrence.
    shape_features = {
        "weeks_since_alltime_high": float(y.size - 1 - int(np.argmax(y))),
        "direction_persistence_w4": _direction_persistence(y, DIRECTION_PERSISTENCE_WINDOW),
    }

    scale = float(y.mean())
    if scale <= 0.0:
        # All-zero series: every relative feature degenerates to "flat".
        flat = dict.fromkeys(feature_names(lags, windows), 0.0)
        flat.update(shape_features)
        return flat

    u = y / scale  # unitless, mean ~= 1
    last = float(u[-1])
    features: dict[str, float] = dict(shape_features)

    for lag in lags:
        if u.size > lag:
            previous = float(u[-lag - 1])
            features[f"delta_lag{lag}"] = last - previous
            features[f"log_ratio_lag{lag}"] = float(
                np.log((last + LOG_SMOOTHING_ALPHA) / (previous + LOG_SMOOTHING_ALPHA))
            )
        else:
            features[f"delta_lag{lag}"] = float("nan")
            features[f"log_ratio_lag{lag}"] = float("nan")

    for window in windows:
        if u.size >= window:
            features.update(_window_features(u[-window:], last=last, window=window))
        else:
            features[f"z_last_w{window}"] = float("nan")
            features[f"rel_ma_w{window}"] = float("nan")
            features[f"slope_w{window}"] = float("nan")
            features[f"volatility_w{window}"] = float("nan")

    return features


def _window_features(tail: np.ndarray, *, last: float, window: int) -> dict[str, float]:
    mean = float(tail.mean())
    std = float(tail.std())
    return {
        f"z_last_w{window}": (last - mean) / std if std > RELATIVE_STD_FLOOR else 0.0,
        f"rel_ma_w{window}": float(
            (last + LOG_SMOOTHING_ALPHA) / (mean + LOG_SMOOTHING_ALPHA) - 1.0
        ),
        f"slope_w{window}": _slope(tail),
        f"volatility_w{window}": float(np.diff(tail).std()) if tail.size >= 3 else float("nan"),
    }


def _direction_persistence(y: np.ndarray, window: int) -> float:
    """Signed fraction of same-direction weekly moves in the trailing
    `window` diffs (+1 all rising, -1 all falling, 0 balanced/flat/undefined).
    Uses fewer diffs when the history is shorter than `window`."""
    if y.size < 2:
        return 0.0
    diffs = np.diff(y)
    tail = diffs[-window:] if diffs.size >= window else diffs
    nonzero = tail[tail != 0.0]
    if nonzero.size == 0:
        return 0.0
    return float((np.sum(nonzero > 0.0) - np.sum(nonzero < 0.0)) / nonzero.size)


def _slope(tail: np.ndarray) -> float:
    """OLS slope per week of the mean-normalized tail."""
    if tail.size < 2:
        return float("nan")
    x = np.arange(tail.size, dtype=float)
    x -= x.mean()
    return float(np.dot(x, tail - tail.mean()) / np.dot(x, x))
