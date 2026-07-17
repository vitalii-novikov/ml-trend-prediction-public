"""Analog kNN forecaster over MASS distance profiles (Stage 6).

Shape matching is scale-free: the 16-week query tail and every candidate
window are z-normalized (MASS does this internally), and analog continuations
are re-projected into the query's own scale before averaging.

Anti-leakage (sacred, docs/models-and-evaluation.md): a candidate window plus
its full ``horizon``-week continuation must end at or before the query cutoff
BY CALENDAR DATE. The cutoff is the last week of the provided history; the
library holds full-length series, so the date mask is applied on every call.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd
import stumpy

from src.evaluate.eligibility import training_eligible_keywords
from src.schema import ForecastOutput

TARGET_SOURCE = "google search"
DEFAULT_WINDOW_WEEKS = 16
DEFAULT_TOP_K = 20
DEFAULT_QUANTILES = (0.05, 0.95)
# Minimum window std for a meaningful z-normalization. The Trends index is
# integer-quantized 0-100: a 16-week window with std below half a point is
# effectively flat, and dividing by its std would amplify quantization noise
# into extreme re-projected continuations.
VARIANCE_EPSILON = 0.5


@dataclass(frozen=True)
class AnalogSeries:
    keyword: str
    weeks: np.ndarray  # datetime64[ns], weekly ascending
    values: np.ndarray  # float64


@dataclass(frozen=True)
class AnalogLibrary:
    series: tuple[AnalogSeries, ...]

    @property
    def keywords(self) -> set[str]:
        return {item.keyword for item in self.series}


@dataclass(frozen=True)
class AnalogMatch:
    keyword: str
    window_end: pd.Timestamp
    distance: float
    weight: float
    continuation: tuple[float, ...]  # already in the query's scale


def build_analog_library(
    panel_df: pd.DataFrame,
    trend_terms_df: pd.DataFrame,
    holdout_trend_ids: set[int],
    *,
    source: str = TARGET_SOURCE,
) -> AnalogLibrary:
    """Training-eligible google-search series, filtered via the sacred rule."""
    _require_columns(panel_df, {"keyword", "source", "week", "index"}, "panel")
    _require_columns(trend_terms_df, {"trend_id", "role", "keyword"}, "trend_terms")

    target_panel = panel_df[panel_df["source"] == source]
    all_keywords = set(target_panel["keyword"].astype(str))
    eligible = training_eligible_keywords(all_keywords, trend_terms_df, holdout_trend_ids)
    target_panel = target_panel[target_panel["keyword"].isin(eligible)]

    series = []
    for keyword, group in target_panel.groupby("keyword", sort=True):
        cleaned = group[["week", "index"]].dropna()
        if cleaned.empty:
            continue
        cleaned = cleaned.assign(week=pd.to_datetime(cleaned["week"])).sort_values("week")
        # Candidate indexing treats row offsets as week offsets; a gap would
        # silently stretch "4-week continuation" semantics, so fail fast
        # (panel series are gap-free by the Stage 4 data contract).
        gaps = cleaned["week"].diff().dropna()
        if not (gaps == pd.Timedelta(weeks=1)).all():
            raise ValueError(f"Library series {keyword!r} is not contiguous weekly")
        series.append(
            AnalogSeries(
                keyword=str(keyword),
                weeks=cleaned["week"].to_numpy(dtype="datetime64[ns]"),
                values=cleaned["index"].to_numpy(dtype=float),
            )
        )
    return AnalogLibrary(series=tuple(series))


class AnalogKNNModel:
    """Forecast = softmax(-distance)-weighted continuations of top-k analogs."""

    def __init__(
        self,
        library: AnalogLibrary,
        *,
        window_weeks: int = DEFAULT_WINDOW_WEEKS,
        k: int = DEFAULT_TOP_K,
        quantiles: tuple[float, float] = DEFAULT_QUANTILES,
        epsilon: float = VARIANCE_EPSILON,
        name: str = "analog_knn",
    ) -> None:
        if window_weeks < 2:
            raise ValueError("window_weeks must be >= 2")
        if k < 1:
            raise ValueError("k must be >= 1")
        if not 0 <= quantiles[0] < quantiles[1] <= 1:
            raise ValueError("quantiles must satisfy 0 <= lo < hi <= 1")
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        self.name = name
        self.library = library
        self.window_weeks = window_weeks
        self.k = k
        self.quantiles = quantiles
        self.epsilon = epsilon

    def predict(self, history: pd.DataFrame, horizon: int) -> list[ForecastOutput]:
        """Exactly ``horizon`` weekly forecasts after the last week of ``history``.

        Raises ValueError when history is shorter than the query window; falls
        back to persistence (flat, zero-width CI) on a flat query or empty
        analog pool.
        """
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        prepared = _prepare_history(history)
        if len(prepared) < self.window_weeks:
            raise ValueError(
                f"history has {len(prepared)} weeks, need >= {self.window_weeks}"
            )

        matches = self._find_analogs(prepared, horizon)
        if not matches:
            return _persistence_outputs(prepared, horizon)

        weights = np.array([match.weight for match in matches])
        continuations = np.array([match.continuation for match in matches])
        cutoff = pd.Timestamp(prepared["week"].iloc[-1])
        lo_q, hi_q = self.quantiles

        outputs = []
        for step in range(horizon):
            step_values = continuations[:, step]
            outputs.append(
                ForecastOutput(
                    week=(cutoff + timedelta(weeks=step + 1)).date(),
                    point=float(np.average(step_values, weights=weights)),
                    lo90=weighted_quantile(step_values, weights, lo_q),
                    hi90=weighted_quantile(step_values, weights, hi_q),
                )
            )
        return outputs

    def find_analogs(self, history: pd.DataFrame, horizon: int) -> list[AnalogMatch]:
        """Top-k cutoff-safe analogs for the query tail of ``history``.

        Matches carry softmax(-distance) weights and continuations already
        re-projected into the query's scale; empty list when the query is
        flat or no eligible window exists.
        """
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        return self._find_analogs(_prepare_history(history), horizon)

    def _find_analogs(self, prepared: pd.DataFrame, horizon: int) -> list[AnalogMatch]:
        cutoff = prepared["week"].to_numpy(dtype="datetime64[ns]")[-1]
        query = prepared["index"].to_numpy(dtype=float)[-self.window_weeks :]
        query_mean = float(query.mean())
        query_std = float(query.std())
        if query_std < self.epsilon:
            return []

        candidates = [
            candidate
            for series in self.library.series
            for candidate in self._series_candidates(series, query, cutoff, horizon)
        ]
        if not candidates:
            return []

        candidates.sort(key=lambda item: item[0])
        top = candidates[: self.k]
        distances = np.array([item[0] for item in top])
        weights = np.exp(-(distances - distances.min()))
        weights /= weights.sum()

        return [
            AnalogMatch(
                keyword=series.keyword,
                window_end=pd.Timestamp(series.weeks[end_idx]),
                distance=distance,
                weight=float(weight),
                continuation=self._reproject(series, end_idx, horizon, query_mean, query_std),
            )
            for (distance, series, end_idx), weight in zip(top, weights, strict=True)
        ]

    def _series_candidates(
        self,
        series: AnalogSeries,
        query: np.ndarray,
        cutoff: np.datetime64,
        horizon: int,
    ) -> list[tuple[float, AnalogSeries, int]]:
        m = self.window_weeks
        # Calendar anti-leak: keep window ends whose continuation is fully
        # observed at the cutoff, i.e. weeks[end + horizon] <= cutoff.
        last_observed = int(np.searchsorted(series.weeks, cutoff, side="right")) - 1
        max_window_end = last_observed - horizon
        if max_window_end < m - 1:
            return []

        profile = stumpy.mass(query, series.values[: max_window_end + 1])
        stds = _rolling_std(series.values[: max_window_end + 1], m)
        profile = np.where(np.isfinite(profile) & (stds >= self.epsilon), profile, np.inf)

        valid = np.flatnonzero(np.isfinite(profile))
        if valid.size == 0:
            return []
        # Keep only the per-series top-k: cheaper global sort, same result.
        if valid.size > self.k:
            valid = valid[np.argpartition(profile[valid], self.k - 1)[: self.k]]
        return [(float(profile[start]), series, start + m - 1) for start in valid]

    def _reproject(
        self,
        series: AnalogSeries,
        end_idx: int,
        horizon: int,
        query_mean: float,
        query_std: float,
    ) -> tuple[float, ...]:
        window = series.values[end_idx - self.window_weeks + 1 : end_idx + 1]
        continuation = series.values[end_idx + 1 : end_idx + 1 + horizon]
        continuation_z = (continuation - window.mean()) / window.std()
        return tuple(float(v) for v in query_mean + query_std * continuation_z)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    """Interpolated weighted quantile (midpoint convention)."""
    if values.size == 0 or values.size != weights.size:
        raise ValueError("values and weights must be non-empty and equally sized")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    if not np.isfinite(values).all() or not np.isfinite(weights).all():
        raise ValueError("values and weights must be finite")
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0, 1]")
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    positions = (np.cumsum(sorted_weights) - 0.5 * sorted_weights) / sorted_weights.sum()
    return float(np.interp(quantile, positions, sorted_values))


def _rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    padded = np.insert(values, 0, 0.0)
    sums = np.cumsum(padded)
    squares = np.cumsum(np.insert(values * values, 0, 0.0))
    window_sums = sums[window:] - sums[:-window]
    window_squares = squares[window:] - squares[:-window]
    variance = window_squares / window - (window_sums / window) ** 2
    return np.sqrt(np.clip(variance, 0.0, None))


def _prepare_history(history: pd.DataFrame) -> pd.DataFrame:
    _require_columns(history, {"week", "index"}, "history")
    prepared = history[["week", "index"]].dropna()
    if prepared.empty:
        raise ValueError("history must contain at least one observation")
    prepared = prepared.assign(week=pd.to_datetime(prepared["week"]))
    return prepared.sort_values("week").reset_index(drop=True)


def _persistence_outputs(prepared: pd.DataFrame, horizon: int) -> list[ForecastOutput]:
    """Degenerate fallback: flat query or empty candidate pool."""
    last_week = pd.Timestamp(prepared["week"].iloc[-1])
    last_value = float(prepared["index"].iloc[-1])
    return [
        ForecastOutput(
            week=(last_week + timedelta(weeks=step)).date(),
            point=last_value,
            lo90=last_value,
            hi90=last_value,
        )
        for step in range(1, horizon + 1)
    ]


def _require_columns(df: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing {label} columns: {sorted(missing)}")
