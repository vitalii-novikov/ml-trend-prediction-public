"""Read-only data access for the Stage 8 Streamlit MVP.

No Streamlit imports, no network clients, no model training. Every method is a
pure load/filter/reshape over the frozen `data/processed/` artifacts (panel,
trend_terms, split manifest, evaluate/ windows + metrics tables). The one
exception is the analog panel, which runs the existing `AnalogKNNModel` live
(cheap per-query MASS lookup) against a library built once and cached by the
caller (see `build_app_analog_model`, meant to be wrapped in
`st.cache_resource`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import AppPaths, get_paths
from src.evaluate.metrics import interval_coverage
from src.keywords.generate import parse_trends_csv
from src.models.analog_knn import AnalogKNNModel, build_analog_library
from src.schema import KeywordRole

TARGET_SOURCE = "google search"
FORECAST_HORIZON = 4
_WINDOW_ARTIFACT_NAMES = ("baseline_windows", "knn_windows", "lgbm_windows")
_ROLE_ORDER: dict[str, int] = {
    "canonical": 0,
    "synonym": 1,
    "product": 2,
    "category_neighbor": 3,
}


@dataclass(frozen=True)
class HoldoutTrend:
    trend_id: int
    signal_text: str
    category: str


@dataclass(frozen=True)
class KeywordSeries:
    role: KeywordRole
    keyword: str


@dataclass(frozen=True)
class AnalogPanelEntry:
    keyword: str
    window_end: Any  # datetime.date
    distance: float
    similarity_pct: float
    # Weeks from the matched window to this analog keyword's own all-time
    # peak (its full collected history, not just the matched window):
    # positive = the analog's peak is still ahead of it here, negative = it
    # already peaked. Deliberately lifecycle-relative, not window-local — the
    # point is "where was this trend headed after looking like this before".
    peak_offset_weeks: int
    continuation: tuple[float, ...]


class DataProvider:
    """Dependency-injectable read model backing the Streamlit app."""

    def __init__(
        self,
        *,
        project_root: Path | None = None,
        paths: AppPaths | None = None,
        analog_model: AnalogKNNModel | None = None,
    ) -> None:
        if project_root is not None and paths is not None:
            raise ValueError("Pass either project_root or paths, not both")
        self.paths = paths or get_paths(project_root)
        artifacts = _artifact_paths(self.paths)

        self.trend_terms_df = _load_trend_terms(artifacts["trend_terms"])
        self.panel_df = _load_panel(artifacts["panel"])
        self.holdout_trend_ids = _load_holdout_trend_ids(artifacts["split_manifest"])
        self.windows_df = _load_windows(artifacts)
        self.model_comparison_df = _read_csv(artifacts["model_comparison"])
        self.role_metrics_df = _read_csv(artifacts["role_metrics"])
        self.role_deltas_df = _read_csv(artifacts["role_deltas"])
        self.feature_importance_df = _read_csv(artifacts["feature_importance"])

        trend_records = {
            record.trend_id: record for record in parse_trends_csv(artifacts["trends_csv"])
        }
        present_ids = set(self.trend_terms_df["trend_id"].astype(int))
        self._holdout_trends = [
            HoldoutTrend(record.trend_id, record.signal_text, record.category)
            for trend_id in sorted(self.holdout_trend_ids & present_ids)
            if (record := trend_records.get(trend_id)) is not None
        ]

        self._analog_model = analog_model

    def list_holdout_trends(self) -> list[HoldoutTrend]:
        return list(self._holdout_trends)

    def list_keyword_series(self, trend_id: int) -> list[KeywordSeries]:
        rows = self.trend_terms_df[self.trend_terms_df["trend_id"] == int(trend_id)]
        rows = rows.assign(_order=rows["role"].map(_ROLE_ORDER))
        rows = rows.sort_values(["_order", "keyword"], kind="stable")
        rows = rows.drop_duplicates(subset=["keyword"], keep="first")
        return [
            KeywordSeries(role=row.role, keyword=row.keyword)
            for row in rows.itertuples(index=False)
        ]

    def list_cutoffs(self, keyword: str) -> list[str]:
        rows = self.windows_df[self.windows_df["keyword"] == str(keyword)]
        return sorted(rows["cutoff"].unique().tolist())

    def available_models(self) -> list[str]:
        return list(dict.fromkeys(self.windows_df["model"]))

    def get_history(self, keyword: str, cutoff: str, *, source: str = TARGET_SOURCE) -> pd.DataFrame:
        cutoff_ts = pd.Timestamp(cutoff)
        rows = self.panel_df[
            (self.panel_df["keyword"] == str(keyword))
            & (self.panel_df["source"] == source)
            & (self.panel_df["week"] <= cutoff_ts)
        ]
        return rows[["week", "index"]].sort_values("week").reset_index(drop=True)

    def get_forecast(self, keyword: str, cutoff: str, model: str) -> pd.DataFrame:
        rows = self.windows_df[
            (self.windows_df["keyword"] == str(keyword))
            & (self.windows_df["cutoff"] == str(cutoff))
            & (self.windows_df["model"] == str(model))
        ]
        columns = ["horizon", "horizon_week", "y_true", "point", "lo90", "hi90"]
        return rows.sort_values("horizon")[columns].reset_index(drop=True)

    def get_model_comparison(self) -> pd.DataFrame:
        return self.model_comparison_df.copy()

    def get_role_comparison(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self.role_metrics_df.copy(), self.role_deltas_df.copy()

    def get_feature_importance(self) -> pd.DataFrame:
        return self.feature_importance_df.copy()

    def get_per_horizon_coverage(self, model: str, scope: str) -> pd.DataFrame:
        """Coverage_90 per horizon, via the shared `metrics.interval_coverage`.

        Not a precomputed artifact: this reuses the evaluate/ pipeline's own
        coverage definition so it can never silently drift from it.
        """
        rows = self.windows_df[
            (self.windows_df["model"] == str(model)) & (self.windows_df["scope"] == str(scope))
        ]
        if rows.empty:
            return pd.DataFrame(columns=["horizon", "coverage_90"])
        return pd.DataFrame(
            [
                {"horizon": int(horizon), "coverage_90": interval_coverage(group)}
                for horizon, group in rows.groupby("horizon", sort=True)
            ]
        )

    def build_analog_panel(
        self, keyword: str, cutoff: str, *, top_n: int = 3, history: pd.DataFrame | None = None
    ) -> list[AnalogPanelEntry]:
        if top_n < 1:
            raise ValueError("top_n must be >= 1")
        model = self._get_analog_model()
        query_history = history if history is not None else self.get_history(keyword, cutoff)
        # category_neighbor keywords stay training-eligible even for their own
        # holdout trend (src/evaluate/eligibility.py), so a neighbor query can
        # otherwise match its own past — not a leak, just a useless "analog".
        matches = [
            match
            for match in model.find_analogs(query_history, horizon=FORECAST_HORIZON)
            if match.keyword != str(keyword)
        ][:top_n]
        library_by_keyword = {series.keyword: series for series in model.library.series}
        return [_analog_panel_entry(model, library_by_keyword, match) for match in matches]

    def get_analog_model(self) -> AnalogKNNModel:
        """Public accessor for the lazily-built, memoized analog model.

        Shared with the Live input tab (src/app/live_forecast.py) so the
        expensive MASS-based library scan runs at most once per process,
        instead of once here and once more for the live tab.
        """
        return self._get_analog_model()

    def _get_analog_model(self) -> AnalogKNNModel:
        if self._analog_model is None:
            self._analog_model = build_app_analog_model(
                panel_df=self.panel_df,
                trend_terms_df=self.trend_terms_df,
                holdout_trend_ids=self.holdout_trend_ids,
            )
        return self._analog_model


def artifact_cache_key(paths: AppPaths | None = None) -> tuple[tuple[str, int, int], ...]:
    """(name, mtime_ns, size) per frozen artifact — a Streamlit cache key.

    `DataProvider` itself is excluded from `st.cache_data`/`st.cache_resource`
    hashing (leading-underscore convention), so callers must pass this key
    alongside it to avoid serving stale data after artifacts are regenerated
    while the app process is still running. Derived from `_artifact_paths`,
    the same file list `DataProvider.__init__` loads — one source of truth.
    """
    artifacts = _artifact_paths(paths or get_paths())
    key = []
    for name, path in sorted(artifacts.items()):
        stat = path.stat()
        key.append((name, stat.st_mtime_ns, stat.st_size))
    return tuple(key)


def _artifact_paths(paths: AppPaths) -> dict[str, Path]:
    windows = {
        name: paths.eval_dir / f"{name}.parquet" for name in _WINDOW_ARTIFACT_NAMES
    }
    return {
        "trends_csv": paths.trends_csv,
        "trend_terms": paths.processed_data_dir / "trend_terms.parquet",
        "panel": paths.processed_data_dir / "panel.parquet",
        "split_manifest": paths.processed_data_dir / "split_manifest.json",
        **windows,
        "model_comparison": paths.eval_dir / "model_comparison.csv",
        "role_metrics": paths.eval_dir / "role_metrics.csv",
        "role_deltas": paths.eval_dir / "role_deltas.csv",
        "feature_importance": paths.eval_dir / "lgbm_feature_importance.csv",
    }


def build_app_analog_model(
    *, panel_df: pd.DataFrame, trend_terms_df: pd.DataFrame, holdout_trend_ids: set[int]
) -> AnalogKNNModel:
    """Build the expensive (stumpy MASS) analog library once.

    Meant to be wrapped by the caller in `st.cache_resource` — rebuilding this
    per query would re-scan ~250-300 series on every chart interaction.
    """
    library = build_analog_library(
        panel_df, trend_terms_df, holdout_trend_ids, source=TARGET_SOURCE
    )
    return AnalogKNNModel(library)


def _analog_panel_entry(
    model: AnalogKNNModel,
    library_by_keyword: dict[str, Any],
    match: Any,
) -> AnalogPanelEntry:
    series = library_by_keyword[match.keyword]
    window_end = pd.Timestamp(match.window_end)
    end_idx = int(np.flatnonzero(series.weeks == window_end.to_datetime64())[0])
    peak_idx = int(np.argmax(series.values))
    similarity = 1.0 - float(match.distance) / (2.0 * np.sqrt(model.window_weeks))
    return AnalogPanelEntry(
        keyword=match.keyword,
        window_end=window_end.date(),
        distance=float(match.distance),
        similarity_pct=float(np.clip(similarity, 0.0, 1.0) * 100.0),
        peak_offset_weeks=peak_idx - end_idx,
        continuation=tuple(float(value) for value in match.continuation),
    )


def _load_trend_terms(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    _require_columns(frame, {"trend_id", "role", "keyword"}, "trend_terms")
    return frame.assign(trend_id=frame["trend_id"].astype(int), keyword=frame["keyword"].astype(str))


def _load_panel(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    _require_columns(frame, {"keyword", "source", "week", "index"}, "panel")
    return frame.assign(week=pd.to_datetime(frame["week"]))


def _load_holdout_trend_ids(path: Path) -> set[int]:
    manifest = json.loads(path.read_text())
    return {int(trend_id) for trend_id in manifest["holdout_trend_ids"]}


def _load_windows(artifacts: dict[str, Path]) -> pd.DataFrame:
    frames = [pd.read_parquet(artifacts[name]) for name in _WINDOW_ARTIFACT_NAMES]
    windows = pd.concat(frames, ignore_index=True)
    _require_columns(
        windows,
        {
            "trend_id",
            "keyword",
            "role",
            "scope",
            "cutoff",
            "cutoff_value",
            "horizon",
            "horizon_week",
            "y_true",
            "point",
            "lo90",
            "hi90",
            "model",
        },
        "windows",
    )
    return windows.assign(
        keyword=windows["keyword"].astype(str),
        cutoff=pd.to_datetime(windows["cutoff"]).dt.date.astype(str),
        horizon_week=pd.to_datetime(windows["horizon_week"]).dt.date.astype(str),
        model=windows["model"].astype(str),
    )


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _require_columns(df: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing {label} columns: {sorted(missing)}")
