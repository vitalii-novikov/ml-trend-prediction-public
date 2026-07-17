"""Global LightGBM forecaster with per-horizon conformal intervals (Stage 7).

Plain LightGBM replaces the planned mlforecast wrapper: the project harness
has a single-series ``predict(history, horizon)`` contract and owns every
rolling cutoff, which maps poorly onto mlforecast's panel-wide predict; the
spec (direct per-horizon models, scale-invariant features, conformal CI from
train time-CV) is preserved.

Anti-leak (sacred, docs/models-and-evaluation.md):
- training rows come only from ``training_eligible_keywords`` series;
- protected holdout keywords are also banned from context aggregation while
  building training/calibration rows (predict-time context is unrestricted —
  it reads only pre-cutoff data of the target's own trend);
- conformal residuals come from expanding time-CV over train rows, never
  from holdout;
- the model is fitted once before any backtest; ``predict`` never retrains.

Target: ``y[t+h] - y[t]`` per horizon (the cutoff value is added back at
predict time), so the scale-invariant feature set forecasts moves, not levels.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.evaluate.eligibility import excluded_holdout_keywords, training_eligible_keywords
from src.features.context import NUMERIC_CONTEXT_FEATURES, ContextBuilder
from src.features.transforms import feature_names, history_features
from src.models.analog_knn import AnalogKNNModel
from src.schema import ForecastOutput, TrendRecord
from src.splits.category_families import extract_category_family

TARGET_SOURCE = "google search"
DEFAULT_MIN_HISTORY = 52
DEFAULT_HORIZON = 4
DEFAULT_TRAIN_STEP_WEEKS = 4
DEFAULT_N_FOLDS = 3
MODEL_RANDOM_STATE = 20260704
CONFORMAL_QUANTILES = (0.05, 0.95)
KNOWN_ROLES = ("canonical", "synonym", "product", "category_neighbor")

# Selected on train time-CV only (expanding folds, holdout untouched):
# L1 objective cut CV MAE 5.76 -> 5.13 and lifted CV direction accuracy;
# num_leaves/min_child variations were flat or worse.
_LGBM_PARAMS = {
    "objective": "regression_l1",
    "n_estimators": 600,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 20,
    # Bit-for-bit reproducibility: anti-leak tests compare forecasts across
    # fits that must only differ in data the model is forbidden to see.
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


@dataclass(frozen=True)
class FeatureSpec:
    numeric: tuple[str, ...]
    categorical: dict[str, tuple[str, ...]]

    @property
    def columns(self) -> tuple[str, ...]:
        return self.numeric + tuple(self.categorical)


@dataclass(frozen=True)
class GlobalLGBMFit:
    direct: "GlobalLGBMForecaster"
    recursive: "GlobalLGBMForecaster"
    training_rows: pd.DataFrame
    calibration_rows: pd.DataFrame
    protected_keywords: frozenset[str]
    spec: FeatureSpec


LIVE_MODEL_FILENAME = "global_lgbm_live.joblib"
LIVE_MANIFEST_FILENAME = "global_lgbm_live_manifest.json"


@dataclass(frozen=True)
class LiveLgbmManifest:
    trained_at: datetime
    data_as_of: date  # panel_df["week"].max() for TARGET_SOURCE among training rows
    artifact_key: tuple[tuple[str, int, int], ...]  # same shape as DataProvider.artifact_cache_key()


@dataclass(frozen=True)
class GlobalLGBMForecaster:
    """Fitted, immutable ForecastModel; all training happens in fit_global_lgbm."""

    name: str
    mode: Literal["direct", "recursive"]
    boosters: dict[int, lgb.LGBMRegressor]
    conformal: dict[int, tuple[float, float]]
    spec: FeatureSpec
    context: ContextBuilder
    trained_horizon: int
    analog_model: AnalogKNNModel | None = None

    def predict(self, history: pd.DataFrame, horizon: int) -> list[ForecastOutput]:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if horizon > self.trained_horizon:
            raise ValueError(
                f"horizon {horizon} exceeds trained horizon {self.trained_horizon}; "
                "conformal intervals are undefined beyond it"
            )
        prepared = _prepare_history(history)
        keyword = _keyword_from_history(history)
        values = prepared["index"].to_numpy(dtype=float)
        cutoff = pd.Timestamp(prepared["week"].iloc[-1])
        row = self._feature_row(values, keyword, cutoff)

        if self.mode == "direct":
            matrix = _to_matrix(pd.DataFrame([row]), self.spec)
            deltas = [
                float(self.boosters[step].predict(matrix)[0])
                for step in range(1, horizon + 1)
            ]
        else:
            deltas = self._recursive_deltas(values, row, horizon)

        cutoff_value = float(values[-1])
        return [
            _forecast_output(
                cutoff=cutoff,
                step=step,
                point=cutoff_value + delta,
                residual_q=self.conformal[step],
            )
            for step, delta in enumerate(deltas, start=1)
        ]

    def _recursive_deltas(
        self, values: np.ndarray, base_row: dict[str, object], horizon: int
    ) -> list[float]:
        """1-step model rolled forward; context/analog stay frozen at the true
        cutoff — recomputing them on a shifted cutoff would read exogenous
        panel values from after the last observed week (leakage)."""
        booster = self.boosters[1]
        static = {
            name: base_row[name]
            for name in base_row
            if name not in feature_names()
        }
        working = values
        cutoff_value = float(values[-1])
        deltas: list[float] = []
        for _ in range(horizon):
            row = {**history_features(working), **static}
            step_delta = float(booster.predict(_to_matrix(pd.DataFrame([row]), self.spec))[0])
            # The index is bounded below by 0, so the rolled-forward value is
            # clamped: a valid forecast for a bounded series, and required by
            # history_features (non-negative inputs).
            next_value = max(float(working[-1]) + step_delta, 0.0)
            working = np.append(working, next_value)
            deltas.append(next_value - cutoff_value)
        return deltas

    def _feature_row(
        self, values: np.ndarray, keyword: str | None, cutoff: pd.Timestamp
    ) -> dict[str, object]:
        return build_feature_row(
            values,
            keyword,
            cutoff,
            context=self.context,
            analog_model=self.analog_model,
            trained_horizon=self.trained_horizon,
        )


def build_feature_row(
    values: np.ndarray,
    keyword: str | None,
    cutoff: pd.Timestamp,
    *,
    context: ContextBuilder,
    analog_model: AnalogKNNModel | None,
    trained_horizon: int,
) -> dict[str, object]:
    row: dict[str, object] = history_features(values)
    row.update(context.features_for(keyword, cutoff))
    if analog_model is not None:
        row.update(
            _analog_features(
                analog_model,
                values=values,
                cutoff=cutoff,
                horizon=trained_horizon,
            )
        )
    return row


def fit_global_lgbm(
    *,
    panel_df: pd.DataFrame,
    trend_terms_df: pd.DataFrame,
    holdout_trend_ids: set[int],
    trend_records: tuple[TrendRecord, ...] = (),
    min_history: int = DEFAULT_MIN_HISTORY,
    horizon: int = DEFAULT_HORIZON,
    step_weeks: int = DEFAULT_TRAIN_STEP_WEEKS,
    n_folds: int = DEFAULT_N_FOLDS,
    analog_model: AnalogKNNModel | None = None,
) -> GlobalLGBMFit:
    """Fit the direct 4-horizon primary and the recursive benchmark once."""
    protected = frozenset(excluded_holdout_keywords(trend_terms_df, holdout_trend_ids))
    _assert_no_cross_holdout_context_collision(trend_terms_df, holdout_trend_ids, protected)
    training_context = ContextBuilder(
        panel_df=panel_df,
        trend_terms_df=trend_terms_df,
        trend_records=tuple(trend_records),
        protected_keywords=protected,
    )
    rows = build_training_rows(
        panel_df=panel_df,
        trend_terms_df=trend_terms_df,
        holdout_trend_ids=holdout_trend_ids,
        context=training_context,
        min_history=min_history,
        horizon=horizon,
        step_weeks=step_weeks,
        analog_model=analog_model,
    )
    spec = _feature_spec(trend_records, horizon=horizon, with_analog=analog_model is not None)
    calibration = conformal_calibration(rows, spec, n_folds=n_folds, horizon=horizon)
    quantiles = _residual_quantiles(calibration, horizon)

    direct_boosters = _fit_horizon_models(rows, spec, range(1, horizon + 1))
    predict_context = training_context.without_protection()
    direct = GlobalLGBMForecaster(
        name="global_lgbm",
        mode="direct",
        boosters=direct_boosters,
        conformal=quantiles,
        spec=spec,
        context=predict_context,
        trained_horizon=horizon,
        analog_model=analog_model,
    )
    # Benchmark only: points come from the rolled-forward 1-step model;
    # intervals are borrowed from the direct calibration (the coverage gate
    # applies to the primary direct model, not this benchmark).
    recursive = GlobalLGBMForecaster(
        name="global_lgbm_recursive",
        mode="recursive",
        boosters={1: direct_boosters[1]},
        conformal=quantiles,
        spec=spec,
        context=predict_context,
        trained_horizon=horizon,
        analog_model=analog_model,
    )
    return GlobalLGBMFit(
        direct=direct,
        recursive=recursive,
        training_rows=rows,
        calibration_rows=calibration,
        protected_keywords=protected,
        spec=spec,
    )


def save_live_model(
    forecaster: GlobalLGBMForecaster, manifest: LiveLgbmManifest, *, models_dir: Path
) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(forecaster, models_dir / LIVE_MODEL_FILENAME)
    (models_dir / LIVE_MANIFEST_FILENAME).write_text(
        json.dumps(asdict(manifest), default=str, indent=2) + "\n", encoding="utf-8"
    )


def load_live_model(*, models_dir: Path) -> tuple[GlobalLGBMForecaster, LiveLgbmManifest] | None:
    """None if never trained — caller shows an instructive message, no fallback fit."""
    model_path = models_dir / LIVE_MODEL_FILENAME
    manifest_path = models_dir / LIVE_MANIFEST_FILENAME
    if not (model_path.exists() and manifest_path.exists()):
        return None

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = LiveLgbmManifest(
        trained_at=datetime.fromisoformat(raw["trained_at"]),
        data_as_of=date.fromisoformat(raw["data_as_of"]),
        artifact_key=tuple(tuple(item) for item in raw["artifact_key"]),
    )
    forecaster = joblib.load(model_path)
    return forecaster, manifest


def live_model_cache_key(*, models_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """(name, mtime_ns, size) per live-model file — a Streamlit cache key.

    Mirrors `DataProvider.artifact_cache_key`: pass this alongside `models_dir`
    to `st.cache_resource` so a `run_lgbm.py` retrain is picked up on the next
    rerun instead of serving a stale in-memory model until process restart.
    Empty tuple (not an error) when the model was never trained.
    """
    paths = (models_dir / LIVE_MODEL_FILENAME, models_dir / LIVE_MANIFEST_FILENAME)
    return tuple(
        (path.name, path.stat().st_mtime_ns, path.stat().st_size)
        for path in paths
        if path.exists()
    )


def build_training_rows(
    *,
    panel_df: pd.DataFrame,
    trend_terms_df: pd.DataFrame,
    holdout_trend_ids: set[int],
    context: ContextBuilder,
    min_history: int = DEFAULT_MIN_HISTORY,
    horizon: int = DEFAULT_HORIZON,
    step_weeks: int = DEFAULT_TRAIN_STEP_WEEKS,
    analog_model: AnalogKNNModel | None = None,
) -> pd.DataFrame:
    """One row per (eligible keyword, cutoff) with wide targets y[t+h]-y[t]."""
    _require_columns(panel_df, {"keyword", "source", "week", "index"}, "panel")
    if min_history < 1 or horizon < 1 or step_weeks < 1:
        raise ValueError("min_history, horizon and step_weeks must be >= 1")

    if analog_model is not None and min_history < analog_model.window_weeks:
        raise ValueError(
            f"min_history {min_history} is below the analog query window "
            f"({analog_model.window_weeks} weeks); analog features would fail on early cutoffs"
        )

    target_panel = panel_df[panel_df["source"] == TARGET_SOURCE]
    all_keywords = set(target_panel["keyword"].astype(str))
    eligible = training_eligible_keywords(all_keywords, trend_terms_df, holdout_trend_ids)

    rows: list[dict[str, object]] = []
    for keyword, group in target_panel.groupby("keyword", sort=True):
        if str(keyword) not in eligible:
            continue
        series = group[["week", "index"]].dropna()
        series = series.assign(week=pd.to_datetime(series["week"])).sort_values("week")
        gaps = series["week"].diff().dropna()
        if not (gaps == pd.Timedelta(weeks=1)).all():
            raise ValueError(f"Training series {keyword!r} is not contiguous weekly")
        weeks = series["week"].to_numpy(dtype="datetime64[ns]")
        values = series["index"].to_numpy(dtype=float)

        for idx in range(min_history - 1, len(values) - horizon, step_weeks):
            cutoff = pd.Timestamp(weeks[idx])
            history_values = values[: idx + 1]
            row: dict[str, object] = {
                "keyword": str(keyword),
                "cutoff": cutoff,
                "cutoff_value": float(values[idx]),
            }
            row.update(history_features(history_values))
            row.update(context.features_for(str(keyword), cutoff))
            if analog_model is not None:
                row.update(
                    _analog_features(
                        analog_model, values=history_values, cutoff=cutoff, horizon=horizon
                    )
                )
            for step in range(1, horizon + 1):
                row[f"target_h{step}"] = float(values[idx + step] - values[idx])
            rows.append(row)

    if not rows:
        raise ValueError("No training rows were generated")
    return pd.DataFrame(rows)


def conformal_calibration(
    rows: pd.DataFrame,
    spec: FeatureSpec,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    horizon: int = DEFAULT_HORIZON,
) -> pd.DataFrame:
    """Out-of-sample residuals from expanding time-CV over training cutoffs.

    Cutoffs are split into ``n_folds + 1`` contiguous chunks; the first chunk
    only seeds the initial training window, each later chunk is validated
    with models fitted strictly on earlier cutoffs.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    cutoffs = np.array(sorted(pd.to_datetime(rows["cutoff"]).unique()))
    if len(cutoffs) < n_folds + 1:
        raise ValueError(
            f"conformal calibration needs at least {n_folds + 1} distinct cutoffs, "
            f"got {len(cutoffs)}"
        )

    chunks = np.array_split(cutoffs, n_folds + 1)
    row_cutoffs = pd.to_datetime(rows["cutoff"])
    frames: list[pd.DataFrame] = []
    for fold_number, chunk in enumerate(chunks[1:], start=1):
        train = rows[row_cutoffs < chunk[0]]
        valid = rows[row_cutoffs.isin(chunk)]
        if train.empty or valid.empty:
            continue
        boosters = _fit_horizon_models(train, spec, range(1, horizon + 1))
        matrix = _to_matrix(valid, spec)
        for step in range(1, horizon + 1):
            out = valid[["keyword", "cutoff"]].copy()
            out["fold"] = fold_number
            out["horizon"] = step
            out["target_delta"] = valid[f"target_h{step}"].astype(float)
            out["prediction"] = boosters[step].predict(matrix)
            out["residual"] = out["target_delta"] - out["prediction"]
            frames.append(out)
    if not frames:
        raise ValueError("conformal calibration produced no out-of-sample residuals")
    return pd.concat(frames, ignore_index=True)


def _assert_no_cross_holdout_context_collision(
    trend_terms_df: pd.DataFrame,
    holdout_trend_ids: set[int],
    protected: frozenset[str],
) -> None:
    """Predict-time context is unprotected because it only reads the target
    trend's OWN pre-cutoff data. That justification breaks if a protected
    keyword of holdout trend B is also a category_neighbor of holdout trend A:
    predicting A would then consume B's series. Zero such collisions exist in
    the frozen keyword set; fail fast if re-curation ever introduces one.
    """
    holdout_terms = trend_terms_df[trend_terms_df["trend_id"].isin(holdout_trend_ids)]
    neighbors = set(
        holdout_terms.loc[holdout_terms["role"] == "category_neighbor", "keyword"].astype(str)
    )
    collisions = sorted(neighbors & protected)
    if collisions:
        raise ValueError(
            "Protected holdout keywords double as category_neighbor terms of other "
            f"holdout trends (cross-holdout context collision): {collisions}"
        )


def _residual_quantiles(
    calibration: pd.DataFrame, horizon: int
) -> dict[int, tuple[float, float]]:
    quantiles: dict[int, tuple[float, float]] = {}
    for step in range(1, horizon + 1):
        residuals = calibration.loc[calibration["horizon"] == step, "residual"].to_numpy(dtype=float)
        if residuals.size == 0:
            raise ValueError(f"No calibration residuals for horizon {step}")
        lo, hi = np.quantile(residuals, CONFORMAL_QUANTILES)
        quantiles[step] = (float(lo), float(hi))
    return quantiles


def _fit_horizon_models(
    rows: pd.DataFrame,
    spec: FeatureSpec,
    horizons: range | tuple[int, ...],
) -> dict[int, lgb.LGBMRegressor]:
    matrix = _to_matrix(rows, spec)
    boosters: dict[int, lgb.LGBMRegressor] = {}
    for step in horizons:
        target = rows[f"target_h{step}"].astype(float)
        model = lgb.LGBMRegressor(random_state=MODEL_RANDOM_STATE + int(step), **_LGBM_PARAMS)
        model.fit(matrix, target, categorical_feature=list(spec.categorical))
        boosters[int(step)] = model
    return boosters


def _feature_spec(
    trend_records: tuple[TrendRecord, ...], *, horizon: int, with_analog: bool
) -> FeatureSpec:
    numeric = feature_names() + NUMERIC_CONTEXT_FEATURES
    if with_analog:
        numeric = numeric + tuple(f"analog_delta_h{step}" for step in range(1, horizon + 1))
    families = sorted({extract_category_family(record.category) for record in trend_records})
    return FeatureSpec(
        numeric=numeric,
        categorical={
            "role": KNOWN_ROLES,
            "category_family": tuple(families) + ("multi",),
        },
    )


def _to_matrix(rows: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    missing = set(spec.columns).difference(rows.columns)
    if missing:
        raise ValueError(f"Feature rows are missing columns: {sorted(missing)}")
    matrix = rows[list(spec.numeric)].astype(float).reset_index(drop=True)
    for name, categories in spec.categorical.items():
        matrix[name] = pd.Categorical(rows[name].to_numpy(), categories=list(categories))
    return matrix


def _analog_features(
    analog_model: AnalogKNNModel,
    *,
    values: np.ndarray,
    cutoff: pd.Timestamp,
    horizon: int,
) -> dict[str, float]:
    """kNN point-forecast deltas as optional features (cutoff-safe by the
    analog model's own calendar mask)."""
    weeks = pd.date_range(end=cutoff, periods=len(values), freq="7D")
    history = pd.DataFrame({"week": weeks, "index": values})
    cutoff_value = float(values[-1])
    outputs = analog_model.predict(history, horizon)
    return {
        f"analog_delta_h{step}": float(output.point) - cutoff_value
        for step, output in enumerate(outputs, start=1)
    }


def _forecast_output(
    *, cutoff: pd.Timestamp, step: int, point: float, residual_q: tuple[float, float]
) -> ForecastOutput:
    return ForecastOutput(
        week=(cutoff + timedelta(weeks=step)).date(),
        point=float(point),
        lo90=float(min(point + residual_q[0], point)),
        hi90=float(max(point + residual_q[1], point)),
    )


def _prepare_history(history: pd.DataFrame) -> pd.DataFrame:
    _require_columns(history, {"week", "index"}, "history")
    prepared = history[["week", "index"]].dropna()
    if prepared.empty:
        raise ValueError("history must contain at least one observation")
    prepared = prepared.assign(week=pd.to_datetime(prepared["week"]))
    return prepared.sort_values("week").reset_index(drop=True)


def _keyword_from_history(history: pd.DataFrame) -> str | None:
    """None (live input, all-NaN context) when no keyword column; a mixed
    history is a caller bug, not a degradation case."""
    if "keyword" not in history.columns:
        return None
    keywords = history["keyword"].dropna().astype(str).unique()
    if len(keywords) > 1:
        raise ValueError(f"history must contain one keyword, got {sorted(keywords)}")
    return str(keywords[0]) if len(keywords) == 1 else None


def _require_columns(df: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing {label} columns: {sorted(missing)}")
