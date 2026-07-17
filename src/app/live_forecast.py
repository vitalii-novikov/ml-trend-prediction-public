"""Live forecast orchestration for the Streamlit "Live input" tab.

Deliberately outside `DataProvider`: a live fetch + on-demand model inference
is app behavior, not a frozen-artifact read (see data_provider.py's read-only
docstring). Reuses the existing analog kNN model instance (built once via
`build_app_analog_model`, see main.py) and a pre-trained, disk-persisted
`GlobalLGBMForecaster` (see src/models/global_lgbm.py's save_live_model /
load_live_model) — this module never fits a model itself.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime

import pandas as pd

from src.collect.client import TrendsClient
from src.dataset.build_panel import week_start
from src.models.analog_knn import DEFAULT_WINDOW_WEEKS, AnalogKNNModel
from src.models.global_lgbm import GlobalLGBMForecaster
from src.schema import ForecastOutput, TrendsApiResponse

LIVE_SOURCE = "google search"
LIVE_HORIZON = 4
NEAR_CEILING_THRESHOLD = 90.0


class LiveForecastError(Exception):
    """User-facing live forecast failure (bad/short/missing data)."""


@dataclass(frozen=True)
class LiveForecastResult:
    keyword: str
    fetched_at: datetime
    data_as_of: date  # last week of the normalized live history
    fetched_from_cache: bool  # True = served from data/raw/, no quota spent
    history: pd.DataFrame
    forecasts: dict[str, pd.DataFrame]  # {"analog_knn": df}; "global_lgbm" added by forecast_lgbm
    warnings: list[str]  # e.g. ["near_ceiling"]


class LiveForecastService:
    def __init__(self, *, client: TrendsClient, analog_model: AnalogKNNModel) -> None:
        self._client = client
        self._analog_model = analog_model

    def forecast_analog(self, keyword: str, horizon: int = LIVE_HORIZON) -> LiveForecastResult:
        """Fast path: unconditional cache-first fetch + analog kNN only."""
        keyword = _normalize_keyword(keyword)
        fetched_from_cache = self._client.has_cached(LIVE_SOURCE, keyword)
        response = self._client.fetch(LIVE_SOURCE, keyword)
        history = live_history_from_response(response).assign(keyword=keyword)
        validate_live_history(history)

        outputs = self._analog_model.predict(history, horizon)
        warnings = (
            ["near_ceiling"] if float(history["index"].iloc[-1]) >= NEAR_CEILING_THRESHOLD else []
        )
        return LiveForecastResult(
            keyword=keyword,
            fetched_at=response.fetched_at,
            data_as_of=pd.Timestamp(history["week"].iloc[-1]).date(),
            fetched_from_cache=fetched_from_cache,
            history=history,
            forecasts={self._analog_model.name: _outputs_to_frame(outputs)},
            warnings=warnings,
        )

    def forecast_lgbm(
        self,
        result: LiveForecastResult,
        lgbm_model: GlobalLGBMForecaster,
        horizon: int = LIVE_HORIZON,
    ) -> LiveForecastResult:
        """lgbm_model is pre-loaded from disk (Stage 6) — inference only.

        Reuses result.history from a prior forecast_analog call: no second
        fetch, no extra quota spent.
        """
        if lgbm_model.trained_horizon < horizon:
            raise LiveForecastError(
                f"Модель Global LightGBM обучена на горизонт {lgbm_model.trained_horizon} "
                f"нед., а для live-прогноза нужно {horizon} — переобучите "
                "`run_lgbm.py` без `--horizon` меньше 4."
            )
        outputs = lgbm_model.predict(result.history, horizon)
        return replace(
            result, forecasts={**result.forecasts, lgbm_model.name: _outputs_to_frame(outputs)}
        )


def live_history_from_response(response: TrendsApiResponse) -> pd.DataFrame:
    if response.status == "no_data":
        raise LiveForecastError("Нет данных по этому keyword.")
    if response.status == "unavailable":
        raise LiveForecastError("Данные по этому keyword временно недоступны.")
    if response.status != "ok":
        raise LiveForecastError("Не удалось получить данные по этому keyword.")

    # Same rule as build_panel._regularize_points: snap to Monday and drop the
    # newest week, which is always incomplete.
    snapped = {week_start(point.week): point for point in response.points}
    if snapped:
        snapped.pop(max(snapped))

    rows = [{"week": week, "index": float(snapped[week].index)} for week in sorted(snapped)]
    history = pd.DataFrame(rows, columns=["week", "index"])
    history["week"] = pd.to_datetime(history["week"])
    return history


def validate_live_history(history: pd.DataFrame) -> None:
    if len(history) < DEFAULT_WINDOW_WEEKS:
        raise LiveForecastError(
            f"Слишком короткая история ({len(history)} нед.) для прогноза — нужно ≥{DEFAULT_WINDOW_WEEKS}."
        )


def _normalize_keyword(keyword: str) -> str:
    normalized = keyword.strip()
    if not normalized:
        raise LiveForecastError("Введите keyword.")
    return normalized


def _outputs_to_frame(outputs: list[ForecastOutput]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "horizon": step,
                "horizon_week": output.week,
                "point": output.point,
                "lo90": output.lo90,
                "hi90": output.hi90,
            }
            for step, output in enumerate(outputs, start=1)
        ]
    )
