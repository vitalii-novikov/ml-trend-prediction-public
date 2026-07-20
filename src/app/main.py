"""Streamlit app: live trend-card gallery + build-your-own-predict + archived diagnostics.

Reads precomputed artifacts under data/processed/ via `DataProvider` — the
Home tab and the registry path of "Свой прогноз" never call the network or
retrain a model. Only the free-text path of "Свой прогноз" makes a live,
ephemeral (non-persistent) Trends MCP request. See docs/pipeline.md.
"""

from __future__ import annotations

import dataclasses
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app.charts import (
    GALLERY_HISTORY_WINDOW_LABELS,
    GALLERY_HISTORY_WINDOW_WEEKS,
    MODEL_LABELS,
    PRIMARY_MODELS,
    GalleryHistoryWindow,
    analog_mini_chart,
    combined_export_figure,
    dual_model_detail_chart,
    sparkline_chart,
)
from src.app.data_provider import (
    AppTrend,
    DataProvider,
    RegistryKeyword,
    artifact_cache_key,
    compute_growth_pct,
)
from src.app.live_forecast import (
    LIVE_SOURCE,
    LiveForecastError,
    LiveForecastService,
    live_history_from_response,
    validate_live_history,
)
from src.collect.client import TrendsClient
from src.collect.errors import TrendsClientError
from src.features.ad_hoc_context import AdHocContext, SupportingRole
from src.models.analog_knn import AnalogKNNModel
from src.models.global_lgbm import (
    GlobalLGBMForecaster,
    LiveLgbmManifest,
    live_model_cache_key,
    load_live_model,
)

ArtifactKey = tuple[tuple[str, int, int], ...]
GALLERY_COLUMNS_PER_ROW = 4
FREE_TEXT_OPTION = "✍️ Свой вариант (не из реестра)"
SKIP_FIELD_OPTION = "— не указывать —"
DEFAULT_DETAIL_HISTORY_WINDOW: GalleryHistoryWindow = "12m"
# (role, UI label, example term for the docs/data.md "bubble tea" walkthrough)
SUPPORTING_FIELDS: tuple[tuple[SupportingRole, str, str], ...] = (
    ("synonym", "Synonym", "boba"),
    ("product", "Product", "tapioca pearls"),
    ("category_neighbor", "Category neighbor 1", "matcha"),
    ("category_neighbor", "Category neighbor 2", "milk tea"),
)


@dataclass(frozen=True)
class _PredictResult:
    keyword: str
    history: pd.DataFrame
    forecasts: pd.DataFrame  # long format: model, horizon, horizon_week, point, lo90, hi90
    data_as_of: Any
    supporting: tuple[tuple[SupportingRole, str, pd.DataFrame], ...] = ()
    range_mismatch: bool = False
    history_window: GalleryHistoryWindow = DEFAULT_DETAIL_HISTORY_WINDOW


@dataclass(frozen=True)
class _SupportingFieldInput:
    keyword: str
    trend_id: str | None  # None means free-text/ephemeral
    api_key: str = ""


@st.cache_resource
def _load_provider(artifact_key: ArtifactKey) -> DataProvider:
    return DataProvider()


@st.cache_resource
def _load_analog_model(artifact_key: ArtifactKey, _provider: DataProvider) -> AnalogKNNModel:
    # Reused by "Свой прогноз" free-text path instead of scanning the
    # ~250-300 series library a second time.
    return _provider.get_analog_model()


@st.cache_resource
def _load_live_lgbm_bundle(
    models_dir: Path, cache_key: tuple[tuple[str, int, int], ...]
) -> tuple[GlobalLGBMForecaster, LiveLgbmManifest] | None:
    # cache_key (mtime/size of the joblib + manifest) forces a reload after
    # `run_lgbm.py` retrains, mirroring artifact_cache_key's role above —
    # without it a retrain while Streamlit stays running would keep serving
    # the stale in-memory model indefinitely.
    return load_live_model(models_dir=models_dir)


@st.cache_data
def _cached_all_trends(artifact_key: ArtifactKey, _provider: DataProvider) -> list[AppTrend]:
    return _provider.list_all_trends()


@st.cache_data
def _cached_full_history(
    artifact_key: ArtifactKey, _provider: DataProvider, trend_id: str, keyword: str
) -> pd.DataFrame:
    return _provider.get_full_history(trend_id, keyword)


@st.cache_data
def _cached_latest_forecast(
    artifact_key: ArtifactKey, _provider: DataProvider, keyword: str, trend_id: str
) -> pd.DataFrame:
    return _provider.get_latest_forecast(keyword, trend_id=trend_id)


@st.cache_data
def _cached_registry(artifact_key: ArtifactKey, _provider: DataProvider) -> list[RegistryKeyword]:
    return _provider.get_full_keyword_registry()


@st.cache_data
def _cached_per_horizon_coverage(
    artifact_key: ArtifactKey, _provider: DataProvider, model: str, scope: str
) -> pd.DataFrame:
    return _provider.get_per_horizon_coverage(model, scope)


def main() -> None:
    st.set_page_config(page_title="Food Trend Forecast", layout="wide")
    st.title("Food Trend Forecast")

    artifact_key = artifact_cache_key()
    provider = _load_provider(artifact_key)

    home_tab, predict_tab, diagnostics_tab = st.tabs(
        ["🏠 Тренды", "🔮 Свой прогноз", "📊 Диагностика (архив)"]
    )

    with home_tab:
        _render_home_tab(provider, artifact_key)

    with predict_tab:
        _render_own_predict_tab(provider, artifact_key)

    with diagnostics_tab:
        _render_diagnostics_tab(provider, artifact_key)


# ---------------------------------------------------------------------------
# Stage 5 — Home: trend-card gallery
# ---------------------------------------------------------------------------


def _render_home_tab(provider: DataProvider, artifact_key: ArtifactKey) -> None:
    trends = _cached_all_trends(artifact_key, provider)
    if not trends:
        st.error("Нет зарегистрированных трендов — проверьте data/processed/trend_terms.parquet.")
        return

    new_trends = [t for t in trends if t.trend_source == "new"]
    legacy_trends = sorted(
        (t for t in trends if t.trend_source == "legacy"), key=lambda t: int(t.trend_id)
    )

    if new_trends:
        st.subheader("Новые тренды")
        _render_trend_grid(provider, artifact_key, new_trends)
        st.divider()

    st.subheader(f"Легаси тренды ({len(legacy_trends)})")
    _render_trend_grid(provider, artifact_key, legacy_trends)


def _render_trend_grid(
    provider: DataProvider, artifact_key: ArtifactKey, trends: list[AppTrend]
) -> None:
    for row_start in range(0, len(trends), GALLERY_COLUMNS_PER_ROW):
        row = trends[row_start : row_start + GALLERY_COLUMNS_PER_ROW]
        columns = st.columns(GALLERY_COLUMNS_PER_ROW)
        for column, trend in zip(columns, row, strict=False):
            with column:
                _render_trend_card(provider, artifact_key, trend)


def _render_trend_card(
    provider: DataProvider, artifact_key: ArtifactKey, trend: AppTrend
) -> None:
    locked = trend.trend_source == "new" and trend.status != "collected"
    with st.container(border=True):
        st.markdown(f"**{trend.title[:70]}**")
        st.caption(trend.category)

        if locked:
            st.info("🔒 Ожидает сбора данных")
            return

        history = _cached_full_history(
            artifact_key, provider, trend.trend_id, trend.canonical_keyword
        )
        if history.empty:
            st.caption("Нет данных.")
            return

        st.plotly_chart(
            sparkline_chart(history),
            width="stretch",
            config={"displayModeBar": False},
            key=f"sparkline-{trend.trend_id}",
        )
        _render_growth_metrics(history)
        if trend.superseded_by:
            st.warning(f"⚠️ Старый предикт — см. обновлённую версию: {trend.superseded_by}")
        st.caption(f"Данные по состоянию на {trend.data_as_of if trend.data_as_of else 'н/д'}")

        if st.button("Подробнее", key=f"detail-btn-{trend.trend_id}", width="stretch"):
            _trend_detail_dialog(provider, artifact_key, trend, history)


def _trend_to_export_result(
    provider: DataProvider,
    trend: AppTrend,
    history: pd.DataFrame,
    forecasts: pd.DataFrame,
    *,
    history_window: GalleryHistoryWindow = DEFAULT_DETAIL_HISTORY_WINDOW,
) -> _PredictResult:
    """Adapter reusing the wizard's `_PredictResult`/`_build_export_zip` for a
    gallery card. `range_mismatch` is always False: gallery series are built
    from one history source/period by construction, unlike the wizard's
    mix-and-match free-text supporting terms. `history_window` must match
    whatever the caller is currently rendering on screen (the gallery's
    12m/8w toggle), so the export doesn't silently diverge from the view.
    """
    supporting_series = [
        series
        for series in provider.list_keyword_series(trend.trend_id)
        if series.keyword != trend.canonical_keyword
    ]
    supporting = tuple(
        (series.role, series.keyword, provider.get_full_history(trend.trend_id, series.keyword))
        for series in supporting_series
    )
    return _PredictResult(
        keyword=trend.canonical_keyword,
        history=history,
        forecasts=forecasts,
        data_as_of=trend.data_as_of,
        supporting=supporting,
        range_mismatch=False,
        history_window=history_window,
    )


def _render_growth_metrics(history: pd.DataFrame) -> None:
    yoy_pct = compute_growth_pct(history, GALLERY_HISTORY_WINDOW_WEEKS["12m"])
    eight_week_pct = compute_growth_pct(history, GALLERY_HISTORY_WINDOW_WEEKS["8w"])
    yoy_col, eight_week_col = st.columns(2)
    with yoy_col:
        _render_growth_metric("YoY", yoy_pct)
    with eight_week_col:
        _render_growth_metric("8 недель", eight_week_pct)


_GROWTH_POSITIVE_COLOR = "#1a7f37"
_GROWTH_NEGATIVE_COLOR = "#6b7280"
_GROWTH_VALUE_FONT_SIZE_REM = 1.5
_GROWTH_NEGATIVE_FONT_SIZE_REM = _GROWTH_VALUE_FONT_SIZE_REM / 2


def _render_growth_metric(label: str, value: float | None) -> None:
    if value is None:
        st.caption(f"{label}: н/д")
        return
    is_negative = value < 0
    color = _GROWTH_NEGATIVE_COLOR if is_negative else _GROWTH_POSITIVE_COLOR
    font_size = _GROWTH_NEGATIVE_FONT_SIZE_REM if is_negative else _GROWTH_VALUE_FONT_SIZE_REM
    st.markdown(
        f'<div style="font-size:0.85rem;opacity:0.7;">{label}</div>'
        f'<div style="font-size:{font_size}rem;color:{color};font-weight:600;'
        f'line-height:1.2;">{value:+.1f}%</div>',
        unsafe_allow_html=True,
    )


def _render_analog_panel(provider: DataProvider, trend: AppTrend, history: pd.DataFrame) -> None:
    cutoff = str(history["week"].iloc[-1].date())
    matches = provider.build_analog_panel(
        trend.canonical_keyword, cutoff=cutoff, top_n=3, history=history
    )
    if not matches:
        return

    st.markdown("**Похожие тренды из прошлого**")
    query_tail = history.tail(GALLERY_HISTORY_WINDOW_WEEKS["8w"])
    last_week = query_tail["week"].iloc[-1]
    columns = st.columns(len(matches))
    for column, match in zip(columns, matches, strict=True):
        with column:
            horizon_weeks = [
                last_week + pd.Timedelta(weeks=step)
                for step in range(1, len(match.continuation) + 1)
            ]
            st.plotly_chart(
                analog_mini_chart(query_tail, match.continuation, horizon_weeks),
                width="stretch",
                config={"displayModeBar": False},
                key=f"analog-{trend.trend_id}-{match.keyword}",
            )
            direction = "впереди пика" if match.peak_offset_weeks > 0 else "после пика"
            st.caption(
                f"{match.keyword} — схожесть {match.similarity_pct:.0f}%, "
                f"{abs(match.peak_offset_weeks)} нед. {direction}"
            )


@st.dialog("Детали тренда", width="large")
def _trend_detail_dialog(
    provider: DataProvider, artifact_key: ArtifactKey, trend: AppTrend, history: pd.DataFrame
) -> None:
    st.markdown(f"### {trend.title}")
    st.caption(
        f"{trend.category} · данные по состоянию на "
        f"{trend.data_as_of if trend.data_as_of else 'н/д'}"
    )
    if trend.superseded_by:
        st.warning(
            f"⚠️ Это устаревший предикт — актуальная карточка: {trend.superseded_by}"
        )

    _render_growth_metrics(history)

    history_window: GalleryHistoryWindow = st.radio(
        "Глубина истории",
        options=("12m", "8w"),
        format_func=lambda opt: GALLERY_HISTORY_WINDOW_LABELS[opt],
        horizontal=True,
        key=f"history-window-{trend.trend_id}",
    )

    forecasts = _cached_latest_forecast(
        artifact_key, provider, trend.canonical_keyword, trend.trend_id
    )
    if forecasts.empty:
        st.info("Прогноз ещё не посчитан — запустите `run_app_forecasts.py`.")
    else:
        fig = dual_model_detail_chart(
            history, forecasts, keyword=trend.canonical_keyword, history_window=history_window
        )
        st.plotly_chart(fig, width="stretch")

        export_result = _trend_to_export_result(
            provider, trend, history, forecasts, history_window=history_window
        )
        st.download_button(
            "Скачать (CSV + PNG/HTML)",
            data=_build_export_zip(export_result, fig),
            file_name=f"{_safe_filename(trend.canonical_keyword)}.zip",
            mime="application/zip",
            key=f"gallery-download-{trend.trend_id}",
        )

    supporting = [
        series
        for series in provider.list_keyword_series(trend.trend_id)
        if series.keyword != trend.canonical_keyword
    ]
    if supporting:
        st.markdown("**Связанные keyword**")
        columns = st.columns(len(supporting))
        for column, series in zip(columns, supporting, strict=True):
            with column:
                supporting_history = _cached_full_history(
                    artifact_key, provider, trend.trend_id, series.keyword
                )
                if supporting_history.empty:
                    st.caption(f"{series.keyword}: нет данных")
                    continue
                st.plotly_chart(
                    sparkline_chart(supporting_history, height=80),
                    width="stretch",
                    config={"displayModeBar": False},
                    key=f"supporting-{trend.trend_id}-{series.keyword}",
                )
                st.caption(f"{series.keyword} ({series.role})")

    _render_analog_panel(provider, trend, history)


# ---------------------------------------------------------------------------
# Stage 6 (Step 1) — "Свой прогноз": primary keyword only
# ---------------------------------------------------------------------------


def _render_own_predict_tab(provider: DataProvider, artifact_key: ArtifactKey) -> None:
    st.caption(
        "Шаг 1 — выберите основной keyword из реестра (мгновенный precomputed-прогноз) "
        "или введите свой вариант (потребуется разовый TrendsMCP API key)."
    )

    registry = _cached_registry(artifact_key, provider)
    by_label = {_registry_label(entry): entry for entry in registry}
    choice = st.selectbox(
        "Основной keyword", [FREE_TEXT_OPTION, *sorted(by_label)], key="predict-primary-choice"
    )

    api_key = ""
    if choice == FREE_TEXT_OPTION:
        primary_keyword = st.text_input("Введите keyword", key="predict-primary-free-text").strip()
        primary_trend_id = None
        api_key = st.text_input(
            "TrendsMCP API key (разовый запрос, нигде не сохраняется)",
            type="password",
            key="predict-primary-api-key",
        )
        from_registry = False
    else:
        entry = by_label[choice]
        primary_keyword = entry.keyword
        primary_trend_id = entry.trend_id
        from_registry = True

    if st.button("Построить прогноз", disabled=not primary_keyword, key="predict-primary-submit"):
        if from_registry:
            _submit_registry_forecast(provider, artifact_key, primary_keyword, primary_trend_id)
        else:
            _submit_ephemeral_forecast(provider, artifact_key, primary_keyword, api_key)

    error = st.session_state.get("predict_error")
    if error:
        st.warning(error)

    result: _PredictResult | None = st.session_state.get("predict_result")
    if result is None:
        return

    st.markdown(f"### {result.keyword}")
    st.caption(f"Данные по состоянию на {result.data_as_of if result.data_as_of else 'н/д'}")
    if result.forecasts.empty:
        st.info("Прогноз недоступен для этого keyword.")
        return

    fig = dual_model_detail_chart(
        result.history,
        result.forecasts,
        keyword=result.keyword,
        history_window=DEFAULT_DETAIL_HISTORY_WINDOW,
    )
    st.plotly_chart(fig, width="stretch")

    if result.range_mismatch:
        st.warning(
            "⚠️ Диапазоны дат primary и связанных терминов не совпадают — каждый "
            "показан в своём периоде, недостающие недели не подтягиваются."
        )
    if result.supporting:
        st.markdown("**Связанные термины**")
        columns = st.columns(len(result.supporting))
        for column, (role, keyword, history) in zip(columns, result.supporting, strict=True):
            with column:
                if history.empty:
                    st.caption(f"{keyword} ({role}): нет данных")
                    continue
                st.plotly_chart(
                    sparkline_chart(history, height=80),
                    width="stretch",
                    config={"displayModeBar": False},
                    key=f"predict-supporting-{role}-{keyword}",
                )
                st.caption(f"{keyword} ({role})")

    zip_bytes = _build_export_zip(result, fig)
    st.download_button(
        "Скачать (CSV + PNG/HTML)",
        data=zip_bytes,
        file_name=f"{_safe_filename(result.keyword)}.zip",
        mime="application/zip",
        key="predict-download",
    )

    _render_supporting_terms_step(provider, artifact_key, result)


def _render_supporting_terms_step(
    provider: DataProvider, artifact_key: ArtifactKey, result: _PredictResult
) -> None:
    with st.expander("Шаг 2 — улучшить прогноз: добавить до 4 связанных терминов"):
        st.caption(
            "Пример на canonical `bubble tea`: synonym `boba`, product `tapioca pearls`, "
            "category neighbor `matcha` / `milk tea`. Сейчас на прогноз Global LightGBM "
            "реально влияют только оба поля category neighbor — synonym и product пока "
            "показываются справочно (sparkline), но не меняют цифры."
        )
        registry = _cached_registry(artifact_key, provider)
        by_label = {_registry_label(entry): entry for entry in registry}

        inputs: dict[SupportingRole, list[_SupportingFieldInput]] = {}
        for role, label, example in SUPPORTING_FIELDS:
            field_input = _render_supporting_field(role, label, example, by_label)
            if field_input is not None:
                inputs.setdefault(role, []).append(field_input)

        has_any_input = bool(inputs)
        if st.button(
            "Пересчитать с дополнением",
            disabled=not has_any_input,
            key="predict-supporting-submit",
        ):
            _submit_supporting_forecast(provider, result, inputs)

    supporting_error = st.session_state.get("predict_supporting_error")
    if supporting_error:
        st.warning(supporting_error)


def _render_supporting_field(
    role: SupportingRole,
    label: str,
    example: str,
    by_label: dict[str, RegistryKeyword],
) -> _SupportingFieldInput | None:
    key_prefix = f"predict-supporting-{label.lower().replace(' ', '-')}"
    st.caption(f"**{label}** — например: _{example}_")
    choice = st.selectbox(
        label,
        [SKIP_FIELD_OPTION, FREE_TEXT_OPTION, *sorted(by_label)],
        key=f"{key_prefix}-choice",
        label_visibility="collapsed",
    )
    if choice == SKIP_FIELD_OPTION:
        return None
    if choice == FREE_TEXT_OPTION:
        keyword = st.text_input(f"{label}: свой вариант", key=f"{key_prefix}-free-text").strip()
        api_key = st.text_input(
            f"{label}: API key", type="password", key=f"{key_prefix}-api-key"
        )
        if not keyword:
            return None
        return _SupportingFieldInput(keyword=keyword, trend_id=None, api_key=api_key)
    entry = by_label[choice]
    return _SupportingFieldInput(keyword=entry.keyword, trend_id=entry.trend_id)


def _fetch_supporting_history(provider: DataProvider, field: _SupportingFieldInput) -> pd.DataFrame:
    if field.trend_id is not None:
        return provider.get_full_history(field.trend_id, field.keyword)
    if not field.api_key:
        raise LiveForecastError(f"Введите API key для «{field.keyword}».")
    client = TrendsClient(api_key=field.api_key, ephemeral=True)
    response = client.fetch(LIVE_SOURCE, field.keyword)
    history = live_history_from_response(response)
    validate_live_history(history)
    return history


def _submit_supporting_forecast(
    provider: DataProvider,
    result: _PredictResult,
    inputs: dict[SupportingRole, list[_SupportingFieldInput]],
) -> None:
    try:
        histories_by_role: dict[SupportingRole, list[pd.DataFrame]] = {
            role: [_fetch_supporting_history(provider, field) for field in fields]
            for role, fields in inputs.items()
        }
    except (LiveForecastError, TrendsClientError) as exc:
        st.session_state["predict_supporting_error"] = (
            str(exc)
            if isinstance(exc, LiveForecastError)
            else "Не удалось получить данные для одного из связанных терминов."
        )
        return

    lgbm_bundle = _load_live_lgbm_bundle(
        provider.paths.models_dir, live_model_cache_key(models_dir=provider.paths.models_dir)
    )
    forecasts = result.forecasts[result.forecasts["model"] != "global_lgbm"]
    if lgbm_bundle is not None:
        lgbm_model, _manifest = lgbm_bundle
        ad_hoc_model = dataclasses.replace(
            lgbm_model, context=AdHocContext(supporting=histories_by_role)
        )
        history_with_keyword = result.history.assign(keyword=result.keyword)
        outputs = ad_hoc_model.predict(history_with_keyword, len(forecasts["horizon"].unique()) or 4)
        lgbm_rows = pd.DataFrame(
            [
                {
                    "model": lgbm_model.name,
                    "horizon": step,
                    "horizon_week": output.week,
                    "point": output.point,
                    "lo90": output.lo90,
                    "hi90": output.hi90,
                }
                for step, output in enumerate(outputs, start=1)
            ]
        )
        forecasts = pd.concat([forecasts, lgbm_rows], ignore_index=True)

    supporting = tuple(
        (role, field.keyword, history)
        for role, fields in inputs.items()
        for field, history in zip(fields, histories_by_role[role], strict=True)
    )
    all_supporting_histories = [history for _role, _keyword, history in supporting]
    st.session_state["predict_result"] = dataclasses.replace(
        result,
        forecasts=forecasts,
        supporting=supporting,
        range_mismatch=_ranges_mismatch(result.history, all_supporting_histories),
    )
    st.session_state["predict_supporting_error"] = None


def _ranges_mismatch(primary: pd.DataFrame, supporting: list[pd.DataFrame]) -> bool:
    if primary.empty:
        return False
    primary_start, primary_end = primary["week"].min(), primary["week"].max()
    return any(
        not history.empty
        and (history["week"].min() != primary_start or history["week"].max() != primary_end)
        for history in supporting
    )


def _registry_label(entry: RegistryKeyword) -> str:
    as_of = entry.data_as_of if entry.data_as_of else "н/д"
    return f"{entry.keyword} — данные на {as_of}"


def _submit_registry_forecast(
    provider: DataProvider, artifact_key: ArtifactKey, keyword: str, trend_id: str
) -> None:
    history = provider.get_full_history(trend_id, keyword)
    forecasts = _cached_latest_forecast(artifact_key, provider, keyword, trend_id)
    data_as_of = history["week"].iloc[-1].date() if not history.empty else None
    st.session_state["predict_result"] = _PredictResult(
        keyword=keyword, history=history, forecasts=forecasts, data_as_of=data_as_of
    )
    st.session_state["predict_error"] = None


def _submit_ephemeral_forecast(
    provider: DataProvider, artifact_key: ArtifactKey, keyword: str, api_key: str
) -> None:
    if not api_key:
        st.session_state["predict_error"] = "Введите TrendsMCP API key для нового keyword."
        return

    analog_model = _load_analog_model(artifact_key, provider)
    client = TrendsClient(api_key=api_key, ephemeral=True)
    service = LiveForecastService(client=client, analog_model=analog_model)
    try:
        live_result = service.forecast_analog(keyword)
        lgbm_bundle = _load_live_lgbm_bundle(
            provider.paths.models_dir,
            live_model_cache_key(models_dir=provider.paths.models_dir),
        )
        if lgbm_bundle is not None:
            lgbm_model, _manifest = lgbm_bundle
            live_result = service.forecast_lgbm(live_result, lgbm_model)
    except LiveForecastError as exc:
        st.session_state["predict_result"] = None
        st.session_state["predict_error"] = str(exc)
        return
    except TrendsClientError:
        st.session_state["predict_result"] = None
        st.session_state["predict_error"] = (
            "Не удалось получить данные от Trends API (лимит запросов, неверный ключ "
            "или временная ошибка сети). Попробуйте позже."
        )
        return

    st.session_state["predict_result"] = _PredictResult(
        keyword=live_result.keyword,
        history=live_result.history,
        forecasts=_forecasts_dict_to_long(live_result.forecasts),
        data_as_of=live_result.data_as_of,
    )
    st.session_state["predict_error"] = None


def _forecasts_dict_to_long(forecasts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    columns = ["model", "horizon", "horizon_week", "point", "lo90", "hi90"]
    if not forecasts:
        return pd.DataFrame(columns=columns)
    frames = [frame.assign(model=model) for model, frame in forecasts.items()]
    return pd.concat(frames, ignore_index=True)[columns]


def _build_export_zip(result: _PredictResult, fig: go.Figure) -> bytes:
    buffer = io.BytesIO()
    stem = _safe_filename(result.keyword)
    export_fig = (
        combined_export_figure(
            result.history,
            result.forecasts,
            result.keyword,
            result.supporting,
            history_window=result.history_window,
        )
        if result.supporting
        else fig
    )
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{stem}.csv", _export_csv(result))
        try:
            archive.writestr(f"{stem}.png", export_fig.to_image(format="png"))
        except Exception:
            # kaleido may be missing its browser binary in some runtime
            # environments (see plan risk table) — HTML never needs it.
            archive.writestr(f"{stem}.html", export_fig.to_html())
    return buffer.getvalue()


def _export_csv(result: _PredictResult) -> str:
    rows: list[dict[str, object]] = [
        {
            "date": row["week"],
            "type": "history",
            "model": "",
            "term": "",
            "value": row["index"],
            "lo90": "",
            "hi90": "",
            "data_as_of": result.data_as_of,
        }
        for _, row in result.history.iterrows()
    ]
    rows.extend(
        {
            "date": row["horizon_week"],
            "type": "forecast",
            "model": row["model"],
            "term": "",
            "value": row["point"],
            "lo90": row["lo90"],
            "hi90": row["hi90"],
            "data_as_of": result.data_as_of,
        }
        for _, row in result.forecasts.iterrows()
    )
    for role, keyword, history in result.supporting:
        as_of = history["week"].max().date() if not history.empty else None
        rows.extend(
            {
                "date": row["week"],
                "type": "supporting",
                "model": "",
                "term": f"{role}:{keyword}",
                "value": row["index"],
                "lo90": "",
                "hi90": "",
                "data_as_of": as_of,
            }
            for _, row in history.iterrows()
        )
    return pd.DataFrame(rows).to_csv(index=False)


def _safe_filename(keyword: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", keyword.strip().lower()).strip("_")
    return slug or "keyword"


# ---------------------------------------------------------------------------
# Stage 7 — Archived backtest diagnostics (moved, logic/data unchanged)
# ---------------------------------------------------------------------------


def _render_diagnostics_tab(provider: DataProvider, artifact_key: ArtifactKey) -> None:
    st.caption("Архивная бэктест-диагностика (Stage 8 MVP) — вне фокуса редизайна.")
    metrics_tab, importance_tab = st.tabs(["Metrics", "Feature importance"])

    with metrics_tab:
        st.markdown("**Model comparison (holdout, all cutoffs)**")
        st.dataframe(provider.get_model_comparison(), width="stretch")

        active_model = st.selectbox(
            "Модель (для per-horizon coverage_90)",
            PRIMARY_MODELS,
            format_func=lambda m: MODEL_LABELS[m],
            key="diagnostics-model",
        )
        st.markdown(f"**Per-horizon coverage_90 — {MODEL_LABELS[active_model]}, primary scope**")
        st.dataframe(
            _cached_per_horizon_coverage(artifact_key, provider, active_model, "primary"),
            width="stretch",
        )

        st.markdown("**Canonical vs sub-trend roles**")
        role_metrics, role_deltas = provider.get_role_comparison()
        st.dataframe(role_metrics, width="stretch")
        with st.expander("Deltas vs canonical (cluster bootstrap)"):
            st.dataframe(role_deltas, width="stretch")

    with importance_tab:
        importance = provider.get_feature_importance()
        horizon = st.selectbox(
            "Horizon (weeks ahead)",
            sorted(importance["horizon"].unique()),
            key="diagnostics-horizon",
        )
        by_horizon = importance[importance["horizon"] == horizon].sort_values(
            "gain", ascending=False
        )
        st.dataframe(by_horizon, width="stretch")


if __name__ == "__main__":
    main()
