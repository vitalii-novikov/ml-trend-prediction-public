"""Stage 8 Streamlit MVP: forecast browser over the frozen holdout backtest.

Reads only precomputed artifacts under data/processed/ via `DataProvider` — no
model is retrained here, no API calls are made. See docs/pipeline.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.app.charts import (
    MODEL_LABELS,
    PRIMARY_MODELS,
    analog_mini_chart,
    forecast_chart,
    live_forecast_chart,
)
from src.app.data_provider import DataProvider, artifact_cache_key
from src.app.live_forecast import LiveForecastError, LiveForecastService
from src.collect.client import TrendsClient
from src.collect.errors import (
    MissingApiKeyError,
    QuotaExceededError,
    RateLimitHaltError,
    TrendsClientError,
)
from src.models.analog_knn import AnalogKNNModel
from src.models.global_lgbm import (
    GlobalLGBMForecaster,
    LiveLgbmManifest,
    live_model_cache_key,
    load_live_model,
)

ArtifactKey = tuple[tuple[str, int, int], ...]
HistoryWindow = str  # "all" | "16w" | "4w"
HISTORY_WINDOW_LABELS: dict[HistoryWindow, str] = {
    "all": "Вся история",
    "16w": "16 недель",
    "4w": "4 недели",
}


@st.cache_resource
def _load_provider(artifact_key: ArtifactKey) -> DataProvider:
    return DataProvider()


@st.cache_resource
def _load_analog_model(artifact_key: ArtifactKey, _provider: DataProvider) -> AnalogKNNModel:
    # Reuses the same instance the "Similar past trends" panel builds via
    # DataProvider (memoized there too) instead of scanning the ~250-300
    # series library a second time.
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
def _cached_history(
    artifact_key: ArtifactKey, _provider: DataProvider, keyword: str, cutoff: str
) -> pd.DataFrame:
    return _provider.get_history(keyword, cutoff)


@st.cache_data
def _cached_forecasts(
    artifact_key: ArtifactKey,
    _provider: DataProvider,
    keyword: str,
    cutoff: str,
    models: tuple[str, ...],
) -> dict[str, pd.DataFrame]:
    return {model: _provider.get_forecast(keyword, cutoff, model) for model in models}


@st.cache_data
def _cached_analog_panel(
    artifact_key: ArtifactKey,
    _provider: DataProvider,
    keyword: str,
    cutoff: str,
    history: pd.DataFrame,
) -> list:
    return _provider.build_analog_panel(keyword, cutoff, top_n=3, history=history)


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
    trends = provider.list_holdout_trends()
    if not trends:
        st.error("No holdout trends found — check split_manifest.json / trend_terms.parquet.")
        return

    with st.sidebar:
        trend = st.selectbox(
            "Trend",
            trends,
            format_func=lambda t: f"#{t.trend_id} — {t.signal_text[:60]}",
        )
        series = provider.list_keyword_series(trend.trend_id)
        if not series:
            st.error(f"No keyword series found for trend #{trend.trend_id}.")
            return
        keyword_item = st.selectbox(
            "Keyword series",
            series,
            format_func=lambda s: f"{s.keyword} ({s.role})",
        )
        cutoffs = provider.list_cutoffs(keyword_item.keyword)
        if not cutoffs:
            st.error("No backtest cutoffs available for this series.")
            return
        cutoff = st.select_slider("Cutoff week", options=cutoffs, value=cutoffs[len(cutoffs) // 2])
        active_model = st.selectbox(
            "Model", PRIMARY_MODELS, format_func=lambda m: MODEL_LABELS[m]
        )
        compare = st.checkbox("Compare all 3 models", value=False)
        st.divider()
        history_window: HistoryWindow = st.radio(
            "Глубина истории на графиках",
            options=("all", "16w", "4w"),
            format_func=lambda option: HISTORY_WINDOW_LABELS[option],
            index=1,
            key="history_window",
        )

    history = _cached_history(artifact_key, provider, keyword_item.keyword, cutoff)
    if history.empty:
        st.error(f"No 'google search' history found for {keyword_item.keyword!r} at {cutoff}.")
        return
    forecasts = _cached_forecasts(
        artifact_key, provider, keyword_item.keyword, cutoff, PRIMARY_MODELS
    )

    fig = forecast_chart(
        history,
        forecasts,
        active_model=active_model,
        compare=compare,
        history_window=history_window,
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Similar past trends (analogs)")
    with st.spinner("Finding analogs..."):
        analogs = _cached_analog_panel(
            artifact_key, provider, keyword_item.keyword, cutoff, history
        )
    if not analogs:
        st.info("No eligible analogs found for this query (flat history or empty pool).")
    else:
        horizon_weeks = pd.to_datetime(forecasts[active_model]["horizon_week"])
        query_tail = history.tail(16)
        columns = st.columns(len(analogs))
        for column, entry in zip(columns, analogs, strict=True):
            with column:
                st.plotly_chart(
                    analog_mini_chart(query_tail, entry.continuation, horizon_weeks),
                    width="stretch",
                )
                peak_note = (
                    f"{entry.peak_offset_weeks}w to its peak"
                    if entry.peak_offset_weeks >= 0
                    else f"peaked {-entry.peak_offset_weeks}w ago"
                )
                st.caption(f"**{entry.keyword}** · {peak_note} · {entry.similarity_pct:.0f}% similar")

    metrics_tab, importance_tab, live_tab = st.tabs(
        ["Metrics", "Feature importance", "Live input"]
    )

    with metrics_tab:
        st.markdown("**Model comparison (holdout, all cutoffs)**")
        st.dataframe(provider.get_model_comparison(), width="stretch")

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
        horizon = st.selectbox("Horizon (weeks ahead)", sorted(importance["horizon"].unique()))
        by_horizon = importance[importance["horizon"] == horizon].sort_values(
            "gain", ascending=False
        )
        st.dataframe(by_horizon, width="stretch")

    with live_tab:
        st.caption(
            "Live-прогноз на 4 недели от сегодняшней истории. Не путать с бэктестом — "
            "здесь ещё нет факта, с которым можно сравнить (Vitt сверяет вручную позже)."
        )
        with st.expander("Кандидаты из New_Trends_to_add.md (скоро)"):
            st.caption(
                "Новые trend-карточки из data/New_Trends_to_add.md ещё не прогнаны через "
                "keywords-пайплайн. Live-прогноз для них появится в будущем обновлении, "
                "когда данные будут собраны — здесь пока только этот текст."
            )

        analog_model = _load_analog_model(artifact_key, provider)
        lgbm_bundle = _load_live_lgbm_bundle(
            provider.paths.models_dir, live_model_cache_key(models_dir=provider.paths.models_dir)
        )

        user_api_key = st.text_input(
            "Trends API key",
            type="password",
            key="user_trends_api_key",
            help="Вставьте ваш личный TRENDS_API_KEY для Trends MCP.",
        )
        st.caption(
            "🔒 Ключ используется только для HTTPS-запросов этой браузерной сессии, "
            "не попадает в общий кэш Streamlit и не записывается в файлы. Если ключа "
            "ещё нет, получите его на [trendsmcp.ai](https://trendsmcp.ai)."
        )
        keyword_input = st.text_input("Keyword", placeholder="например: bubble tea")
        normalized_keyword = keyword_input.strip()
        normalized_api_key = user_api_key.strip()

        last_keyword = st.session_state.get("live_last_keyword", "")
        if normalized_keyword != last_keyword:
            st.session_state["live_result"] = None
            st.session_state["live_error"] = None
            st.session_state["live_last_keyword"] = normalized_keyword

        if st.button("Fetch & forecast"):
            if not normalized_api_key:
                st.session_state["live_result"] = None
                st.session_state["live_error"] = "Введите ваш Trends API key."
            elif not normalized_keyword:
                st.session_state["live_result"] = None
                st.session_state["live_error"] = "Введите keyword для прогноза."
            else:
                try:
                    client = TrendsClient(api_key=normalized_api_key, max_requests=10**9)
                    live_service = LiveForecastService(client=client, analog_model=analog_model)
                    live_result = live_service.forecast_analog(normalized_keyword)
                    if lgbm_bundle is not None:
                        lgbm_model, _lgbm_manifest = lgbm_bundle
                        live_result = live_service.forecast_lgbm(live_result, lgbm_model)
                    st.session_state["live_result"] = live_result
                    st.session_state["live_error"] = None
                except MissingApiKeyError:
                    st.session_state["live_result"] = None
                    st.session_state["live_error"] = "Введите ваш Trends API key перед запросом."
                except RateLimitHaltError:
                    st.session_state["live_result"] = None
                    st.session_state["live_error"] = (
                        "Лимит запросов для вашего Trends API key исчерпан. "
                        "Попробуйте другой ключ или повторите позже."
                    )
                except QuotaExceededError:
                    st.session_state["live_result"] = None
                    st.session_state["live_error"] = (
                        "Внутренний лимит демо-приложения исчерпан. Попробуйте позже."
                    )
                except LiveForecastError as exc:
                    st.session_state["live_result"] = None
                    st.session_state["live_error"] = f"Не удалось построить live-прогноз: {exc}"
                except TrendsClientError:
                    st.session_state["live_result"] = None
                    st.session_state["live_error"] = (
                        "Не удалось получить данные от Trends API для вашего ключа. "
                        "Проверьте ключ, лимиты и доступность сети, затем попробуйте снова."
                    )

        if st.session_state.get("live_error"):
            st.warning(st.session_state["live_error"])

        live_result = st.session_state.get("live_result")
        if live_result is not None:
            if live_result.fetched_from_cache:
                st.info(f"📦 Данные из кэша исследования — по состоянию на {live_result.data_as_of}")
            else:
                st.success(f"📡 Свежие данные из API — по состоянию на {live_result.data_as_of}")

            if "near_ceiling" in live_result.warnings:
                st.warning(
                    "⚠️ Индекс у потолка (≥90/100). На бэктесте в этом режиме ошибка "
                    "модели в 3–5 раз выше обычной, направление часто неверное — "
                    "прогнозу здесь доверять с осторожностью."
                )

            knn_tab, lgbm_tab = st.tabs(["Analog kNN", "Global LightGBM"])

            with knn_tab:
                fig = live_forecast_chart(
                    live_result.history,
                    live_result.forecasts["analog_knn"],
                    model="analog_knn",
                    history_window=history_window,
                )
                st.plotly_chart(fig, width="stretch")
                st.dataframe(
                    live_result.forecasts["analog_knn"][["horizon_week", "point", "lo90", "hi90"]],
                    width="stretch",
                )

            with lgbm_tab:
                if lgbm_bundle is None:
                    st.warning(
                        "Модель Global LightGBM ещё не обучена. Запустите обучение отдельной "
                        "командой `uv run python -m src.evaluate.run_lgbm`, затем перезапустите "
                        "Streamlit."
                    )
                elif "global_lgbm" in live_result.forecasts:
                    _lgbm_model, lgbm_manifest = lgbm_bundle
                    if lgbm_manifest.artifact_key != artifact_key:
                        st.warning(
                            "Модель Global LightGBM обучена на устаревших данных панели — "
                            "перезапустите `uv run python -m src.evaluate.run_lgbm`."
                        )
                    st.caption(
                        f"Модель обучена: {lgbm_manifest.trained_at:%Y-%m-%d %H:%M UTC} · "
                        f"данные для обучения по {lgbm_manifest.data_as_of}"
                    )
                    fig = live_forecast_chart(
                        live_result.history,
                        live_result.forecasts["global_lgbm"],
                        model="global_lgbm",
                        history_window=history_window,
                    )
                    st.plotly_chart(fig, width="stretch")
                    st.dataframe(
                        live_result.forecasts["global_lgbm"][
                            ["horizon_week", "point", "lo90", "hi90"]
                        ],
                        width="stretch",
                    )
                else:
                    st.info(
                        "Прогноз Global LightGBM для этого запроса недоступен. Нажмите "
                        "«Fetch & forecast» ещё раз."
                    )


if __name__ == "__main__":
    main()
