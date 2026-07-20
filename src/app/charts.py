"""Plotly figure builders for the Streamlit app.

Pure functions over already-shaped DataFrames from `DataProvider` — no
Streamlit imports, no data loading. Okabe-Ito colorblind-safe palette.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PRIMARY_MODELS: tuple[str, ...] = ("naive", "analog_knn", "global_lgbm")
MODEL_LABELS: dict[str, str] = {
    "naive": "Baseline (naive)",
    "analog_knn": "Analog kNN",
    "global_lgbm": "Global LightGBM",
}
MODEL_COLORS: dict[str, str] = {
    "naive": "#E69F00",  # Okabe-Ito orange
    "analog_knn": "#56B4E9",  # Okabe-Ito sky blue
    "global_lgbm": "#009E73",  # Okabe-Ito green
}
HISTORY_COLOR = "#000000"
BAND_OPACITY = 0.18
# Two analog_knn + global_lgbm CI bands overlap in the always-both detail
# chart (Stage 4/6); BAND_OPACITY alone reads muddy when stacked.
DUAL_BAND_OPACITY = 0.12
DETAIL_MODELS: tuple[str, ...] = ("analog_knn", "global_lgbm")
GalleryHistoryWindow = Literal["12m", "8w"]
GALLERY_HISTORY_WINDOW_LABELS: dict[GalleryHistoryWindow, str] = {
    "12m": "12 месяцев",
    "8w": "8 недель",
}
GALLERY_HISTORY_WINDOW_WEEKS: dict[GalleryHistoryWindow, int] = {
    "12m": 52,
    "8w": 8,
}
SPARKLINE_RANGE = (0, 120)
_YAXIS_MARGIN = 5.0


def forecast_chart(
    history: pd.DataFrame,
    forecasts: dict[str, pd.DataFrame],
    *,
    active_model: str,
    compare: bool,
    show_actual: bool = True,
    history_window: Literal["all", "16w", "4w"] = "16w",
) -> go.Figure:
    """History + forecast chart.

    `forecasts` maps model name -> DataFrame with columns horizon_week,
    y_true, point, lo90, hi90 (as returned by `DataProvider.get_forecast`).
    The active model gets a CI band; in compare mode the other
    `PRIMARY_MODELS` are overlaid as point-only lines. `history_window` only
    trims the history line-trace (display-only); it never touches `forecasts`.
    """
    if history.empty:
        raise ValueError("history must contain at least one observation")
    fig = go.Figure()
    history_trace = _slice_history(history, history_window)
    fig.add_trace(
        go.Scatter(
            x=history_trace["week"],
            y=history_trace["index"],
            mode="lines",
            name="History",
            line={"color": HISTORY_COLOR, "width": 2},
        )
    )

    active_forecast = forecasts[active_model]
    horizon_weeks = pd.to_datetime(active_forecast["horizon_week"])
    last_week = history["week"].iloc[-1]
    last_value = history["index"].iloc[-1]

    if show_actual:
        fig.add_trace(
            go.Scatter(
                x=[last_week, *horizon_weeks],
                y=[last_value, *active_forecast["y_true"]],
                mode="lines",
                name="Actual (realized)",
                line={"color": HISTORY_COLOR, "width": 2, "dash": "dash"},
            )
        )

    models_to_plot = list(PRIMARY_MODELS) if compare else [active_model]
    for model in models_to_plot:
        if model not in forecasts:
            continue
        _add_forecast_trace(
            fig,
            forecasts[model],
            last_week=last_week,
            last_value=last_value,
            model=model,
            with_band=(model == active_model),
        )

    fig.update_layout(
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        hovermode="x unified",
        yaxis={"range": list(_forecast_yaxis_range(history, forecasts))},
    )
    return fig


def live_forecast_chart(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    *,
    model: str = "analog_knn",
    history_window: Literal["all", "16w", "4w"] = "16w",
) -> go.Figure:
    """Live-forecast variant: no "Actual" trace (the future hasn't happened yet)."""
    return forecast_chart(
        history,
        {model: forecast},
        active_model=model,
        compare=False,
        show_actual=False,
        history_window=history_window,
    )


def _add_forecast_trace(
    fig: go.Figure,
    forecast: pd.DataFrame,
    *,
    last_week: Any,
    last_value: float,
    model: str,
    with_band: bool,
    band_opacity: float = BAND_OPACITY,
) -> None:
    color = MODEL_COLORS.get(model, "#999999")
    horizon_weeks = pd.to_datetime(forecast["horizon_week"])
    x = [last_week, *horizon_weeks]

    if with_band:
        lo = [last_value, *forecast["lo90"]]
        hi = [last_value, *forecast["hi90"]]
        fig.add_trace(
            go.Scatter(
                x=[*x, *x[::-1]],
                y=[*hi, *lo[::-1]],
                fill="toself",
                fillcolor=_with_opacity(color, band_opacity),
                line={"color": "rgba(0,0,0,0)"},
                name=f"{MODEL_LABELS.get(model, model)} 90% CI",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=[last_value, *forecast["point"]],
            mode="lines+markers",
            name=MODEL_LABELS.get(model, model),
            line={"color": color, "width": 2},
        )
    )


def analog_mini_chart(
    query_tail: pd.DataFrame, continuation: Sequence[float], horizon_weeks: Sequence[Any]
) -> go.Figure:
    """Small sparkline: query tail + the analog's re-projected continuation."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=query_tail["week"],
            y=query_tail["index"],
            mode="lines",
            line={"color": HISTORY_COLOR, "width": 1.5},
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[query_tail["week"].iloc[-1], *horizon_weeks],
            y=[query_tail["index"].iloc[-1], *continuation],
            mode="lines",
            line={"color": MODEL_COLORS["analog_knn"], "width": 1.5, "dash": "dot"},
            showlegend=False,
        )
    )
    fig.update_layout(
        height=160,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return fig


def sparkline_chart(history: pd.DataFrame, *, height: int = 100) -> go.Figure:
    """Minimal gallery-card / supporting-series sparkline.

    Fixed [0, 100] y-range (the Trends index scale) and fully hidden
    axes/ticks/numbers, so cards stay visually comparable regardless of a
    given keyword's actual value range — a flat-at-5 trend and a flat-at-80
    trend must not look like they're on different scales.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history["week"],
            y=history["index"],
            mode="lines",
            line={"color": HISTORY_COLOR, "width": 1.5},
            showlegend=False,
        )
    )
    fig.update_layout(
        height=height,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        xaxis={"visible": False},
        yaxis={"visible": False, "range": list(SPARKLINE_RANGE)},
        showlegend=False,
    )
    return fig


def dual_model_detail_chart(
    history: pd.DataFrame,
    forecasts: pd.DataFrame,
    *,
    keyword: str,
    history_window: GalleryHistoryWindow = "12m",
) -> go.Figure:
    """Gallery detail-view chart: analog_knn + global_lgbm, always both.

    `forecasts` is the long-format frame from `DataProvider.get_latest_forecast`
    (columns: model, horizon, horizon_week, point, lo90, hi90) — no model
    switcher, no "Actual" trace (these are live forecasts, not backtest
    windows with a realized y_true). `keyword` becomes the Plotly-native
    title so an exported HTML/PNG stays self-explanatory without Streamlit
    chrome around it.
    """
    if history.empty:
        raise ValueError("history must contain at least one observation")
    fig = go.Figure()
    history_trace = _slice_history_weeks(history, history_window)
    fig.add_trace(
        go.Scatter(
            x=history_trace["week"],
            y=history_trace["index"],
            mode="lines",
            name="History",
            line={"color": HISTORY_COLOR, "width": 2},
        )
    )

    last_week = history["week"].iloc[-1]
    last_value = history["index"].iloc[-1]
    for model in DETAIL_MODELS:
        model_forecast = forecasts[forecasts["model"] == model].sort_values("horizon")
        if model_forecast.empty:
            continue
        _add_forecast_trace(
            fig,
            model_forecast,
            last_week=last_week,
            last_value=last_value,
            model=model,
            with_band=True,
            band_opacity=DUAL_BAND_OPACITY,
        )

    fig.update_layout(
        title={"text": f"Main keyword - {keyword}", "x": 0.0, "xanchor": "left", "y": 0.98, "yanchor": "top"},
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0},
        hovermode="x unified",
        yaxis={"range": list(_forecast_yaxis_range(history, forecasts))},
    )
    return fig


def combined_export_figure(
    history: pd.DataFrame,
    forecasts: pd.DataFrame,
    keyword: str,
    supporting: Sequence[tuple[str, str, pd.DataFrame]],
    *,
    history_window: GalleryHistoryWindow = "12m",
) -> go.Figure:
    """Self-contained export figure: primary detail chart on top, one
    supporting-keyword sparkline per column below it — opening the exported
    file shows everything, no separate per-keyword files needed. Falls back
    to the plain detail chart when there's no supporting term to show.
    `history_window` must match whatever the caller rendered on screen (the
    gallery lets the user toggle 12m/8w) so the export isn't silently stuck
    on the default.
    """
    if not supporting:
        return dual_model_detail_chart(history, forecasts, keyword=keyword, history_window=history_window)

    n_supporting = len(supporting)
    primary_fig = dual_model_detail_chart(
        history, forecasts, keyword=keyword, history_window=history_window
    )
    fig = make_subplots(
        rows=2,
        cols=n_supporting,
        row_heights=[0.7, 0.3],
        specs=[
            [{"colspan": n_supporting}, *([None] * (n_supporting - 1))],
            [{} for _ in range(n_supporting)],
        ],
        subplot_titles=[keyword, *(f"{kw} ({role})" for role, kw, _hist in supporting)],
        vertical_spacing=0.15,
    )

    for trace in primary_fig.data:
        fig.add_trace(trace, row=1, col=1)
    fig.update_yaxes(range=list(primary_fig.layout.yaxis.range), row=1, col=1)

    for column, (_role, _keyword, supporting_history) in enumerate(supporting, start=1):
        if supporting_history.empty:
            continue
        spark_fig = sparkline_chart(supporting_history)
        for trace in spark_fig.data:
            fig.add_trace(trace, row=2, col=column)
        fig.update_yaxes(range=list(SPARKLINE_RANGE), visible=False, row=2, col=column)
        fig.update_xaxes(visible=False, row=2, col=column)

    fig.update_layout(margin={"l": 10, "r": 10, "t": 60, "b": 10}, showlegend=True)
    return fig


def _slice_history_weeks(history: pd.DataFrame, window: GalleryHistoryWindow) -> pd.DataFrame:
    return history.tail(GALLERY_HISTORY_WINDOW_WEEKS[window])


def _slice_history(
    history: pd.DataFrame, history_window: Literal["all", "16w", "4w"]
) -> pd.DataFrame:
    if history_window == "all":
        return history
    if history_window == "16w":
        return history.tail(16)
    if history_window == "4w":
        return history.tail(4)
    raise ValueError(f"Unknown history_window: {history_window!r}")


def _forecast_yaxis_range(
    history: pd.DataFrame, forecasts: dict[str, pd.DataFrame] | pd.DataFrame
) -> tuple[float, float]:
    """[0, 120] baseline, expanded only when a forecast `point` exceeds it.

    Only `point` values count (never `lo90`/`hi90` — a wide CI band may still
    visually clip). History is included too for consistency, but the Trends
    index is capped at 100 by construction so it never actually drives the
    expansion in practice.
    """
    base_low, base_high = 0.0, 120.0
    frames = list(forecasts.values()) if isinstance(forecasts, dict) else [forecasts]
    series_list = [history["index"], *(frame["point"] for frame in frames if not frame.empty)]
    max_value = max((series.max() for series in series_list if not series.empty), default=base_high)
    if max_value > base_high:
        return (base_low, float(max_value) + _YAXIS_MARGIN)
    return (base_low, base_high)


def _with_opacity(hex_color: str, opacity: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{opacity})"
