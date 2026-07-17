"""Plotly figure builders for the Streamlit app.

Pure functions over already-shaped DataFrames from `DataProvider` — no
Streamlit imports, no data loading. Okabe-Ito colorblind-safe palette.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go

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
                fillcolor=_with_opacity(color, BAND_OPACITY),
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


def _with_opacity(hex_color: str, opacity: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{opacity})"
