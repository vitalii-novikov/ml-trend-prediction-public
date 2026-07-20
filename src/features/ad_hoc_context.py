"""Query-time context features for ad hoc (build-your-own-predict) keywords.

`ContextBuilder.features_for()` (context.py) always returns `nan_context()`
for a keyword outside the frozen `trend_terms_df` — by design, it looks up
"parent trends" in that fixed table, which an ad hoc Stage 6 primary keyword
never belongs to. This module computes the SAME feature contract
(`NUMERIC_CONTEXT_FEATURES`/`CATEGORICAL_CONTEXT_FEATURES`) from the
role-labeled supporting histories the user just supplied instead of a
trend_terms lookup, so a trained `GlobalLGBMForecaster` (built expecting
exactly that feature set) can still score an ad hoc primary series.

Coverage is necessarily partial: only `category_neighbor`-role supporting
series move any feature (cat_momentum, its 4 lag variants,
share_of_neighbors_accelerating) — this mirrors the trained model's actual
feature set exactly, where `synonym` contributes to no feature at all and
`product`/`canonical` only feed `commerce_momentum` via a google-shopping
signal that ad hoc queries never fetch (no extra network calls). Exogenous
sources (shopping/youtube momentum+availability), commerce_momentum,
canonical_gap, and category_family always resolve to NaN here — the same
degradation `ContextBuilder` already exhibits for any unknown keyword.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.features.context import LAG_WEEKS, MOMENTUM_WEEKS, _lag_feature_name, nan_context

SupportingRole = Literal["synonym", "product", "category_neighbor"]

# Only these roles feed any ad hoc feature (see module docstring); the UI
# should be honest that synonym/product don't move the forecast yet.
MOMENTUM_ELIGIBLE_ROLES: frozenset[SupportingRole] = frozenset({"category_neighbor"})


@dataclass(frozen=True)
class _IndexedSeries:
    weeks: np.ndarray  # datetime64[ns], ascending
    values: np.ndarray  # float64


def ad_hoc_context_features(
    supporting: dict[SupportingRole, list[pd.DataFrame]],
    *,
    cutoff: object,
    momentum_weeks: int = MOMENTUM_WEEKS,
) -> dict[str, object]:
    """`supporting` maps role -> list of (week, index) history DataFrames.

    Only `category_neighbor` entries currently affect the result (see module
    docstring); other roles are accepted but contribute no signal yet.
    """
    neighbors = [
        _index_series(df) for df in supporting.get("category_neighbor", []) if not df.empty
    ]
    if not neighbors:
        return nan_context()

    cutoff_ts = pd.Timestamp(cutoff).to_datetime64()
    return {
        "shopping_momentum": float("nan"),
        "shopping_available": 0.0,
        "youtube_momentum": float("nan"),
        "youtube_available": 0.0,
        "cat_momentum": _aggregate_momentum(neighbors, cutoff_ts, momentum_weeks),
        **{
            _lag_feature_name(lag): _aggregate_momentum(
                neighbors, cutoff_ts - np.timedelta64(lag, "W"), momentum_weeks
            )
            for lag in LAG_WEEKS
        },
        "share_of_neighbors_accelerating": _share_accelerating(
            neighbors, cutoff_ts, momentum_weeks
        ),
        "commerce_momentum": float("nan"),  # no google-shopping data for ad hoc queries
        "canonical_gap": float("nan"),  # ad hoc primary IS the canonical; no separate sibling
        "role": "canonical",
        "category_family": np.nan,
    }


@dataclass(frozen=True)
class AdHocContext:
    """Duck-types `ContextBuilder.features_for` — swap in via
    `dataclasses.replace(forecaster, context=AdHocContext(...))` for a
    single ad hoc `.predict()` call; never mutates the loaded model."""

    supporting: dict[SupportingRole, list[pd.DataFrame]]
    momentum_weeks: int = MOMENTUM_WEEKS

    def features_for(self, keyword: str | None, cutoff: object) -> dict[str, object]:
        return ad_hoc_context_features(
            self.supporting, cutoff=cutoff, momentum_weeks=self.momentum_weeks
        )


def _index_series(history: pd.DataFrame) -> _IndexedSeries:
    ordered = history[["week", "index"]].dropna().sort_values("week")
    return _IndexedSeries(
        weeks=pd.to_datetime(ordered["week"]).to_numpy(dtype="datetime64[ns]"),
        values=ordered["index"].to_numpy(dtype=float),
    )


def _momentum(series: _IndexedSeries, cutoff: np.datetime64, momentum_weeks: int) -> float:
    """log1p-ratio at cutoff vs momentum_weeks earlier — identical to
    ContextBuilder._momentum, just against a directly-supplied series."""
    last = int(np.searchsorted(series.weeks, cutoff, side="right")) - 1
    previous = last - momentum_weeks
    if previous < 0 or last < 0:
        return float("nan")
    return float(np.log1p(series.values[last]) - np.log1p(series.values[previous]))


def _aggregate_momentum(
    neighbors: list[_IndexedSeries], cutoff: np.datetime64, momentum_weeks: int
) -> float:
    momenta = [_momentum(series, cutoff, momentum_weeks) for series in neighbors]
    finite = [value for value in momenta if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _share_accelerating(
    neighbors: list[_IndexedSeries], cutoff: np.datetime64, momentum_weeks: int
) -> float:
    previous_cutoff = cutoff - np.timedelta64(momentum_weeks, "W")
    flags = []
    for series in neighbors:
        current = _momentum(series, cutoff, momentum_weeks)
        previous = _momentum(series, previous_cutoff, momentum_weeks)
        if np.isfinite(current) and np.isfinite(previous):
            flags.append(current > previous)
    return float(np.mean(flags)) if flags else float("nan")


__all__ = [
    "MOMENTUM_ELIGIBLE_ROLES",
    "AdHocContext",
    "SupportingRole",
    "ad_hoc_context_features",
]
