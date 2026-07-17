"""Trend-context features for the global model, masked by calendar cutoff.

Context is always collapsed to scalars (plan, Stage 7): the model never
ingests raw sibling series. Resolution per target keyword:

- own exogenous momentum + availability from google shopping / youtube;
- cat_momentum: mean google-search momentum of the parent trends'
  category-neighbor keywords, excluding the target itself;
- commerce_momentum: mean google-shopping momentum of the parent trends'
  canonical + product keywords;
- canonical_gap: own momentum minus the parent canonical momentum
  (excluding the target itself — a canonical target gets NaN);
- multiple parent trends average their context; an unknown keyword (live
  input) gets all-NaN context and the model degrades to own-series dynamics.

Anti-leak: ``protected_keywords`` (canonical/synonym/product terms of
holdout trends) are excluded from every aggregation while building the
TRAINING set, per the sacred rule. At predict time the fitted model uses an
unprotected view (``without_protection``): reading a holdout trend's own
pre-cutoff context is not leakage — the harness already hands the model that
trend's own history, and nothing after the cutoff is ever visible.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.schema import TrendRecord
from src.splits.category_families import extract_category_family

TARGET_SOURCE = "google search"
COMMERCE_SOURCE = "google shopping"
EXOG_SOURCES = ("google shopping", "youtube")
MOMENTUM_WEEKS = 4
ROLE_PRIORITY = {"canonical": 0, "synonym": 1, "product": 2, "category_neighbor": 3}
# Choi & Varian leading-indicator range: neighbor demand may lead the target
# by 1-4 weeks. Single source of truth for both the feature-name layout below
# and the columns built in features_for() — keeps the two from drifting apart.
LAG_WEEKS: tuple[int, ...] = (1, 2, 3, 4)


def _lag_feature_name(lag: int) -> str:
    return f"cat_momentum_lag{lag}"


NUMERIC_CONTEXT_FEATURES = (
    "shopping_momentum",
    "shopping_available",
    "youtube_momentum",
    "youtube_available",
    "cat_momentum",
    *(_lag_feature_name(lag) for lag in LAG_WEEKS),
    "share_of_neighbors_accelerating",
    "commerce_momentum",
    "canonical_gap",
)
CATEGORICAL_CONTEXT_FEATURES = ("role", "category_family")


@dataclass(frozen=True)
class _IndexedSeries:
    weeks: np.ndarray  # datetime64[ns], ascending
    values: np.ndarray  # float64


class ContextBuilder:
    """Cutoff-masked scalar context for one keyword at a time."""

    def __init__(
        self,
        *,
        panel_df: pd.DataFrame,
        trend_terms_df: pd.DataFrame,
        trend_records: Iterable[TrendRecord] = (),
        protected_keywords: frozenset[str] = frozenset(),
        momentum_weeks: int = MOMENTUM_WEEKS,
    ) -> None:
        _require_columns(panel_df, {"keyword", "source", "week", "index"}, "panel")
        _require_columns(trend_terms_df, {"trend_id", "role", "keyword"}, "trend_terms")
        if momentum_weeks < 1:
            raise ValueError("momentum_weeks must be >= 1")
        self.protected_keywords = frozenset(protected_keywords)
        self.momentum_weeks = momentum_weeks
        self._series_index = _build_series_index(panel_df)
        self._terms = trend_terms_df[["trend_id", "role", "keyword"]].copy()
        self._terms["keyword"] = self._terms["keyword"].astype(str)
        self._parents_by_keyword = _parents_by_keyword(self._terms)
        self._family_by_trend = {
            record.trend_id: extract_category_family(record.category)
            for record in trend_records
        }
        self._keywords_by_trend_role: dict[tuple[int, str], tuple[str, ...]] = {
            (int(trend_id), str(role)): tuple(group["keyword"])
            for (trend_id, role), group in self._terms.groupby(["trend_id", "role"], sort=True)
        }

    def without_protection(self) -> "ContextBuilder":
        """Predict-time view sharing the same panel index, no keyword bans."""
        clone = object.__new__(ContextBuilder)
        clone.__dict__ = {**self.__dict__, "protected_keywords": frozenset()}
        return clone

    def features_for(self, keyword: str | None, cutoff: object) -> dict[str, object]:
        if keyword is None or str(keyword) not in self._parents_by_keyword:
            return nan_context()
        keyword = str(keyword)
        cutoff_ts = pd.Timestamp(cutoff).to_datetime64()
        parents = self._parents_by_keyword[keyword]
        own_momentum = self._momentum(keyword, TARGET_SOURCE, cutoff_ts)
        return {
            "shopping_momentum": self._momentum(keyword, "google shopping", cutoff_ts),
            "shopping_available": self._availability(keyword, "google shopping", cutoff_ts),
            "youtube_momentum": self._momentum(keyword, "youtube", cutoff_ts),
            "youtube_available": self._availability(keyword, "youtube", cutoff_ts),
            "cat_momentum": self._aggregate_momentum(
                parents, roles=("category_neighbor",), source=TARGET_SOURCE,
                exclude=keyword, cutoff=cutoff_ts,
            ),
            **{
                _lag_feature_name(lag): self._aggregate_momentum(
                    parents, roles=("category_neighbor",), source=TARGET_SOURCE,
                    exclude=keyword, cutoff=self._shift_cutoff_weeks(cutoff_ts, lag),
                )
                for lag in LAG_WEEKS
            },
            "share_of_neighbors_accelerating": self._share_accelerating(
                parents, exclude=keyword, cutoff=cutoff_ts,
            ),
            "commerce_momentum": self._aggregate_momentum(
                parents, roles=("canonical", "product"), source=COMMERCE_SOURCE,
                exclude=None, cutoff=cutoff_ts,
            ),
            "canonical_gap": self._canonical_gap(keyword, parents, own_momentum, cutoff_ts),
            "role": _strongest_role(role for _, role in parents),
            "category_family": self._category_family(parents),
        }

    def _canonical_gap(
        self,
        keyword: str,
        parents: tuple[tuple[int, str], ...],
        own_momentum: float,
        cutoff: np.datetime64,
    ) -> float:
        if not np.isfinite(own_momentum):
            return float("nan")
        canonical = self._aggregate_momentum(
            parents, roles=("canonical",), source=TARGET_SOURCE, exclude=keyword, cutoff=cutoff
        )
        return own_momentum - canonical if np.isfinite(canonical) else float("nan")

    def _candidate_keywords(
        self,
        parents: tuple[tuple[int, str], ...],
        *,
        roles: tuple[str, ...],
        exclude: str | None,
    ) -> set[str]:
        return {
            candidate
            for trend_id, _ in parents
            for role in roles
            for candidate in self._keywords_by_trend_role.get((trend_id, role), ())
            if candidate != exclude and candidate not in self.protected_keywords
        }

    def _aggregate_momentum(
        self,
        parents: tuple[tuple[int, str], ...],
        *,
        roles: tuple[str, ...],
        source: str,
        exclude: str | None,
        cutoff: np.datetime64,
    ) -> float:
        candidates = self._candidate_keywords(parents, roles=roles, exclude=exclude)
        momenta = [self._momentum(candidate, source, cutoff) for candidate in sorted(candidates)]
        finite = [value for value in momenta if np.isfinite(value)]
        return float(np.mean(finite)) if finite else float("nan")

    def _share_accelerating(
        self,
        parents: tuple[tuple[int, str], ...],
        *,
        exclude: str | None,
        cutoff: np.datetime64,
    ) -> float:
        """Fraction of category-neighbor candidates whose momentum over the
        most recent window is greater than their momentum over the prior,
        non-overlapping window — breadth of participation, not mean strength.
        """
        candidates = self._candidate_keywords(
            parents, roles=("category_neighbor",), exclude=exclude
        )
        previous_cutoff = self._shift_cutoff_weeks(cutoff, self.momentum_weeks)
        flags = []
        for candidate in sorted(candidates):
            current = self._momentum(candidate, TARGET_SOURCE, cutoff)
            previous = self._momentum(candidate, TARGET_SOURCE, previous_cutoff)
            if np.isfinite(current) and np.isfinite(previous):
                flags.append(current > previous)
        return float(np.mean(flags)) if flags else float("nan")

    def _shift_cutoff_weeks(self, cutoff: np.datetime64, weeks: int) -> np.datetime64:
        return cutoff - np.timedelta64(weeks, "W")

    def _momentum(self, keyword: str, source: str, cutoff: np.datetime64) -> float:
        """log1p-ratio of the value at cutoff vs ``momentum_weeks`` earlier.

        Computed on the native 0-100 index scale: sources share that scale by
        construction, and log1p keeps zero weeks finite.
        """
        series = self._series_index.get((keyword, source))
        if series is None:
            return float("nan")
        last = int(np.searchsorted(series.weeks, cutoff, side="right")) - 1
        previous = last - self.momentum_weeks
        if previous < 0:
            return float("nan")
        return float(
            np.log1p(series.values[last]) - np.log1p(series.values[previous])
        )

    def _availability(self, keyword: str, source: str, cutoff: np.datetime64) -> float:
        series = self._series_index.get((keyword, source))
        if series is None:
            return 0.0
        return float(np.searchsorted(series.weeks, cutoff, side="right") > 0)

    def _category_family(self, parents: tuple[tuple[int, str], ...]) -> object:
        families = sorted(
            {
                self._family_by_trend[trend_id]
                for trend_id, _ in parents
                if trend_id in self._family_by_trend
            }
        )
        if not families:
            return np.nan
        return families[0] if len(families) == 1 else "multi"


def nan_context() -> dict[str, object]:
    context: dict[str, object] = dict.fromkeys(NUMERIC_CONTEXT_FEATURES, float("nan"))
    context.update(dict.fromkeys(CATEGORICAL_CONTEXT_FEATURES, np.nan))
    return context


def _build_series_index(panel_df: pd.DataFrame) -> dict[tuple[str, str], _IndexedSeries]:
    panel = panel_df[["keyword", "source", "week", "index"]].dropna(subset=["week", "index"])
    panel = panel.assign(
        keyword=panel["keyword"].astype(str),
        source=panel["source"].astype(str),
        week=pd.to_datetime(panel["week"]),
    ).sort_values(["keyword", "source", "week"])
    return {
        (str(keyword), str(source)): _IndexedSeries(
            weeks=group["week"].to_numpy(dtype="datetime64[ns]"),
            values=group["index"].to_numpy(dtype=float),
        )
        for (keyword, source), group in panel.groupby(["keyword", "source"], sort=True)
    }


def _parents_by_keyword(terms: pd.DataFrame) -> dict[str, tuple[tuple[int, str], ...]]:
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in terms.itertuples(index=False):
        grouped[str(row.keyword)].append((int(row.trend_id), str(row.role)))
    return {keyword: tuple(sorted(set(values))) for keyword, values in grouped.items()}


def _strongest_role(roles: Iterable[str]) -> str:
    return min(roles, key=lambda role: ROLE_PRIORITY.get(role, len(ROLE_PRIORITY)))


def _require_columns(df: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing {label} columns: {sorted(missing)}")
