"""Series-level anti-leakage rule (sacred, docs/models-and-evaluation.md).

Canonical/synonym/product keywords of holdout trends are excluded from every
training, calibration, and analog library. Shared category-neighbor keywords
stay eligible — unless the same keyword is also a canonical/synonym/product
term of some holdout trend.

Stage 5 baselines are univariate, so nothing consumes this module yet: every
Stage 6 (analog library) and Stage 7 (LightGBM training set) candidate-series
builder MUST filter through training_eligible_keywords() and cover that wiring
with an integration test (plan, Stage 6 gate).
"""

from __future__ import annotations

import pandas as pd

PROTECTED_HOLDOUT_ROLES = frozenset({"canonical", "synonym", "product"})
_REQUIRED_COLUMNS = frozenset({"trend_id", "role", "keyword"})


def excluded_holdout_keywords(
    trend_terms_df: pd.DataFrame,
    holdout_trend_ids: set[int],
) -> set[str]:
    """Keywords banned from training/calibration/analog libraries."""
    _require_columns(trend_terms_df)
    if not holdout_trend_ids:
        return set()
    holdout_terms = trend_terms_df[trend_terms_df["trend_id"].isin(holdout_trend_ids)]
    protected = holdout_terms[holdout_terms["role"].isin(PROTECTED_HOLDOUT_ROLES)]
    return set(protected["keyword"].astype(str))


def training_eligible_keywords(
    all_keywords: set[str],
    trend_terms_df: pd.DataFrame,
    holdout_trend_ids: set[int],
) -> set[str]:
    """Keyword universe minus leakage-sensitive holdout terms."""
    return set(all_keywords) - excluded_holdout_keywords(trend_terms_df, holdout_trend_ids)


def _require_columns(df: pd.DataFrame) -> None:
    missing = _REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required trend_terms columns: {sorted(missing)}")
