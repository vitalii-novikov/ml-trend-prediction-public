"""Shared Stage 4 collection planning helpers.

The Stage 4 plan covers every approved keyword: all roles go to the primary
source (google search), while only canonical/product roles additionally go to
the secondary sources (Stage 3 decision). Shared keywords across trends are
deduplicated at the (source, keyword) pair level — one pair is fetched and
stored exactly once.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from src.collect.client import request_key
from src.config import MAIN_SOURCES, AppPaths
from src.schema import KeywordRole, KeywordRow

ROLE_ORDER: tuple[KeywordRole, ...] = (
    "canonical",
    "synonym",
    "product",
    "category_neighbor",
)
SECONDARY_ROLES: frozenset[KeywordRole] = frozenset({"canonical", "product"})


@dataclass(frozen=True)
class ApprovedKeyword:
    trend_id: int
    role: KeywordRole
    keyword: str
    row_order: int


@dataclass(frozen=True)
class PlanPair:
    source: str
    keyword: str


@dataclass(frozen=True)
class PlanItem:
    trend_id: int
    role: KeywordRole
    keyword: str
    source: str

    @property
    def pair(self) -> PlanPair:
        return PlanPair(source=self.source, keyword=self.keyword)


def load_approved_keywords(
    path: str | Path,
    trend_ids: set[int] | None = None,
) -> tuple[ApprovedKeyword, ...]:
    keywords: list[ApprovedKeyword] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            keyword_row = KeywordRow.model_validate(row)
            if keyword_row.approved != "approved":
                continue
            if trend_ids is not None and keyword_row.trend_id not in trend_ids:
                continue
            keywords.append(
                ApprovedKeyword(
                    trend_id=keyword_row.trend_id,
                    role=keyword_row.role,
                    keyword=keyword_row.keyword,
                    row_order=index,
                )
            )
    return tuple(keywords)


def assert_requested_trends_have_keywords(
    keywords: tuple[ApprovedKeyword, ...],
    trend_ids: set[int] | None,
) -> None:
    if not trend_ids:
        return
    missing = trend_ids - {keyword.trend_id for keyword in keywords}
    if missing:
        raise ValueError(f"No approved keywords for trend IDs: {sorted(missing)}")


def build_main_plan(
    keywords: tuple[ApprovedKeyword, ...],
    sources: tuple[str, ...] = MAIN_SOURCES,
) -> tuple[PlanItem, ...]:
    """Build the trend-major Stage 4 plan (whole trends complete per batch)."""
    primary_source = sources[0]
    secondary_sources = sources[1:]
    items: list[PlanItem] = []

    for keyword in sorted(keywords, key=_sort_key):
        role_sources = [primary_source]
        if keyword.role in SECONDARY_ROLES:
            role_sources.extend(secondary_sources)
        items.extend(
            PlanItem(
                trend_id=keyword.trend_id,
                role=keyword.role,
                keyword=keyword.keyword,
                source=source,
            )
            for source in role_sources
        )
    return tuple(items)


def unique_pairs(items: tuple[PlanItem, ...]) -> tuple[PlanPair, ...]:
    seen: set[PlanPair] = set()
    pairs: list[PlanPair] = []
    for item in items:
        if item.pair in seen:
            continue
        seen.add(item.pair)
        pairs.append(item.pair)
    return tuple(pairs)


def cache_path(paths: AppPaths, pair: PlanPair) -> Path:
    return paths.raw_data_dir / f"{request_key(pair.source, pair.keyword)}.json"


def is_cached(paths: AppPaths, pair: PlanPair) -> bool:
    return cache_path(paths, pair).exists()


def parse_trend_ids(value: str | None) -> set[int] | None:
    if value is None:
        return None
    parsed = {int(item.strip()) for item in value.split(",") if item.strip()}
    if not parsed:
        raise ValueError("at least one trend ID is required")
    return parsed


def _sort_key(keyword: ApprovedKeyword) -> tuple[int, int, int]:
    return (keyword.trend_id, ROLE_ORDER.index(keyword.role), keyword.row_order)
