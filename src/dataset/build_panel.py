"""Build the normalized panel parquet and data-quality artifacts from raw cache.

Pure local processing — never touches the network. Series set is exactly the
Stage 4 plan pairs; cleaning rules per docs/data.md: drop the incomplete last
week of every series, filter zero-baseline (999999%) artifact points, forward
fill gaps only for non-target sources with `is_imputed=True` (target
google-search gaps are never silently filled).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from src.collect.client import unwrap_envelope
from src.collect.planning import (
    ApprovedKeyword,
    PlanItem,
    PlanPair,
    build_main_plan,
    cache_path,
    load_approved_keywords,
    unique_pairs,
)
from src.config import MAIN_SOURCES, AppPaths, get_paths
from src.schema import PanelRow, TrendPoint, TrendTermRow, parse_wire_response

TARGET_SOURCE = MAIN_SOURCES[0]
MIN_TARGET_WEEKS = 40
ARTIFACT_VALUE_THRESHOLD = 100

PANEL_COLUMNS = ("keyword", "source", "week", "index", "volume", "is_imputed")
TREND_TERMS_COLUMNS = ("trend_id", "role", "keyword")


@dataclass(frozen=True)
class SeriesBuildResult:
    rows: tuple[PanelRow, ...]
    status: str
    artifacts_dropped: int = 0
    imputed_points: int = 0
    target_gaps: int = 0


@dataclass
class DQAccumulator:
    missing_cache_series: int = 0
    no_data_series: int = 0
    artifact_dropped_points: int = 0
    imputed_points: int = 0
    target_gap_points: int = 0
    series_lengths: dict[str, int] = field(default_factory=dict)
    short_series: list[str] = field(default_factory=list)
    present_pairs: set[PlanPair] = field(default_factory=set)


def build_panel(
    *,
    paths: AppPaths,
    keywords_csv_path: str | Path,
    sources: tuple[str, ...] = MAIN_SOURCES,
) -> dict[str, Any]:
    """Build panel.parquet + trend_terms.parquet and return the DQ summary."""
    keywords = load_approved_keywords(keywords_csv_path)
    plan_items = build_main_plan(keywords, sources)
    dq = DQAccumulator()
    panel_rows: list[PanelRow] = []

    for pair in unique_pairs(plan_items):
        result = _build_series(paths, pair)
        dq.artifact_dropped_points += result.artifacts_dropped
        dq.imputed_points += result.imputed_points
        dq.target_gap_points += result.target_gaps

        if result.status == "missing_cache":
            dq.missing_cache_series += 1
        elif result.status == "no_data":
            dq.no_data_series += 1

        if result.rows:
            dq.present_pairs.add(pair)
            series_id = _series_id(pair)
            dq.series_lengths[series_id] = len(result.rows)
            if len(result.rows) < MIN_TARGET_WEEKS:
                dq.short_series.append(series_id)
            panel_rows.extend(result.rows)

    trend_terms = _build_trend_terms(keywords)
    dq_json = _build_dq_json(plan_items, dq, trend_terms)
    _write_outputs(paths, panel_rows, trend_terms, dq_json)
    return dq_json


def _build_series(paths: AppPaths, pair: PlanPair) -> SeriesBuildResult:
    raw_path = cache_path(paths, pair)
    if not raw_path.exists():
        return SeriesBuildResult(rows=(), status="missing_cache")

    _, body = unwrap_envelope(raw_path.read_bytes())
    filtered_body, dropped = _filter_artifact_points(body)
    response = parse_wire_response(filtered_body, source=pair.source, keyword=pair.keyword)
    if response.status != "ok":
        return SeriesBuildResult(rows=(), status=response.status, artifacts_dropped=dropped)

    rows, imputed, target_gaps = _regularize_points(pair, response.points)
    return SeriesBuildResult(
        rows=tuple(rows),
        status="ok" if rows else "no_data",
        artifacts_dropped=dropped,
        imputed_points=imputed,
        target_gaps=target_gaps,
    )


def _filter_artifact_points(body: bytes) -> tuple[bytes, int]:
    """Drop zero-baseline growth artifacts before strict schema validation."""
    parsed = json.loads(body)
    if not isinstance(parsed, list):
        return body, 0

    kept: list[object] = []
    dropped = 0
    for item in parsed:
        value = _artifact_value(item.get("value")) if isinstance(item, dict) else None
        if value is not None and value > ARTIFACT_VALUE_THRESHOLD:
            dropped += 1
            continue
        kept.append(item)
    return json.dumps(kept).encode("utf-8"), dropped


def _artifact_value(value: object) -> float | None:
    """Coerce a wire value to float for the artifact check (strings included)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _regularize_points(
    pair: PlanPair,
    points: Sequence[TrendPoint],
) -> tuple[list[PanelRow], int, int]:
    """Snap weeks to Monday, drop the last week, fill non-target gaps."""
    snapped: dict[date, TrendPoint] = {
        week_start(point.week): point for point in points
    }
    if snapped:
        snapped.pop(max(snapped))
    if not snapped:
        return [], 0, 0

    weeks = sorted(snapped)
    rows: list[PanelRow] = []
    imputed = 0
    target_gaps = 0
    last_observed: TrendPoint | None = None

    current = weeks[0]
    while current <= weeks[-1]:
        point = snapped.get(current)
        if point is not None:
            last_observed = point
            rows.append(_panel_row(pair, current, point, is_imputed=False))
        elif pair.source == TARGET_SOURCE:
            target_gaps += 1
        elif last_observed is not None:
            rows.append(_panel_row(pair, current, last_observed, is_imputed=True))
            imputed += 1
        current += timedelta(days=7)

    return rows, imputed, target_gaps


def _panel_row(
    pair: PlanPair,
    week: date,
    point: TrendPoint,
    *,
    is_imputed: bool,
) -> PanelRow:
    return PanelRow(
        keyword=pair.keyword,
        source=pair.source,
        week=week,
        index=point.index,
        volume=point.volume,
        is_imputed=is_imputed,
    )


def _build_trend_terms(keywords: tuple[ApprovedKeyword, ...]) -> list[TrendTermRow]:
    return [
        TrendTermRow(trend_id=keyword.trend_id, role=keyword.role, keyword=keyword.keyword)
        for keyword in keywords
    ]


def _build_dq_json(
    plan_items: tuple[PlanItem, ...],
    dq: DQAccumulator,
    trend_terms: list[TrendTermRow],
) -> dict[str, Any]:
    planned_pairs = unique_pairs(plan_items)
    per_trend_planned = Counter(item.trend_id for item in plan_items)
    per_trend_present = Counter(
        item.trend_id for item in plan_items if item.pair in dq.present_pairs
    )
    # Per-source counts are pair-level (deduped), consistent with planned_series.
    per_source_planned = Counter(pair.source for pair in planned_pairs)
    per_source_present = Counter(pair.source for pair in dq.present_pairs)
    canonical_lengths = _canonical_target_lengths(trend_terms, dq.series_lengths)
    excluded = sorted(
        trend_id
        for trend_id, length in canonical_lengths.items()
        if length < MIN_TARGET_WEEKS
    )

    return {
        "planned_series": len(planned_pairs),
        "present_series": len(dq.present_pairs),
        "missing_cache_series": dq.missing_cache_series,
        "no_data_series": dq.no_data_series,
        "artifact_dropped_points": dq.artifact_dropped_points,
        "imputed_points": dq.imputed_points,
        "target_gap_points": dq.target_gap_points,
        "short_series": sorted(dq.short_series),
        "excluded_trend_ids": excluded,
        "per_trend_coverage": {
            str(trend_id): {
                "planned": per_trend_planned[trend_id],
                "present": per_trend_present[trend_id],
            }
            for trend_id in sorted(per_trend_planned)
        },
        "per_source_series_counts": {
            source: {
                "planned": per_source_planned[source],
                "present": per_source_present[source],
            }
            for source in sorted(per_source_planned)
        },
        "series_lengths": dict(sorted(dq.series_lengths.items())),
    }


def _canonical_target_lengths(
    trend_terms: list[TrendTermRow],
    series_lengths: dict[str, int],
) -> dict[int, int]:
    return {
        term.trend_id: series_lengths.get(
            _series_id(PlanPair(source=TARGET_SOURCE, keyword=term.keyword)), 0
        )
        for term in trend_terms
        if term.role == "canonical"
    }


def _write_outputs(
    paths: AppPaths,
    panel_rows: list[PanelRow],
    trend_terms: list[TrendTermRow],
    dq_json: dict[str, Any],
) -> None:
    paths.processed_data_dir.mkdir(parents=True, exist_ok=True)

    panel_df = pd.DataFrame(
        [row.model_dump() for row in panel_rows], columns=list(PANEL_COLUMNS)
    )
    panel_df["week"] = pd.to_datetime(panel_df["week"])
    panel_df.to_parquet(paths.processed_data_dir / "panel.parquet", index=False)

    terms_df = pd.DataFrame(
        [row.model_dump() for row in trend_terms], columns=list(TREND_TERMS_COLUMNS)
    )
    terms_df.to_parquet(paths.processed_data_dir / "trend_terms.parquet", index=False)

    (paths.processed_data_dir / "panel_dq.json").write_text(
        json.dumps(dq_json, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_markdown(paths.processed_data_dir / "panel_dq_report.md", dq_json)


def _write_markdown(path: Path, dq_json: dict[str, Any]) -> None:
    lines = [
        "# Panel Data Quality",
        "",
        f"- planned series: {dq_json['planned_series']}",
        f"- present series: {dq_json['present_series']}",
        f"- missing cache series: {dq_json['missing_cache_series']}",
        f"- no-data series: {dq_json['no_data_series']}",
        f"- artifact-dropped points: {dq_json['artifact_dropped_points']}",
        f"- imputed points (non-target ffill): {dq_json['imputed_points']}",
        f"- target gap points (left missing): {dq_json['target_gap_points']}",
        f"- excluded trend IDs (canonical target < {MIN_TARGET_WEEKS} weeks): "
        f"{dq_json['excluded_trend_ids']}",
        "",
        "## Per-Source Series Counts",
        "",
        "| source | present/planned |",
        "|---|---:|",
    ]
    for source, counts in dq_json["per_source_series_counts"].items():
        lines.append(f"| {source} | {counts['present']}/{counts['planned']} |")

    lines.extend(
        [
            "",
            "## Per-Trend Coverage",
            "",
            "| trend_id | present/planned |",
            "|---:|---:|",
        ]
    )
    for trend_id, counts in dq_json["per_trend_coverage"].items():
        lines.append(f"| {trend_id} | {counts['present']}/{counts['planned']} |")

    lines.extend(
        [
            "",
            f"## Short Series (< {MIN_TARGET_WEEKS} weeks)",
            "",
            "| series | length |",
            "|---|---:|",
        ]
    )
    for series in dq_json["short_series"]:
        lines.append(f"| {series} | {dq_json['series_lengths'].get(series, 0)} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _series_id(pair: PlanPair) -> str:
    return f"{pair.source}::{pair.keyword}"


def week_start(value: date) -> date:
    """Snap to the Monday of the containing week (shared with live_forecast.py)."""
    return value - timedelta(days=value.weekday())


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Stage 4 panel artifacts")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--keywords-csv", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    paths = get_paths(args.project_root)
    dq_json = build_panel(
        paths=paths,
        keywords_csv_path=args.keywords_csv or paths.keywords_csv,
    )
    print(f"Panel artifacts written to {paths.processed_data_dir}")
    print(
        f"- series present/planned: {dq_json['present_series']}/{dq_json['planned_series']}"
    )
    print(f"- excluded trend IDs: {dq_json['excluded_trend_ids']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
