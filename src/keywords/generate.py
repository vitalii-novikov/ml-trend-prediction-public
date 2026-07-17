"""Keyword scaffold and validation CLI.

The actual five terms per trend are authored outside this module (LLM-generated,
then manually reviewed). This module parses the source trends CSV, merges
supplied terms, and validates leakage-safe keyword rules before writing
data/keywords.csv.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROJECT_ROOT
from src.schema import KeywordRow, TrendRecord

REQUIRED_ROLE_COUNTS: Counter[str] = Counter(
    {"canonical": 1, "synonym": 1, "product": 1, "category_neighbor": 2}
)
PROTECTED_UNIQUE_ROLES = {"canonical", "synonym", "product"}

TERMS_PER_TREND = sum(REQUIRED_ROLE_COUNTS.values())


class KeywordValidationError(ValueError):
    """Raised when keyword rows violate project validation rules."""


def parse_trends_csv(path: str | Path) -> list[TrendRecord]:
    df = pd.read_csv(path)
    required_columns = {
        "ID",
        "Год первого сигнала",
        "Сигнал",
        "Категория",
        "Класс исхода",
    }
    missing = required_columns.difference(df.columns)
    if missing:
        raise KeywordValidationError(f"Missing required trend columns: {sorted(missing)}")

    return [
        TrendRecord(
            trend_id=row["ID"],
            year=row["Год первого сигнала"],
            signal_text=row["Сигнал"],
            category=row["Категория"],
            outcome_class=row["Класс исхода"],
        )
        for row in df.to_dict(orient="records")
    ]


def scaffold_keyword_rows(
    generated_terms: Mapping[int | str, Mapping[str, str | Sequence[str]]],
) -> list[KeywordRow]:
    rows: list[KeywordRow] = []
    for trend_id, roles in generated_terms.items():
        for role in ("canonical", "synonym", "product"):
            keyword = roles.get(role)
            if not isinstance(keyword, str):
                raise KeywordValidationError(f"Trend {trend_id} missing string role {role}")
            rows.append(
                KeywordRow(
                    trend_id=trend_id,
                    role=role,
                    keyword=keyword.strip().lower(),
                    approved="pending",
                )
            )

        neighbors = roles.get("category_neighbor")
        if isinstance(neighbors, str) or not isinstance(neighbors, Sequence):
            raise KeywordValidationError(
                f"Trend {trend_id} must provide two category_neighbor terms"
            )
        for keyword in neighbors:
            if not isinstance(keyword, str):
                raise KeywordValidationError(
                    f"Trend {trend_id} has non-string category_neighbor term"
                )
            rows.append(
                KeywordRow(
                    trend_id=trend_id,
                    role="category_neighbor",
                    keyword=keyword.strip().lower(),
                    approved="pending",
                )
            )
    return rows


def validate_keywords(
    rows: Sequence[KeywordRow | Mapping[str, Any]],
    expected_trend_ids: set[int] | None = None,
) -> list[KeywordRow]:
    parsed = [
        row if isinstance(row, KeywordRow) else KeywordRow.model_validate(row) for row in rows
    ]
    by_trend: dict[int, list[KeywordRow]] = defaultdict(list)
    for row in parsed:
        by_trend[row.trend_id].append(row)

    if expected_trend_ids is not None:
        actual = set(by_trend)
        missing = expected_trend_ids - actual
        extra = actual - expected_trend_ids
        if missing or extra:
            raise KeywordValidationError(
                f"Keyword trend IDs mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
            )

    for trend_id, trend_rows in by_trend.items():
        counts = Counter(row.role for row in trend_rows)
        if counts != REQUIRED_ROLE_COUNTS:
            raise KeywordValidationError(
                f"Trend {trend_id} must have roles {dict(REQUIRED_ROLE_COUNTS)}, "
                f"got {dict(counts)}"
            )

    protected_seen: dict[str, int] = {}
    for row in parsed:
        if row.role not in PROTECTED_UNIQUE_ROLES:
            continue
        owner = protected_seen.get(row.keyword)
        if owner is not None and owner != row.trend_id:
            raise KeywordValidationError(
                f"Keyword '{row.keyword}' for role {row.role} appears in trends "
                f"{owner} and {row.trend_id}"
            )
        protected_seen[row.keyword] = row.trend_id

    return parsed


def merge_generated_terms(
    trends: Sequence[TrendRecord],
    generated_terms: Mapping[int | str, Mapping[str, str | Sequence[str]]],
) -> list[KeywordRow]:
    rows = scaffold_keyword_rows(generated_terms)
    return validate_keywords(rows, expected_trend_ids={trend.trend_id for trend in trends})


def load_keywords_csv(path: str | Path) -> list[KeywordRow]:
    df = pd.read_csv(path)
    return [KeywordRow.model_validate(row) for row in df.to_dict(orient="records")]


def write_keywords_csv(
    path: str | Path,
    rows: Sequence[KeywordRow | Mapping[str, Any]],
    *,
    expected_trend_ids: set[int] | None = None,
) -> None:
    validated = validate_keywords(rows, expected_trend_ids=expected_trend_ids)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row.model_dump(mode="json") for row in validated])
    df.to_csv(output, index=False)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate generated trend keywords")
    parser.add_argument("--check", type=Path, help="Validate an existing keywords.csv")
    parser.add_argument(
        "--trends-csv",
        type=Path,
        default=PROJECT_ROOT / "Legacy_Trends_sample2021.csv",
        help="Source trend CSV used to validate expected trend IDs",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("--check is required for the Stage 1 CLI")

    trends = parse_trends_csv(args.trends_csv)
    rows = load_keywords_csv(args.check)
    validate_keywords(rows, expected_trend_ids={trend.trend_id for trend in trends})
    print(f"valid keywords: {len(rows)} rows across {len(trends)} trends")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
