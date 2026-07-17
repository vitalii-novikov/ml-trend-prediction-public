"""Core project schemas."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

KeywordRole = Literal["canonical", "synonym", "product", "category_neighbor"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TrendRecord(StrictModel):
    trend_id: int
    year: int
    signal_text: str = Field(min_length=1)
    category: str = Field(min_length=1)
    outcome_class: str = Field(min_length=1)

    @field_validator("signal_text", "category", "outcome_class", mode="before")
    @classmethod
    def _strip_required_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class TrendPoint(StrictModel):
    week: date
    index: FiniteFloat = Field(ge=0, le=100)
    volume: FiniteFloat | None = Field(default=None, ge=0)
    is_partial: bool = False


class TrendsApiResponse(StrictModel):
    source: str = Field(min_length=1)
    keyword: str = Field(min_length=1)
    status: Literal["ok", "no_data", "unavailable"] = "ok"
    points: list[TrendPoint] = Field(default_factory=list)
    request_id: str | None = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("source", "keyword", mode="before")
    @classmethod
    def _normalize_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @model_validator(mode="after")
    def _ok_responses_have_points(self) -> "TrendsApiResponse":
        if self.status == "ok" and not self.points:
            raise ValueError("ok API responses must contain at least one point")
        return self


class WireTrendPoint(BaseModel):
    """One element of the raw Trends MCP response array (www.trendsmcp.ai/docs)."""

    # Tolerate additive API fields; the strict contract lives in TrendsApiResponse.
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    date: date
    value: FiniteFloat = Field(ge=0, le=100)
    volume: FiniteFloat | None = Field(default=None, ge=0)
    keyword: str = Field(min_length=1)
    # Some sources (amazon) name this field "datatype"; confirmed live 2026-07.
    source: str = Field(min_length=1, validation_alias=AliasChoices("source", "datatype"))


WIRE_ERROR_TO_STATUS: dict[str, Literal["no_data", "unavailable"]] = {
    # "not_found" per docs; "no_data" observed live (tiktok, 2026-07).
    "not_found": "no_data",
    "no_data": "no_data",
    "data_unavailable": "unavailable",
}
_WIRE_ERROR_KEYS = ("error", "code", "error_code")


def _normalize(value: str) -> str:
    return value.strip().lower()


def _status_from_wire_error(body: dict[str, object]) -> Literal["no_data", "unavailable"]:
    for key in _WIRE_ERROR_KEYS:
        code = body.get(key)
        if isinstance(code, str) and code in WIRE_ERROR_TO_STATUS:
            return WIRE_ERROR_TO_STATUS[code]
    raise ValueError(f"Unrecognized Trends MCP error body: {sorted(body)}")


def parse_wire_response(raw: bytes | str, *, source: str, keyword: str) -> TrendsApiResponse:
    """Convert a raw Trends MCP payload (point array or error object) to the internal model."""
    parsed = json.loads(raw)

    if isinstance(parsed, dict):
        return TrendsApiResponse(
            source=source,
            keyword=keyword,
            status=_status_from_wire_error(parsed),
            points=[],
        )

    if not isinstance(parsed, list):
        raise ValueError("Trends MCP payload must be a JSON array or error object")

    wire_points = [WireTrendPoint.model_validate(item) for item in parsed]
    for point in wire_points:
        if _normalize(point.source) != _normalize(source) or _normalize(
            point.keyword
        ) != _normalize(keyword):
            raise ValueError(
                "Trends MCP response source/keyword does not match the request"
            )

    points = [
        TrendPoint(week=point.date, index=point.value, volume=point.volume)
        for point in wire_points
    ]
    return TrendsApiResponse(
        source=source,
        keyword=keyword,
        status="ok" if points else "no_data",
        points=points,
    )


class KeywordRow(StrictModel):
    trend_id: int
    role: KeywordRole
    keyword: str = Field(min_length=1)
    approved: Literal["pending", "approved", "rejected"] = "pending"

    @field_validator("keyword", mode="before")
    @classmethod
    def _strip_keyword(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("keyword")
    @classmethod
    def _keyword_must_be_lowercase(cls, value: str) -> str:
        if value != value.lower():
            raise ValueError("keyword must be lowercase")
        return value


class CacheManifest(StrictModel):
    request_key: str = Field(min_length=1)
    source: str = Field(min_length=1)
    keyword: str = Field(min_length=1)
    cache_path: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    status_code: int = Field(ge=100, le=599)
    fetched_at: datetime


class PanelRow(StrictModel):
    """One weekly observation of a (keyword, source) series (normalized panel)."""

    keyword: str = Field(min_length=1)
    source: str = Field(min_length=1)
    week: date
    index: FiniteFloat = Field(ge=0, le=100)
    volume: FiniteFloat | None = Field(default=None, ge=0)
    is_imputed: bool = False


class TrendTermRow(StrictModel):
    """Many-to-many trend↔keyword mapping row (trend_terms.parquet)."""

    trend_id: int
    role: KeywordRole
    keyword: str = Field(min_length=1)


class StratificationRecord(StrictModel):
    """Per-trend stratification facts backing a split assignment."""

    trend_id: int
    year: int
    category_family: str = Field(min_length=1)
    outcome_bucket: str = Field(min_length=1)
    assignment: Literal["train", "holdout"]
    override: bool = False


class SplitManifest(StrictModel):
    train_trend_ids: list[int] = Field(min_length=1)
    holdout_trend_ids: list[int] = Field(min_length=1)
    stratification: list[str] = Field(default_factory=list)
    records: list[StratificationRecord] = Field(default_factory=list)
    seed: int | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _splits_are_disjoint(self) -> "SplitManifest":
        overlap = set(self.train_trend_ids).intersection(self.holdout_trend_ids)
        if overlap:
            raise ValueError(f"train and holdout trend IDs overlap: {sorted(overlap)}")
        return self


class ForecastOutput(StrictModel):
    week: date
    point: FiniteFloat
    lo90: FiniteFloat
    hi90: FiniteFloat

    @model_validator(mode="after")
    def _interval_is_ordered(self) -> "ForecastOutput":
        if self.lo90 > self.hi90:
            raise ValueError("lo90 must be <= hi90")
        return self
