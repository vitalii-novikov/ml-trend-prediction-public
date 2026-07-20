"""Cache-first HTTP client for Trends MCP collection.

`fetch_many` deliberately issues sequential single-source calls: prior
methodology logs (prev_LLM_analysis) showed multi-source batch requests are
unstable. The wire format follows www.trendsmcp.ai/docs and was confirmed by
the Stage 3 smoke test; the payload is isolated in `_build_request_payload`.

Quota accounting assumes a single collector process (Stage 3/4 collection is
sequential); the ledger check-then-append is not safe for parallel clients.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from pydantic import ValidationError
from requests import Response

from src.collect.errors import (
    InvalidResponseError,
    MissingApiKeyError,
    RateLimitHaltError,
    TrendsClientError,
)
from src.collect.ledger import QuotaLedger
from src.config import DEFAULT_MAX_REQUESTS, AppPaths, get_paths
from src.schema import CacheManifest, TrendsApiResponse, parse_wire_response

LOGGER = logging.getLogger(__name__)

API_URL = "https://api.trendsmcp.ai/api"
RETRYABLE_STATUS_MIN = 500
RETRYABLE_STATUS_MAX = 599
# 404 carries a parseable "not_found"/"data_unavailable" body, not a failure.
ACCEPTED_ERROR_STATUS = 404


def slugify(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9_]+", "_", value.strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    if not normalized:
        raise ValueError("Cannot slugify an empty value")
    return normalized


def request_key(source: str, keyword: str) -> str:
    return f"{slugify(source)}__{slugify(keyword)}"


def unwrap_envelope(raw_bytes: bytes) -> tuple[int | None, bytes]:
    """Unwrap the Lambda-proxy envelope observed in live responses.

    The live API wraps payloads as `{"statusCode": int, "body": str|json}`
    (not documented at www.trendsmcp.ai/docs; confirmed by the Stage 3 smoke
    test). The effective status can differ from the outer HTTP status, so
    callers must prefer the envelope's `statusCode` when present.
    """
    try:
        parsed = json.loads(raw_bytes)
    except ValueError:
        return None, raw_bytes

    if not (isinstance(parsed, dict) and "statusCode" in parsed and "body" in parsed):
        return None, raw_bytes

    status_code = parsed["statusCode"]
    body = parsed["body"]
    body_bytes = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
    return (status_code if isinstance(status_code, int) else None), body_bytes


class TrendsClient:
    """Cache-first REST client for the Trends MCP `get_trends` operation."""

    def __init__(
        self,
        *,
        paths: AppPaths | None = None,
        max_requests: int = DEFAULT_MAX_REQUESTS,
        api_key: str | None = None,
        api_url: str = API_URL,
        timeout_seconds: float = 30.0,
        retry_attempts: int = 3,
        backoff_seconds: float = 0.1,
        sleep: Callable[[float], None] = time.sleep,
        session: requests.Session | None = None,
        cache_dir: Path | None = None,
        force_refresh: bool = False,
        ephemeral: bool = False,
    ) -> None:
        load_dotenv()
        self.paths = paths or get_paths()
        self.max_requests = max_requests
        self.api_key = api_key if api_key is not None else os.getenv("TRENDS_API_KEY", "")
        self.api_url = api_url
        self.timeout_seconds = timeout_seconds
        self.retry_attempts = retry_attempts
        self.backoff_seconds = backoff_seconds
        self.sleep = sleep
        self.session = session or requests.Session()
        self.ledger = QuotaLedger(self.paths.quota_ledger_csv)
        self.ephemeral = ephemeral
        if self.ephemeral and cache_dir is None:
            # Session-only ad hoc queries (Stage 6 "build your own predict"
            # free-text path): never touch data/raw/ or data/raw/app/, and
            # never persist a ledger row — see fetch()/_record_spent_request.
            cache_dir = Path(tempfile.mkdtemp(prefix="trends_ephemeral_"))
        self.cache_dir = cache_dir or self.paths.raw_data_dir
        self.force_refresh = force_refresh
        if self.force_refresh and self.cache_dir == self.paths.raw_data_dir:
            raise ValueError(
                "force_refresh requires an isolated cache_dir distinct from the "
                "default data/raw/ directory, which panel.parquet depends on"
            )
        self._halted = False

    def fetch(self, source: str, keyword: str) -> TrendsApiResponse:
        """Fetch one (source, keyword) pair with cache-first semantics."""
        if self._halted:
            raise RateLimitHaltError("Client is halted after a previous HTTP 429")

        cache_path = self._cache_path(source, keyword)
        if cache_path.exists() and not self.force_refresh:
            LOGGER.debug("Trends cache hit for %s/%s", source, keyword)
            return self._read_cache(cache_path, source=source, keyword=keyword)

        self.ledger.assert_can_spend(self.max_requests)
        self._assert_api_key_present()

        response = self._post_with_retries(source=source, keyword=keyword)
        raw_bytes = response.content
        self._record_spent_request(
            source=source,
            keyword=keyword,
            cache_path=cache_path,
            payload_bytes=raw_bytes,
            status_code=response.status_code,
        )

        envelope_status, _ = unwrap_envelope(raw_bytes)
        effective_status = (
            envelope_status if envelope_status is not None else response.status_code
        )

        if effective_status == 429:
            self._halted = True
            raise RateLimitHaltError("Trends MCP returned HTTP 429; client halted")

        is_accepted = (
            200 <= effective_status < 300
            or effective_status == ACCEPTED_ERROR_STATUS
        )
        if not is_accepted:
            raise TrendsClientError(
                f"Trends MCP request failed with status {effective_status}"
            )

        payload = self._validate_response_bytes(raw_bytes, source=source, keyword=keyword)
        # "unavailable" is a transient pipeline state: never cache it, so a
        # later run can retry the pair instead of freezing the failure.
        if payload.status in ("ok", "no_data"):
            self._write_cache(cache_path, raw_bytes, overwrite=self.force_refresh)
        return payload

    def fetch_many(
        self,
        sources: Iterable[str],
        keyword: str,
    ) -> dict[str, TrendsApiResponse]:
        """Fetch multiple sources sequentially (multi-source batches are unstable)."""
        return {source: self.fetch(source, keyword) for source in sources}

    def has_cached(self, source: str, keyword: str) -> bool:
        """Whether fetch() would serve this pair from the immutable cache."""
        return self._cache_path(source, keyword).exists()

    def _build_request_payload(self, source: str, keyword: str) -> dict[str, str]:
        # Wire format per www.trendsmcp.ai/docs; "weekly" returns ~5y of history.
        return {
            "source": source,
            "keyword": keyword,
            "data_mode": "weekly",
        }

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _assert_api_key_present(self) -> None:
        if not self.api_key:
            raise MissingApiKeyError(
                "TRENDS_API_KEY is required before issuing Trends MCP requests"
            )

    def _post_with_retries(self, *, source: str, keyword: str) -> Response:
        attempts = max(1, self.retry_attempts)

        for attempt in range(1, attempts + 1):
            try:
                response = self.session.post(
                    self.api_url,
                    json=self._build_request_payload(source, keyword),
                    headers=self._headers(),
                    timeout=self.timeout_seconds,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == attempts:
                    raise TrendsClientError(
                        "Trends MCP request failed after retries"
                    ) from exc
                self._sleep_before_retry(attempt)
                continue

            is_retryable = RETRYABLE_STATUS_MIN <= response.status_code <= RETRYABLE_STATUS_MAX
            if is_retryable and attempt < attempts:
                self._sleep_before_retry(attempt)
                continue
            return response

        raise TrendsClientError("Trends MCP request failed after retries")

    def _sleep_before_retry(self, attempt: int) -> None:
        self.sleep(self.backoff_seconds * (2 ** (attempt - 1)))

    def _cache_path(self, source: str, keyword: str) -> Path:
        return self.cache_dir / f"{request_key(source, keyword)}.json"

    def _read_cache(self, path: Path, *, source: str, keyword: str) -> TrendsApiResponse:
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise TrendsClientError(f"Unable to read cache file {path}") from exc
        return self._validate_response_bytes(raw_bytes, source=source, keyword=keyword)

    def _validate_response_bytes(
        self,
        raw_bytes: bytes,
        *,
        source: str,
        keyword: str,
    ) -> TrendsApiResponse:
        _, body_bytes = unwrap_envelope(raw_bytes)
        try:
            return parse_wire_response(body_bytes, source=source, keyword=keyword)
        except (ValidationError, ValueError) as exc:
            raise InvalidResponseError(
                "Trends MCP response failed schema validation"
            ) from exc

    def _record_spent_request(
        self,
        *,
        source: str,
        keyword: str,
        cache_path: Path,
        payload_bytes: bytes,
        status_code: int,
    ) -> None:
        if self.ephemeral:
            # Still gated by assert_can_spend() against the persisted count
            # (the global budget cap always applies), just never written —
            # an ad hoc UI query shouldn't pollute the collection audit trail.
            return
        manifest = CacheManifest(
            request_key=request_key(source, keyword),
            source=source,
            keyword=keyword,
            cache_path=str(cache_path),
            payload_sha256=hashlib.sha256(payload_bytes).hexdigest(),
            status_code=status_code,
            fetched_at=datetime.now(timezone.utc),
        )
        self.ledger.append(manifest)

    def _write_cache(self, path: Path, raw_bytes: bytes, *, overwrite: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not overwrite:
            LOGGER.warning("Cache file already exists; preserving %s", path)
            return

        fd, temp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            if overwrite:
                # force_refresh mode: isolated cache_dir, atomic replace is safe.
                os.replace(temp_path, path)
            else:
                try:
                    # Hard link keeps write-once atomic even under concurrent writers.
                    os.link(temp_path, path)
                except FileExistsError:
                    LOGGER.warning("Cache file already exists; preserving %s", path)
        finally:
            temp_path.unlink(missing_ok=True)
