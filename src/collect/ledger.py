"""CSV-backed quota ledger for Trends MCP requests."""

from __future__ import annotations

import csv
from pathlib import Path

from src.collect.errors import QuotaExceededError
from src.schema import CacheManifest

LEDGER_FIELDS = [
    "request_key",
    "source",
    "keyword",
    "cache_path",
    "payload_sha256",
    "status_code",
    "fetched_at",
]


class QuotaLedger:
    """Persist one ledger row per logical API request that spends quota."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> list[CacheManifest]:
        if not self.path.exists():
            return []

        with self.path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            return [CacheManifest.model_validate(row) for row in reader]

    def spent_count(self) -> int:
        return len(self.read())

    def append(self, manifest: CacheManifest) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        should_write_header = not self.path.exists() or self.path.stat().st_size == 0

        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS)
            if should_write_header:
                writer.writeheader()
            writer.writerow(manifest.model_dump(mode="json"))

    def assert_can_spend(self, max_requests: int) -> None:
        spent = self.spent_count()
        if spent >= max_requests:
            raise QuotaExceededError(
                f"Quota limit reached: spent {spent} of {max_requests} requests"
            )
