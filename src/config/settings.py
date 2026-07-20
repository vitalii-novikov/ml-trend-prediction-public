"""Repo-root anchored settings and runtime paths."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Exact wire spellings per www.trendsmcp.ai/docs (spaces, lowercase).
DEFAULT_SOURCES: tuple[str, ...] = (
    "google search",
    "amazon",
    "google shopping",
    "youtube",
    "tiktok",
)

# Stage 3 pilot decision (2026-07-04): coverage google search 100%, google
# shopping 96%, youtube 96%; amazon 60% (monthly granularity), tiktok 0%.
MAIN_SOURCES: tuple[str, ...] = (
    "google search",
    "google shopping",
    "youtube",
)

PILOT_REQUEST_BUDGET = 125
TOTAL_REQUEST_BUDGET = 710
DEFAULT_MAX_REQUESTS = TOTAL_REQUEST_BUDGET


@dataclass(frozen=True)
class AppPaths:
    """Filesystem locations used by the pipeline."""

    project_root: Path = PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def app_raw_data_dir(self) -> Path:
        """Isolated cache namespace for new/refresh app fetches.

        Never overlaps with raw_data_dir: panel.parquet is anti-leak audited
        against that directory's contents and must never be mutated by live
        app-triggered fetches.
        """
        return self.raw_data_dir / "app"

    @property
    def new_trends_csv(self) -> Path:
        return self.data_dir / "new_trends.csv"

    @property
    def new_trends_terms_csv(self) -> Path:
        return self.data_dir / "new_trends_terms.csv"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def eval_dir(self) -> Path:
        return self.processed_data_dir / "eval"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def keywords_csv(self) -> Path:
        return self.data_dir / "keywords.csv"

    @property
    def quota_ledger_csv(self) -> Path:
        return self.data_dir / "quota_ledger.csv"

    @property
    def trends_csv(self) -> Path:
        return self.project_root / "Legacy_Trends_sample2021.csv"

    def ensure_runtime_dirs(self) -> None:
        for path in (self.raw_data_dir, self.processed_data_dir, self.models_dir):
            path.mkdir(parents=True, exist_ok=True)


def get_paths(project_root: Path | None = None) -> AppPaths:
    return AppPaths(project_root=project_root or PROJECT_ROOT)
