"""Filesystem-backed adapters used by the CLI for manifests and compiled panels."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID as _UUID

import polars as pl


def _validate_campaign_id(campaign_id: str) -> str:
    # Campaign ids become cache filenames: accept UUIDs only, never raw
    # caller strings that could traverse out of the cache directory.
    try:
        return str(_UUID(str(campaign_id)))
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid campaign_id (expected UUID): {campaign_id!r}") from exc


class FileManifestStore:
    """Serves a campaign manifest from disk and caches compiled panels as Parquet."""

    def __init__(
        self,
        manifest_path: Path,
        cache_dir: Path,
        start_utc: datetime,
        end_utc: datetime,
    ) -> None:
        self._manifest_path = manifest_path
        self._cache_dir = cache_dir
        self._start = start_utc
        self._end = end_utc

    async def load_campaign_manifest_yaml(self, campaign_id: str) -> tuple[str, datetime, datetime]:
        return self._manifest_path.read_text(encoding="utf-8"), self._start, self._end

    async def save_compiled_panel_cache(self, campaign_id: str, lf: pl.LazyFrame) -> str:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        out = self._cache_dir / f"{_validate_campaign_id(campaign_id)}_compiled.parquet"
        lf.sink_parquet(out)
        return str(out)


class StaticManifestBuilder:
    """Returns a fixed manifest template with the campaign id substituted."""

    def __init__(self, template_path: Path) -> None:
        self._template_path = template_path

    async def build_manifest_yaml(self, ctx: object) -> str:
        template = self._template_path.read_text(encoding="utf-8")
        campaign_id = getattr(ctx, "campaign_id", "unknown")
        return template.replace("{{campaign_id}}", str(campaign_id))


class CachePanelLoader:
    """Loads the compiled PiT panel cached by Stage 06 for Stage 07."""

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir

    def load_aligned_panel(self, campaign_id: str, variant_index: int) -> pl.LazyFrame:
        path = self._cache_dir / f"{_validate_campaign_id(campaign_id)}_compiled.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Compiled panel cache not found: {path}")
        return pl.scan_parquet(path)


def utc_from_iso(value: str) -> datetime:
    """Parse an ISO-8601 timestamp, defaulting to UTC when no offset is present."""
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
