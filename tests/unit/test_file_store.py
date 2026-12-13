"""Tests for the filesystem-backed manifest/panel adapters used by the CLI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import polars as pl
import pytest

from strategy_finder.orchestration.file_store import (
    CachePanelLoader,
    FileManifestStore,
    StaticManifestBuilder,
    _validate_campaign_id,
    utc_from_iso,
)


async def test_manifest_store_reads_yaml_and_window(tmp_path: Path) -> None:
    manifest = tmp_path / "campaign.yaml"
    manifest.write_text("metadata:\n  artifact_id: art_1\n", encoding="utf-8")
    start = datetime(2026, 1, 1, tzinfo=UTC)
    end = datetime(2026, 6, 30, tzinfo=UTC)

    store = FileManifestStore(
        manifest_path=manifest,
        cache_dir=tmp_path / "cache",
        start_utc=start,
        end_utc=end,
    )

    text, got_start, got_end = await store.load_campaign_manifest_yaml("cid")
    assert "artifact_id: art_1" in text
    assert got_start == start and got_end == end


def test_validate_campaign_id_rejects_traversal_and_roundtrips_uuid() -> None:
    campaign_id = uuid4()
    assert _validate_campaign_id(str(campaign_id)) == str(campaign_id)
    with pytest.raises(ValueError, match="Invalid campaign_id"):
        _validate_campaign_id("../escape")
    with pytest.raises(ValueError, match="Invalid campaign_id"):
        _validate_campaign_id("not-a-uuid")


async def test_manifest_store_persists_compiled_panel(tmp_path: Path) -> None:
    store = FileManifestStore(
        manifest_path=tmp_path / "campaign.yaml",
        cache_dir=tmp_path / "cache",
        start_utc=datetime(2026, 1, 1, tzinfo=UTC),
        end_utc=datetime(2026, 2, 1, tzinfo=UTC),
    )
    frame = pl.DataFrame({"timestamp_us": [2, 1], "symbol": ["BTCUSDT", "BTCUSDT"]})

    path = await store.save_compiled_panel_cache(
        "12345678-1234-5678-1234-567812345678", frame.lazy()
    )

    written = Path(path)
    assert written.exists()
    assert written.name == "12345678-1234-5678-1234-567812345678_compiled.parquet"
    assert written.read_bytes()


@dataclass
class _Ctx:
    campaign_id: str


async def test_static_manifest_builder_substitutes_campaign_id(tmp_path: Path) -> None:
    template = tmp_path / "template.yaml"
    template.write_text("campaign: {{campaign_id}}\n", encoding="utf-8")
    builder = StaticManifestBuilder(template)

    rendered = await builder.build_manifest_yaml(_Ctx(campaign_id="abc-123"))
    assert rendered == "campaign: abc-123\n"


async def test_static_manifest_builder_defaults_to_unknown(tmp_path: Path) -> None:
    template = tmp_path / "template.yaml"
    template.write_text("campaign: {{campaign_id}}\n", encoding="utf-8")
    builder = StaticManifestBuilder(template)

    assert await builder.build_manifest_yaml(object()) == "campaign: unknown\n"


def test_cache_panel_loader_reads_parquet(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    frame = pl.DataFrame({"timestamp_us": [1, 2], "net_return": [0.1, 0.2]})
    frame.write_parquet(cache_dir / "12345678-1234-5678-1234-567812345678_compiled.parquet")

    loader = CachePanelLoader(cache_dir)
    loaded = loader.load_aligned_panel(
        "12345678-1234-5678-1234-567812345678", variant_index=0
    ).collect()
    assert loaded.equals(frame)


def test_cache_panel_loader_missing_file_raises(tmp_path: Path) -> None:
    loader = CachePanelLoader(tmp_path)
    with pytest.raises(FileNotFoundError):
        loader.load_aligned_panel("12345678-1234-5678-1234-567812345678", variant_index=0)


def test_utc_from_iso_accepts_zulu_suffix() -> None:
    parsed = utc_from_iso("2026-01-01T00:00:00Z")
    assert parsed == datetime(2026, 1, 1, tzinfo=UTC)


def test_utc_from_iso_keeps_explicit_offset() -> None:
    parsed = utc_from_iso("2026-01-01T09:00:00-03:00")
    assert parsed.utcoffset() is not None
    assert parsed.astimezone(UTC) == datetime(2026, 1, 1, 12, tzinfo=UTC)


def test_utc_from_iso_defaults_naive_to_utc() -> None:
    parsed = utc_from_iso("2026-01-01T00:00:00")
    assert parsed == datetime(2026, 1, 1, tzinfo=UTC)
