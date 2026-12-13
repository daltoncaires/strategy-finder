"""Tests for L2 depth aggregation and the L1 fallback used by the ETL."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from strategy_finder.etl.book_depth import (
    ParquetL2DepthSource,
    aggregate_depth_10bps,
    compute_depth_10bps,
    enrich_book_ticker_depth,
)


def _levels(timestamp_us: int, *, scale: float = 1.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp_us": [timestamp_us] * 6,
            "symbol": ["BTCUSDT"] * 6,
            "side": ["BID", "BID", "BID", "ASK", "ASK", "ASK"],
            "price": [100.0, 99.95, 99.0, 100.05, 100.10, 101.0],
            "qty": [2.0 * scale, 3.0 * scale, 100.0, 1.0 * scale, 4.0 * scale, 100.0],
        }
    )


def test_compute_depth_10bps_excludes_levels_outside_band() -> None:
    bids = [(100.0, 2.0), (99.95, 3.0), (99.0, 100.0)]
    asks = [(100.05, 1.0), (100.10, 4.0), (101.0, 100.0)]
    expected = 100.0 * 2.0 + 99.95 * 3.0 + 100.05 * 1.0 + 100.10 * 4.0
    assert compute_depth_10bps(bids, asks) == pytest.approx(expected)


def test_aggregate_depth_10bps_matches_scalar_snapshot() -> None:
    aggregated = aggregate_depth_10bps(_levels(1))
    expected = compute_depth_10bps(
        [(100.0, 2.0), (99.95, 3.0), (99.0, 100.0)],
        [(100.05, 1.0), (100.10, 4.0), (101.0, 100.0)],
    )
    assert aggregated["depth_10bps_usdt"].to_list() == pytest.approx([expected])


def test_enrich_falls_back_to_l1_when_l2_is_missing() -> None:
    book = pl.DataFrame(
        {
            "timestamp_us": [100],
            "symbol": ["BTCUSDT"],
            "depth_10bps_usdt": [1_234.0],
        }
    )
    enriched = enrich_book_ticker_depth(book, None)
    assert enriched["depth_10bps_usdt"].to_list() == [1_234.0]
    assert enriched["depth_source"].to_list() == ["L1_PROXY"]


def test_enrich_uses_last_l2_snapshot_as_of_timestamp() -> None:
    book = pl.DataFrame(
        {
            "timestamp_us": [100, 200],
            "symbol": ["BTCUSDT", "BTCUSDT"],
            "depth_10bps_usdt": [1.0, 2.0],
        }
    )
    l2 = pl.concat([_levels(90), _levels(190, scale=2.0)])
    first = compute_depth_10bps(
        [(100.0, 2.0), (99.95, 3.0), (99.0, 100.0)],
        [(100.05, 1.0), (100.10, 4.0), (101.0, 100.0)],
    )
    second = compute_depth_10bps(
        [(100.0, 4.0), (99.95, 6.0), (99.0, 100.0)],
        [(100.05, 2.0), (100.10, 8.0), (101.0, 100.0)],
    )
    enriched = enrich_book_ticker_depth(book, l2).sort("timestamp_us")
    assert enriched["depth_10bps_usdt"].to_list() == pytest.approx([first, second])
    assert enriched["depth_source"].to_list() == ["L2_10BPS", "L2_10BPS"]


def test_parquet_l2_source_reads_hive_partition(tmp_path: Path) -> None:
    partition = tmp_path / "symbol=BTCUSDT" / "year=2026" / "month=12"
    partition.mkdir(parents=True)
    _levels(1).write_parquet(partition / "part-000.parquet")

    source = ParquetL2DepthSource(tmp_path)
    loaded = source.load_levels("BTCUSDT", 2026, 12)
    assert loaded is not None and loaded.height == 6
    assert source.load_levels("BTCUSDT", 2026, 11) is None


def test_compute_depth_returns_zero_without_valid_levels() -> None:
    assert compute_depth_10bps([], []) == 0.0
    assert compute_depth_10bps([(0.0, 1.0)], [(100.0, 0.0)]) == 0.0


def test_aggregate_depth_rejects_missing_columns_and_handles_empty() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        aggregate_depth_10bps(pl.DataFrame({"timestamp_us": [1]}))
    empty = pl.DataFrame(
        schema={
            "timestamp_us": pl.Int64,
            "symbol": pl.Utf8,
            "side": pl.Utf8,
            "price": pl.Float64,
            "qty": pl.Float64,
        }
    )
    assert aggregate_depth_10bps(empty).height == 0


def test_enrich_book_ticker_requires_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        enrich_book_ticker_depth(pl.DataFrame({"x": [1]}), None)


def test_enrich_falls_back_to_l1_when_computed_depth_is_empty() -> None:
    book = pl.DataFrame(
        {"timestamp_us": [1_000], "symbol": ["BTCUSDT"], "depth_10bps_usdt": [50.0]}
    )
    # Levels keyed by a null timestamp aggregate to no usable depth rows.
    levels = pl.DataFrame(
        {
            "timestamp_us": [None],
            "symbol": ["BTCUSDT"],
            "side": ["BID"],
            "price": [100.0],
            "qty": [1.0],
        },
        schema={
            "timestamp_us": pl.Int64,
            "symbol": pl.Utf8,
            "side": pl.Utf8,
            "price": pl.Float64,
            "qty": pl.Float64,
        },
    )
    enriched = enrich_book_ticker_depth(book, levels)
    assert enriched["depth_source"].to_list() == ["L1_PROXY"]
    assert enriched["depth_10bps_usdt"].to_list() == [50.0]
