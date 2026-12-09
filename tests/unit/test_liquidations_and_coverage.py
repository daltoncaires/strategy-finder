"""External liquidation archive and L2 depth coverage helpers."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from strategy_finder.etl.book_depth import depth_coverage
from strategy_finder.etl.liquidations import ParquetLiquidationSource


def _write_liquidations(root: Path, symbol: str, year: int, month: int) -> None:
    target = root / f"symbol={symbol}" / f"year={year:04d}" / f"month={month:02d}"
    target.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "timestamp_us": [1_000_000],
            "symbol": [symbol],
            "side": ["SELL"],
            "price": [100.0],
            "qty": [2.0],
        }
    ).write_parquet(target / "part-000.parquet")


def test_liquidation_source_reads_partition(tmp_path: Path) -> None:
    _write_liquidations(tmp_path, "BTCUSDT", 2024, 3)
    source = ParquetLiquidationSource(tmp_path)

    frame = source.load_liquidations("BTCUSDT", 2024, 3)

    assert frame is not None
    assert frame.height == 1
    assert frame["side"][0] == "SELL"


def test_liquidation_source_returns_none_when_missing(tmp_path: Path) -> None:
    source = ParquetLiquidationSource(tmp_path)

    assert source.load_liquidations("ETHUSDT", 2024, 3) is None


def test_liquidation_source_rejects_missing_columns(tmp_path: Path) -> None:
    target = tmp_path / "symbol=BTCUSDT" / "year=2024" / "month=03"
    target.mkdir(parents=True)
    pl.DataFrame({"timestamp_us": [1], "symbol": ["BTCUSDT"]}).write_parquet(
        target / "part-000.parquet"
    )

    with pytest.raises(ValueError, match="missing columns"):
        ParquetLiquidationSource(tmp_path).load_liquidations("BTCUSDT", 2024, 3)


def _write_book(root: Path, sources: list[str]) -> None:
    target = (
        root
        / "curated_pit"
        / "exchange=binance_usdm"
        / "dataset=book_ticker"
        / "symbol=BTCUSDT"
        / "year=2024"
        / "month=01"
    )
    target.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "timestamp_us": [1, 2, 3, 4],
            "symbol": ["BTCUSDT"] * 4,
            "best_bid": [100.0] * 4,
            "best_ask": [100.1] * 4,
            "depth_10bps_usdt": [1000.0] * 4,
            "depth_source": sources,
        }
    ).write_parquet(target / "part-000.parquet")


def test_depth_coverage_counts_l2_share(tmp_path: Path) -> None:
    _write_book(tmp_path, ["L2_10BPS", "L2_10BPS", "L1_PROXY", "L1_PROXY"])

    summary = depth_coverage(tmp_path)

    assert summary["rows"] == 4
    assert summary["l2_rows"] == 2
    assert summary["l1_rows"] == 2
    assert summary["l2_share"] == pytest.approx(0.5)


def test_depth_coverage_without_data_returns_zeros(tmp_path: Path) -> None:
    assert depth_coverage(tmp_path) == {"rows": 0, "l2_rows": 0, "l1_rows": 0, "l2_share": 0.0}
