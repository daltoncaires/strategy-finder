"""Binance Vision ETL tests driven by an in-process httpx.MockTransport."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import polars as pl
import pytest

from strategy_finder.etl.binance_usdm_etl import BinanceUsdmVisionETL

SYMBOL = "BTCUSDT"
YEAR = 2026
MONTH = 1

KLINES_CSV = (
    "1700000000000,1.0,2.0,0.5,1.5,100.0,1700000059999,150.0,10,50.0,75.0,0\n"
    "1700000060000,1.5,2.5,1.0,2.0,120.0,1700000119999,180.0,12,60.0,90.0,0\n"
)
FUNDING_CSV = "1700000000000,8,0.0001\n1700028800000,8,0.0002\n"
BOOK_CSV = "1,100.0,2.0,100.1,3.0,1700000000000,1700000000100\n"
METRICS_CSV = (
    "create_time,sum_open_interest,sum_open_interest_value\n"
    "1700000000000,1000.0,100000000.0\n"
    "1700000060000,1100.0,110000000.0\n"
)


def _zip_csv(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text)
    return buffer.getvalue()


def _handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "/markPriceKlines/" in url:
        return httpx.Response(200, content=_zip_csv("mark.csv", KLINES_CSV))
    if "/indexPriceKlines/" in url:
        return httpx.Response(200, content=_zip_csv("index.csv", KLINES_CSV))
    if "/klines/" in url:
        return httpx.Response(200, content=_zip_csv("klines.csv", KLINES_CSV))
    if "/fundingRate/" in url:
        return httpx.Response(200, content=_zip_csv("funding.csv", FUNDING_CSV))
    if "/bookTicker/" in url:
        return httpx.Response(200, content=_zip_csv("book.csv", BOOK_CSV))
    if "/metrics/" in url:
        return httpx.Response(200, content=_zip_csv("metrics.csv", METRICS_CSV))
    return httpx.Response(404)


def _etl(tmp_path: Path, **kwargs: object) -> BinanceUsdmVisionETL:
    transport = httpx.MockTransport(_handler)
    return BinanceUsdmVisionETL(tmp_path, http_transport=transport, **kwargs)


async def test_ingest_month_writes_all_partitions(tmp_path: Path) -> None:
    records = await _etl(tmp_path).ingest_month(SYMBOL, YEAR, MONTH)

    datasets = [record.dataset for record in records]
    assert datasets == [
        "klines_1m",
        "mark_index_1m",
        "index_1m",
        "funding",
        "book_ticker",
        "metrics",
    ]
    for record in records:
        assert Path(record.parquet_path).exists()
        assert record.row_count > 0
        assert len(record.sha256) == 64

    book = pl.read_parquet(
        tmp_path
        / "curated_pit"
        / "exchange=binance_usdm"
        / "dataset=book_ticker"
        / f"symbol={SYMBOL}"
        / f"year={YEAR:04d}"
        / f"month={MONTH:02d}"
        / "part-000.parquet"
    )
    assert book["depth_source"].unique().to_list() == ["L1_PROXY"]
    assert book["depth_10bps_usdt"].to_list() == pytest.approx([100.0 * 2.0 + 100.1 * 3.0])


async def test_klines_normalization_uses_close_time(tmp_path: Path) -> None:
    record = await _etl(tmp_path).ingest_monthly_klines(SYMBOL, YEAR, MONTH)
    frame = pl.read_parquet(record.parquet_path)
    assert frame.columns == [
        "timestamp_us",
        "available_at_us",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trade_count",
    ]
    assert frame["timestamp_us"].to_list() == [1700000059999000, 1700000119999000]
    assert frame["available_at_us"].to_list() == [1700000060049000, 1700000120049000]


async def test_mark_price_klines_use_mark_columns(tmp_path: Path) -> None:
    record = await _etl(tmp_path).ingest_monthly_klines(
        SYMBOL, YEAR, MONTH, is_mark_price=True
    )
    frame = pl.read_parquet(record.parquet_path)
    assert "mark_price" in frame.columns
    assert "close" not in frame.columns


async def test_funding_offsets_available_at(tmp_path: Path) -> None:
    record = await _etl(tmp_path).ingest_monthly_funding(SYMBOL, YEAR, MONTH)
    frame = pl.read_parquet(record.parquet_path)
    assert frame["available_at_us"][0] - frame["timestamp_us"][0] == 100_000
    assert frame["funding_interval_hours"].dtype == pl.Int8


async def test_metrics_picks_open_interest_value(tmp_path: Path) -> None:
    record = await _etl(tmp_path).ingest_monthly_metrics(SYMBOL, YEAR, MONTH)
    frame = pl.read_parquet(record.parquet_path)
    assert frame["open_interest_usdt"].to_list() == [100000000.0, 110000000.0]
    assert frame["available_at_us"][0] - frame["timestamp_us"][0] == 2_000_000


class _StubL2Source:
    def __init__(self, levels: pl.DataFrame) -> None:
        self._levels = levels

    def load_levels(self, symbol: str, year: int, month: int) -> pl.DataFrame:
        return self._levels


async def test_book_ticker_uses_l2_depth_when_available(tmp_path: Path) -> None:
    levels = pl.DataFrame(
        {
            "timestamp_us": [1699999999999000] * 4,
            "symbol": [SYMBOL] * 4,
            "side": ["BID", "BID", "ASK", "ASK"],
            "price": [100.0, 99.0, 100.1, 101.0],
            "qty": [5.0, 100.0, 4.0, 100.0],
        }
    )
    etl = _etl(tmp_path, l2_depth_source=_StubL2Source(levels))

    record = await etl.ingest_monthly_book_ticker(SYMBOL, YEAR, MONTH)
    frame = pl.read_parquet(record.parquet_path)

    assert frame["depth_source"].unique().to_list() == ["L2_10BPS"]
    expected = 100.0 * 5.0 + 100.1 * 4.0
    assert frame["depth_10bps_usdt"].to_list() == pytest.approx([expected])


async def test_zip_without_csv_raises(tmp_path: Path) -> None:
    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_zip_csv("readme.txt", "no data"))

    etl = BinanceUsdmVisionETL(
        tmp_path, http_transport=httpx.MockTransport(bad_handler)
    )
    with pytest.raises(RuntimeError, match="has no CSV"):
        await etl.ingest_monthly_klines(SYMBOL, YEAR, MONTH)


async def test_http_error_propagates(tmp_path: Path) -> None:
    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    etl = BinanceUsdmVisionETL(
        tmp_path, http_transport=httpx.MockTransport(error_handler)
    )
    with pytest.raises(httpx.HTTPStatusError):
        await etl.ingest_monthly_funding(SYMBOL, YEAR, MONTH)
