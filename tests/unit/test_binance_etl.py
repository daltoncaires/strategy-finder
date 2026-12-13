"""Binance Vision ETL tests driven by an in-process httpx.MockTransport."""

from __future__ import annotations

import io
import zipfile
from datetime import date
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
    record = await _etl(tmp_path).ingest_monthly_klines(SYMBOL, YEAR, MONTH, is_mark_price=True)
    frame = pl.read_parquet(record.parquet_path)
    assert "mark_price" in frame.columns
    assert "close" not in frame.columns


async def test_funding_offsets_available_at(tmp_path: Path) -> None:
    record = await _etl(tmp_path).ingest_monthly_funding(SYMBOL, YEAR, MONTH)
    frame = pl.read_parquet(record.parquet_path)
    assert frame["available_at_us"][0] - frame["timestamp_us"][0] == 100_000
    assert frame["funding_interval_hours"].dtype == pl.Int8


async def test_daily_metrics_propagates_non_404_errors(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # Monthly archive is absent (404 -> daily fallback); daily archives 500.
        if "/daily/metrics/" in str(request.url):
            return httpx.Response(500, text="boom")
        return httpx.Response(404)

    etl = BinanceUsdmVisionETL(tmp_path, http_transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await etl.ingest_monthly_metrics(SYMBOL, YEAR, MONTH)
    assert exc_info.value.response.status_code == 500


async def test_daily_metrics_fallback_ingests_daily_archives(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/daily/metrics/" in str(request.url):
            return httpx.Response(200, content=_zip_csv("metrics.csv", METRICS_CSV))
        return httpx.Response(404)

    etl = BinanceUsdmVisionETL(tmp_path, http_transport=httpx.MockTransport(handler))
    record = await etl.ingest_monthly_metrics(SYMBOL, YEAR, MONTH)
    assert record.dataset == "metrics"
    assert record.row_count > 0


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

    etl = BinanceUsdmVisionETL(tmp_path, http_transport=httpx.MockTransport(bad_handler))
    with pytest.raises(RuntimeError, match="has no CSV"):
        await etl.ingest_monthly_klines(SYMBOL, YEAR, MONTH)


async def test_http_error_propagates(tmp_path: Path) -> None:
    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    etl = BinanceUsdmVisionETL(tmp_path, http_transport=httpx.MockTransport(error_handler))
    with pytest.raises(httpx.HTTPStatusError):
        await etl.ingest_monthly_funding(SYMBOL, YEAR, MONTH)


def _missing_handler(*missing: str):
    """Serve every archive except the requested datasets, which return 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if any(f"/{name}/" in url for name in missing):
            return httpx.Response(404)
        return _handler(request)

    return handler


async def test_ingest_month_skips_optional_datasets_absent_from_vision(
    tmp_path: Path,
) -> None:
    # Binance Vision never publishes monthly ``metrics``; index and funding can
    # also be absent for some symbol-months. Those 404s must not abort the month.
    transport = httpx.MockTransport(_missing_handler("metrics", "indexPriceKlines", "fundingRate"))
    etl = BinanceUsdmVisionETL(tmp_path, http_transport=transport)

    records = await etl.ingest_month(SYMBOL, YEAR, MONTH)

    assert [record.dataset for record in records] == [
        "klines_1m",
        "mark_index_1m",
        "book_ticker",
    ]
    for dataset in ("index_1m", "funding", "metrics"):
        assert not (
            tmp_path
            / "curated_pit"
            / "exchange=binance_usdm"
            / f"dataset={dataset}"
            / f"symbol={SYMBOL}"
            / f"year={YEAR:04d}"
            / f"month={MONTH:02d}"
        ).exists()


async def test_optional_dataset_reraises_non_404(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/metrics/" in str(request.url):
            return httpx.Response(503)
        return _handler(request)

    etl = BinanceUsdmVisionETL(tmp_path, http_transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError) as excinfo:
        await etl.ingest_month(SYMBOL, YEAR, MONTH)
    assert excinfo.value.response.status_code == 503


async def test_required_dataset_404_is_not_swallowed(tmp_path: Path) -> None:
    transport = httpx.MockTransport(_missing_handler("klines"))
    etl = BinanceUsdmVisionETL(tmp_path, http_transport=transport)
    with pytest.raises(httpx.HTTPStatusError):
        await etl.ingest_month(SYMBOL, YEAR, MONTH)


class _StubLiquidationSource:
    def __init__(self, frame: pl.DataFrame | None) -> None:
        self._frame = frame
        self.calls: list[tuple[str, int, int]] = []

    def load_liquidations(self, symbol: str, year: int, month: int) -> pl.DataFrame | None:
        self.calls.append((symbol, year, month))
        return self._frame


async def test_liquidations_are_ingested_from_external_source(tmp_path: Path) -> None:
    source = _StubLiquidationSource(
        pl.DataFrame(
            {
                "timestamp_us": [1699999999000000, 1700000001000000],
                "side": ["buy", "SELL"],
                "price": [100.0, 101.0],
                "qty": [2.0, 3.0],
            }
        )
    )
    etl = _etl(tmp_path, liquidation_source=source)

    record = await etl.ingest_monthly_liquidations(SYMBOL, YEAR, MONTH)

    assert record is not None
    frame = pl.read_parquet(record.parquet_path)
    assert frame["side"].to_list() == ["BUY", "SELL"]
    assert frame["notional_usdt"].to_list() == pytest.approx([200.0, 303.0])
    assert frame["available_at_us"][0] - frame["timestamp_us"][0] == 50_000
    assert source.calls == [(SYMBOL, YEAR, MONTH)]


async def test_liquidations_are_skipped_without_source_or_rows(tmp_path: Path) -> None:
    assert await _etl(tmp_path).ingest_monthly_liquidations(SYMBOL, YEAR, MONTH) is None

    empty = _etl(tmp_path, liquidation_source=_StubLiquidationSource(pl.DataFrame()))
    assert await empty.ingest_monthly_liquidations(SYMBOL, YEAR, MONTH) is None

    missing = _etl(tmp_path, liquidation_source=_StubLiquidationSource(None))
    assert await missing.ingest_monthly_liquidations(SYMBOL, YEAR, MONTH) is None


async def test_ingest_month_appends_liquidations_partition(tmp_path: Path) -> None:
    source = _StubLiquidationSource(
        pl.DataFrame(
            {
                "timestamp_us": [1699999999000000],
                "side": ["BUY"],
                "price": [100.0],
                "qty": [1.0],
            }
        )
    )
    records = await _etl(tmp_path, liquidation_source=source).ingest_month(SYMBOL, YEAR, MONTH)
    assert records[-1].dataset == "liquidations"


def _exchange_info_handler(request: httpx.Request) -> httpx.Response:
    if "/fapi/v1/exchangeInfo" in str(request.url):
        return httpx.Response(
            200,
            json={
                "symbols": [
                    {
                        "symbol": "BTCUSDT",
                        "onboardDate": 1_600_000_000_000,
                        "status": "TRADING",
                        "contractType": "PERPETUAL",
                        "quoteAsset": "USDT",
                    }
                ]
            },
        )
    return httpx.Response(404)


async def test_ingest_exchange_info_writes_snapshot(tmp_path: Path) -> None:
    etl = BinanceUsdmVisionETL(tmp_path, http_transport=httpx.MockTransport(_exchange_info_handler))
    summary = await etl.ingest_exchange_info(as_of=date(2026, 12, 8))

    assert summary["row_count"] == 1
    assert summary["snapshot_date"] == "2026-12-08"
    target = (
        tmp_path
        / "curated_pit"
        / "exchange=binance_usdm"
        / "dataset=exchange_info"
        / "snapshot_date=2026-12-08"
        / "exchange_info.parquet"
    )
    frame = pl.read_parquet(target)
    assert frame["symbol"].to_list() == ["BTCUSDT"]
    assert frame["onboard_date_us"].to_list() == [1_600_000_000_000_000]


async def test_ingest_exchange_info_persists_contract_filters(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "symbols": [
                    {
                        "symbol": "BTCUSDT",
                        "onboardDate": 1_600_000_000_000,
                        "status": "TRADING",
                        "contractType": "PERPETUAL",
                        "quoteAsset": "USDT",
                        "filters": [
                            {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                            {"filterType": "LOT_SIZE", "stepSize": "0.001"},
                            {"filterType": "PRICE_FILTER", "tickSize": "0.10"},
                        ],
                    }
                ]
            },
        )

    etl = BinanceUsdmVisionETL(tmp_path, http_transport=httpx.MockTransport(handler))
    await etl.ingest_exchange_info(as_of=date(2026, 12, 8))

    target = (
        tmp_path
        / "curated_pit"
        / "exchange=binance_usdm"
        / "dataset=exchange_info"
        / "snapshot_date=2026-12-08"
        / "exchange_info.parquet"
    )
    frame = pl.read_parquet(target)
    assert frame["min_notional_usdt"].to_list() == [5.0]
    assert frame["step_size"].to_list() == [0.001]
    assert frame["tick_size"].to_list() == [0.1]


async def test_ingest_exchange_info_without_symbols_raises(tmp_path: Path) -> None:
    etl = BinanceUsdmVisionETL(
        tmp_path,
        http_transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"symbols": []})
        ),
    )
    with pytest.raises(RuntimeError, match="no symbols"):
        await etl.ingest_exchange_info()
