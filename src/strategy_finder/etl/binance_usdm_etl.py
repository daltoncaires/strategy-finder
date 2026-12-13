"""Point-in-Time ETL for Binance USD-M Futures from data.binance.vision."""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import structlog

from strategy_finder.etl.book_depth import L2DepthSource, enrich_book_ticker_depth
from strategy_finder.etl.lakehouse_writer import AtomicParquetWriter
from strategy_finder.etl.liquidations import LiquidationSource

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class PartitionManifestRecord:
    """Lineage record for one ingested Parquet partition."""

    dataset: str
    symbol: str
    year: int
    month: int
    parquet_path: str
    sha256: str
    row_count: int


class BinanceUsdmVisionETL:
    """Downloads Binance Vision monthly archives and writes PiT Parquet partitions."""

    BASE_VISION_URL = "https://data.binance.vision/data/futures/um/monthly"
    BASE_FAPI_URL = "https://fapi.binance.com"

    def __init__(
        self,
        lakehouse_root: Path,
        http_timeout_sec: float = 60.0,
        l2_depth_source: L2DepthSource | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
        liquidation_source: LiquidationSource | None = None,
    ) -> None:
        self.root = lakehouse_root / "curated_pit" / "exchange=binance_usdm"
        self._timeout = http_timeout_sec
        self._l2_depth_source = l2_depth_source
        self._transport = http_transport
        self._liquidation_source = liquidation_source

    def _partition_path(self, dataset: str, symbol: str, year: int, month: int) -> Path:
        return (
            self.root
            / f"dataset={dataset}"
            / f"symbol={symbol}"
            / f"year={year:04d}"
            / f"month={month:02d}"
            / "part-000.parquet"
        )

    async def ingest_month(
        self, symbol: str, year: int, month: int
    ) -> list[PartitionManifestRecord]:
        """Ingest every dataset required by the PiT panel for one symbol-month."""
        records = [
            await self.ingest_monthly_klines(symbol, year, month, is_mark_price=False),
            await self.ingest_monthly_klines(symbol, year, month, is_mark_price=True),
            await self._optional_dataset(
                self.ingest_monthly_index_klines(symbol, year, month),
                "index_1m",
                symbol,
                year,
                month,
            ),
            await self._optional_dataset(
                self.ingest_monthly_funding(symbol, year, month),
                "funding",
                symbol,
                year,
                month,
            ),
            await self.ingest_monthly_book_ticker(symbol, year, month),
            await self._optional_dataset(
                self.ingest_monthly_metrics(symbol, year, month),
                "metrics",
                symbol,
                year,
                month,
            ),
        ]
        typed_records: list[PartitionManifestRecord] = [
            record for record in records if record is not None
        ]
        liquidations = await self.ingest_monthly_liquidations(symbol, year, month)
        if liquidations is not None:
            typed_records.append(liquidations)
        return typed_records

    async def _optional_dataset(
        self,
        awaitable: Any,
        dataset: str,
        symbol: str,
        year: int,
        month: int,
    ) -> PartitionManifestRecord | None:
        """Skip archives the exchange never published (HTTP 404) for this period."""
        try:
            result: PartitionManifestRecord | None = await awaitable
            return result
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                logger.warning(
                    "optional_dataset_missing",
                    dataset=dataset,
                    symbol=symbol,
                    period=f"{year:04d}-{month:02d}",
                )
                return None
            raise

    async def ingest_monthly_klines(
        self,
        symbol: str,
        year: int,
        month: int,
        is_mark_price: bool = False,
    ) -> PartitionManifestRecord:
        ym = f"{year:04d}-{month:02d}"
        folder = "markPriceKlines" if is_mark_price else "klines"
        dataset = "mark_index_1m" if is_mark_price else "klines_1m"
        url = f"{self.BASE_VISION_URL}/{folder}/{symbol}/1m/{symbol}-1m-{ym}.zip"

        columns = [
            "open_time_ms",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time_ms",
            "quote_volume",
            "trade_count",
            "taker_buy_base_vol",
            "taker_buy_quote_vol",
            "ignore",
        ]
        async with self._extracted_csv(url) as csv_path:
            df = pl.read_csv(
                csv_path,
                has_header=self._has_header(csv_path, "open_time"),
                new_columns=columns,
                schema_overrides={
                    "open_time_ms": pl.Int64,
                    "close_time_ms": pl.Int64,
                    "open": pl.Float64,
                    "high": pl.Float64,
                    "low": pl.Float64,
                    "close": pl.Float64,
                    "volume": pl.Float64,
                    "quote_volume": pl.Float64,
                    "trade_count": pl.Int64,
                },
            )

        if is_mark_price:
            normalized = df.select(
                (pl.col("close_time_ms") * 1_000).alias("timestamp_us"),
                (pl.col("close_time_ms") * 1_000 + 50_000).alias("available_at_us"),
                pl.lit(symbol).alias("symbol"),
                pl.col("close").alias("mark_price"),
                pl.col("high").alias("mark_high"),
                pl.col("low").alias("mark_low"),
            )
        else:
            normalized = df.select(
                (pl.col("close_time_ms") * 1_000).alias("timestamp_us"),
                (pl.col("close_time_ms") * 1_000 + 50_000).alias("available_at_us"),
                pl.lit(symbol).alias("symbol"),
                pl.col("open"),
                pl.col("high"),
                pl.col("low"),
                pl.col("close"),
                pl.col("volume"),
                pl.col("quote_volume"),
                pl.col("trade_count").cast(pl.Int32),
            )

        return self._persist(normalized, dataset, symbol, year, month)

    async def ingest_monthly_index_klines(
        self, symbol: str, year: int, month: int
    ) -> PartitionManifestRecord:
        """Ingest index-price klines (basis = mark / index - 1)."""
        ym = f"{year:04d}-{month:02d}"
        url = f"{self.BASE_VISION_URL}/indexPriceKlines/{symbol}/1m/{symbol}-1m-{ym}.zip"
        async with self._extracted_csv(url) as csv_path:
            df = pl.read_csv(
                csv_path,
                has_header=self._has_header(csv_path, "open_time"),
                new_columns=[
                    "open_time_ms",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "close_time_ms",
                    "quote_volume",
                    "trade_count",
                    "taker_buy_base_vol",
                    "taker_buy_quote_vol",
                    "ignore",
                ],
                schema_overrides={
                    "open_time_ms": pl.Int64,
                    "close_time_ms": pl.Int64,
                    "open": pl.Float64,
                    "high": pl.Float64,
                    "low": pl.Float64,
                    "close": pl.Float64,
                },
            )
        normalized = df.select(
            (pl.col("close_time_ms") * 1_000).alias("timestamp_us"),
            (pl.col("close_time_ms") * 1_000 + 50_000).alias("available_at_us"),
            pl.lit(symbol).alias("symbol"),
            pl.col("close").alias("index_price"),
            pl.col("high").alias("index_high"),
            pl.col("low").alias("index_low"),
        )
        return self._persist(normalized, "index_1m", symbol, year, month)

    async def ingest_monthly_funding(
        self, symbol: str, year: int, month: int
    ) -> PartitionManifestRecord:
        ym = f"{year:04d}-{month:02d}"
        url = f"{self.BASE_VISION_URL}/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
        async with self._extracted_csv(url) as csv_path:
            df = pl.read_csv(
                csv_path,
                has_header=self._has_header(csv_path, "calc_time"),
                new_columns=["calc_time_ms", "funding_interval_hours", "last_funding_rate"],
                schema_overrides={
                    "calc_time_ms": pl.Int64,
                    "funding_interval_hours": pl.Int32,
                    "last_funding_rate": pl.Float64,
                },
            )
        normalized = df.select(
            (pl.col("calc_time_ms") * 1_000).alias("timestamp_us"),
            (pl.col("calc_time_ms") * 1_000).alias("funding_timestamp_us"),
            (pl.col("calc_time_ms") * 1_000 + 100_000).alias("available_at_us"),
            pl.lit(symbol).alias("symbol"),
            pl.col("funding_interval_hours").cast(pl.Int8),
            pl.col("last_funding_rate"),
        )
        return self._persist(normalized, "funding", symbol, year, month)

    async def ingest_monthly_book_ticker(
        self, symbol: str, year: int, month: int
    ) -> PartitionManifestRecord:
        ym = f"{year:04d}-{month:02d}"
        url = f"{self.BASE_VISION_URL}/bookTicker/{symbol}/{symbol}-bookTicker-{ym}.zip"
        async with self._extracted_csv(url) as csv_path:
            df = pl.read_csv(
                csv_path,
                has_header=self._has_header(csv_path, "best_bid_price"),
                new_columns=[
                    "update_id",
                    "best_bid_price",
                    "best_bid_qty",
                    "best_ask_price",
                    "best_ask_qty",
                    "transaction_time_ms",
                    "event_time_ms",
                ],
                schema_overrides={
                    "update_id": pl.Int64,
                    "best_bid_price": pl.Float64,
                    "best_bid_qty": pl.Float64,
                    "best_ask_price": pl.Float64,
                    "best_ask_qty": pl.Float64,
                    "transaction_time_ms": pl.Int64,
                    "event_time_ms": pl.Int64,
                },
            )
        normalized = df.select(
            (pl.col("transaction_time_ms") * 1_000).alias("timestamp_us"),
            (pl.col("transaction_time_ms") * 1_000 + 50_000).alias("available_at_us"),
            pl.lit(symbol).alias("symbol"),
            pl.col("best_bid_price").alias("best_bid"),
            pl.col("best_ask_price").alias("best_ask"),
            # L1 notional proxy for the 10 bps depth (L2 depth is not in Vision archives).
            (
                pl.col("best_bid_price") * pl.col("best_bid_qty")
                + pl.col("best_ask_price") * pl.col("best_ask_qty")
            ).alias("depth_10bps_usdt"),
        )
        l2_levels = (
            self._l2_depth_source.load_levels(symbol, year, month)
            if self._l2_depth_source is not None
            else None
        )
        normalized = enrich_book_ticker_depth(normalized, l2_levels)
        return self._persist(normalized, "book_ticker", symbol, year, month)

    async def ingest_monthly_metrics(
        self, symbol: str, year: int, month: int
    ) -> PartitionManifestRecord:
        ym = f"{year:04d}-{month:02d}"
        url = f"{self.BASE_VISION_URL}/metrics/{symbol}/{symbol}-metrics-{ym}.zip"
        try:
            async with self._extracted_csv(url) as csv_path:
                df = pl.read_csv(csv_path, has_header=True, infer_schema_length=1000)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            # Binance Vision publishes metrics only as DAILY archives
            # (docs/10 §4): fall back to the per-day files for this month and
            # re-raise the 404 only if no daily archive exists either (the
            # optional-dataset wrapper then records the skip explicitly).
            df = await self._fetch_daily_metrics(symbol, year, month)
        create_col = "create_time" if "create_time" in df.columns else df.columns[0]
        oi_col = (
            "sum_open_interest_value"
            if "sum_open_interest_value" in df.columns
            else "sum_open_interest"
        )
        normalized = df.select(
            (pl.col(create_col).cast(pl.Int64) * 1_000).alias("timestamp_us"),
            (pl.col(create_col).cast(pl.Int64) * 1_000 + 2_000_000).alias("available_at_us"),
            pl.lit(symbol).alias("symbol"),
            pl.col(oi_col).cast(pl.Float64).alias("open_interest_usdt"),
        )
        return self._persist(normalized, "metrics", symbol, year, month)

    async def _fetch_daily_metrics(self, symbol: str, year: int, month: int) -> pl.DataFrame:
        import calendar as _calendar

        daily_root = "https://data.binance.vision/data/futures/um/daily/metrics"
        frames: list[pl.DataFrame] = []
        last_404: httpx.HTTPStatusError | None = None
        for day in range(1, _calendar.monthrange(year, month)[1] + 1):
            ymd = f"{year:04d}-{month:02d}-{day:02d}"
            url = f"{daily_root}/{symbol}/{symbol}-metrics-{ymd}.zip"
            try:
                async with self._extracted_csv(url) as csv_path:
                    frames.append(pl.read_csv(csv_path, has_header=True, infer_schema_length=1000))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 404:
                    raise
                last_404 = exc
        if not frames:
            if last_404 is None:  # pragma: no cover - the loop above always sets it or raises
                raise RuntimeError("metrics ingest produced no frames and no HTTP error")
            raise last_404
        return pl.concat(frames, how="vertical")

    async def ingest_monthly_liquidations(
        self, symbol: str, year: int, month: int
    ) -> PartitionManifestRecord | None:
        """Ingest liquidations from an external archive (Vision has no history)."""
        if self._liquidation_source is None:
            return None
        frame = self._liquidation_source.load_liquidations(symbol, year, month)
        if frame is None or frame.is_empty():
            return None
        normalized = frame.select(
            pl.col("timestamp_us").cast(pl.Int64),
            (pl.col("timestamp_us").cast(pl.Int64) + 50_000).alias("available_at_us"),
            pl.lit(symbol).alias("symbol"),
            pl.col("side").cast(pl.Utf8).str.to_uppercase(),
            pl.col("price").cast(pl.Float64),
            pl.col("qty").cast(pl.Float64),
        ).with_columns((pl.col("price") * pl.col("qty")).alias("notional_usdt"))
        return self._persist(normalized, "liquidations", symbol, year, month)

    async def ingest_exchange_info(self, as_of: date | None = None) -> dict[str, object]:
        """Snapshot symbol onboarding dates and contract status from ``exchangeInfo``."""
        payload = await self._download_json(f"{self.BASE_FAPI_URL}/fapi/v1/exchangeInfo")
        symbols = payload.get("symbols", []) if isinstance(payload, dict) else []
        if not symbols:
            raise RuntimeError("exchangeInfo returned no symbols")
        snapshot_date = as_of or datetime.now(UTC).date()
        ingested_us = int(datetime.now(UTC).timestamp() * 1_000_000)

        def _filter_value(sym: dict[str, Any], filter_type: str, key: str) -> float | None:
            for entry in sym.get("filters", []) or []:
                if entry.get("filterType") == filter_type:
                    raw = entry.get(key)
                    return float(raw) if raw is not None else None
            return None

        frame = pl.DataFrame(
            {
                "symbol": [str(s.get("symbol", "")) for s in symbols],
                "onboard_date_us": [int(s.get("onboardDate", 0)) * 1_000 for s in symbols],
                "status": [str(s.get("status", "")) for s in symbols],
                "contract_type": [str(s.get("contractType", "")) for s in symbols],
                "quote_asset": [str(s.get("quoteAsset", "")) for s in symbols],
                "ingested_at_us": [ingested_us] * len(symbols),
                # Physical contract specs for the Stage 03 per-contract gate.
                "min_notional_usdt": [
                    s2 for s2 in (_filter_value(s, "MIN_NOTIONAL", "notional") for s in symbols)
                ],
                "step_size": [_filter_value(s, "LOT_SIZE", "stepSize") for s in symbols],
                "tick_size": [_filter_value(s, "PRICE_FILTER", "tickSize") for s in symbols],
            }
        )
        target = (
            self.root
            / "dataset=exchange_info"
            / f"snapshot_date={snapshot_date.isoformat()}"
            / "exchange_info.parquet"
        )
        sha256 = AtomicParquetWriter.write_sorted(frame, target, sort_col="symbol")
        return {
            "dataset": "exchange_info",
            "snapshot_date": snapshot_date.isoformat(),
            "row_count": frame.height,
            "sha256": sha256,
        }

    def _persist(
        self,
        df: pl.DataFrame,
        dataset: str,
        symbol: str,
        year: int,
        month: int,
    ) -> PartitionManifestRecord:
        target = self._partition_path(dataset, symbol, year, month)
        sha256 = AtomicParquetWriter.write_sorted(df, target)
        logger.info(
            "binance_partition_ingested",
            dataset=dataset,
            symbol=symbol,
            period=f"{year:04d}-{month:02d}",
            rows=df.height,
            sha256=sha256[:12],
        )
        return PartitionManifestRecord(
            dataset=dataset,
            symbol=symbol,
            year=year,
            month=month,
            parquet_path=str(target),
            sha256=sha256,
            row_count=df.height,
        )

    @asynccontextmanager
    async def _extracted_csv(self, url: str) -> AsyncIterator[Path]:
        """Stream a monthly ZIP to disk and yield the extracted CSV path.

        Monthly ``bookTicker`` archives reach several gigabytes; buffering the
        whole archive and CSV in memory pins one core and dozens of gigabytes of
        RSS. Streaming to a temporary file lets Polars memory-map the CSV and
        parse it with every available thread.
        """
        with tempfile.TemporaryDirectory(prefix="sf_etl_") as tmp:
            zip_path = Path(tmp) / "archive.zip"
            async with (
                httpx.AsyncClient(
                    timeout=self._timeout,
                    follow_redirects=True,
                    transport=self._transport,
                ) as client,
                client.stream("GET", url) as resp,
            ):
                resp.raise_for_status()
                with zip_path.open("wb") as handle:
                    async for chunk in resp.aiter_bytes():
                        handle.write(chunk)
            with zipfile.ZipFile(zip_path) as zf:
                csv_names = [name for name in zf.namelist() if name.endswith(".csv")]
                if not csv_names:
                    raise RuntimeError(f"ZIP archive has no CSV: {url}")
                csv_path = Path(tmp) / "data.csv"
                with zf.open(csv_names[0]) as src, csv_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            yield csv_path

    @staticmethod
    def _has_header(csv_path: Path, marker: str) -> bool:
        with csv_path.open("rb") as handle:
            return marker in handle.readline(4096).decode("utf-8", "ignore")

    async def _download_json(self, url: str) -> object:
        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()
