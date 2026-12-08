"""Point-in-Time ETL for Binance USD-M Futures (klines, funding, book_ticker, metrics)."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from strategy_finder.etl.lakehouse_writer import AtomicParquetWriter


class BinanceUsdmVisionETL:
    """Transforms raw Binance Vision CSVs into Hive-partitioned PiT Parquet."""

    def __init__(self, lakehouse_root: Path) -> None:
        self.root = lakehouse_root / "curated_pit" / "exchange=binance_usdm"

    def _partition_path(self, dataset: str, symbol: str, year: int, month: int) -> Path:
        return (
            self.root
            / f"dataset={dataset}"
            / f"symbol={symbol}"
            / f"year={year}"
            / f"month={month:02d}"
            / "part-000.parquet"
        )

    def ingest_monthly_klines(
        self, df_raw: pl.DataFrame, symbol: str, year: int, month: int
    ) -> str:
        """Ingest 1m klines with PiT stamp close_time_us + 50_000."""
        df = df_raw.with_columns(
            (pl.col("open_time").cast(pl.Int64) * 1000).alias("timestamp_us"),
            (pl.col("close_time").cast(pl.Int64) * 1000 + 50_000).alias("available_at_us"),
        )
        return AtomicParquetWriter.write_sorted(
            df, self._partition_path("klines_1m", symbol, year, month)
        )

    def ingest_monthly_funding(
        self, df_raw: pl.DataFrame, symbol: str, year: int, month: int
    ) -> str:
        """Ingest 8h funding rates with PiT stamp funding_time_us + 100_000."""
        df = df_raw.with_columns(
            (pl.col("calc_time").cast(pl.Int64) * 1000).alias("timestamp_us"),
            (pl.col("calc_time").cast(pl.Int64) * 1000 + 100_000).alias("available_at_us"),
        )
        return AtomicParquetWriter.write_sorted(
            df, self._partition_path("funding", symbol, year, month)
        )

    def ingest_monthly_book_ticker(
        self, df_raw: pl.DataFrame, symbol: str, year: int, month: int
    ) -> str:
        """Ingest L1 book_ticker snapshots with PiT stamp transaction_time_us + 50_000."""
        df = df_raw.with_columns(
            (pl.col("transaction_time").cast(pl.Int64) * 1000).alias("timestamp_us"),
            (pl.col("transaction_time").cast(pl.Int64) * 1000 + 50_000).alias("available_at_us"),
        )
        return AtomicParquetWriter.write_sorted(
            df, self._partition_path("book_ticker", symbol, year, month)
        )

    def ingest_monthly_metrics(
        self, df_raw: pl.DataFrame, symbol: str, year: int, month: int
    ) -> str:
        """Ingest 5m Open Interest & taker metrics with PiT stamp create_time_us + 2_000_000."""
        df = df_raw.with_columns(
            (pl.col("create_time").cast(pl.Int64) * 1000).alias("timestamp_us"),
            (pl.col("create_time").cast(pl.Int64) * 1000 + 2_000_000).alias("available_at_us"),
        )
        return AtomicParquetWriter.write_sorted(
            df, self._partition_path("metrics", symbol, year, month)
        )
