"""DuckDB + Parquet Point-in-Time lakehouse adapter.

Resolves a survival-bias-free rolling universe and builds a PiT-aligned panel
via ASOF joins across klines, mark/index klines, book ticker, funding and
open-interest metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl

US_PER_DAY = 86_400 * 1_000_000


@dataclass(frozen=True)
class UniverseFilterSpec:
    """Liquidity and listing-age filters for the rolling universe."""

    min_adv_30d_usdt: float
    max_spread_bps: float
    min_depth_10bps_usdt: float
    min_listing_age_days: int
    max_assets: int


class DuckDBParquetLakehouse:
    """Analytical PiT adapter over a Hive-partitioned Parquet lakehouse."""

    def __init__(
        self,
        lakehouse_root: Path,
        memory_limit: str = "4GB",
        threads: int = 4,
    ) -> None:
        self._root = lakehouse_root.resolve()
        self._base = self._root / "curated_pit" / "exchange=binance_usdm"
        self._memory_limit = memory_limit
        self._threads = threads

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=":memory:")
        con.execute(f"SET memory_limit = '{self._memory_limit}';")
        con.execute(f"SET threads = {self._threads};")
        return con

    def _glob(self, dataset: str) -> str:
        return str(self._base / f"dataset={dataset}" / "**" / "*.parquet")

    def resolve_rolling_universe(
        self,
        as_of_utc: datetime,
        spec: UniverseFilterSpec,
    ) -> list[str]:
        """Select eligible symbols strictly from data available up to ``as_of_utc``."""
        as_of_us = int(as_of_utc.timestamp() * 1_000_000)
        thirty_days_us = 30 * US_PER_DAY
        min_age_us = spec.min_listing_age_days * US_PER_DAY

        query = """
        WITH listing_bounds AS (
            SELECT symbol, MIN(timestamp_us) AS first_seen_us
            FROM read_parquet($klines, hive_partitioning = true, union_by_name = true)
            WHERE available_at_us <= $as_of_us
            GROUP BY symbol
        ),
        adv_stats AS (
            SELECT symbol, SUM(quote_volume) / 30.0 AS adv_30d_usdt
            FROM read_parquet($klines, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN ($as_of_us - $thirty_days_us) AND $as_of_us
              AND available_at_us <= $as_of_us
            GROUP BY symbol
        ),
        book_stats AS (
            SELECT
                symbol,
                MEDIAN(((best_ask - best_bid) / NULLIF((best_ask + best_bid) * 0.5, 0)) * 10000.0)
                    AS med_spread_bps,
                MEDIAN(depth_10bps_usdt) AS med_depth_10bps
            FROM read_parquet($books, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN ($as_of_us - $thirty_days_us) AND $as_of_us
              AND available_at_us <= $as_of_us
            GROUP BY symbol
        )
        SELECT a.symbol
        FROM adv_stats a
        JOIN listing_bounds l ON a.symbol = l.symbol
        JOIN book_stats b ON a.symbol = b.symbol
        WHERE ($as_of_us - l.first_seen_us) >= $min_age_us
          AND a.adv_30d_usdt >= $min_adv
          AND b.med_spread_bps <= $max_spread
          AND b.med_depth_10bps >= $min_depth
        ORDER BY a.adv_30d_usdt DESC
        LIMIT $max_assets
        """
        with self._connect() as con:
            rows = con.execute(
                query,
                {
                    "klines": self._glob("klines_1m"),
                    "books": self._glob("book_ticker"),
                    "as_of_us": as_of_us,
                    "thirty_days_us": thirty_days_us,
                    "min_age_us": min_age_us,
                    "min_adv": spec.min_adv_30d_usdt,
                    "max_spread": spec.max_spread_bps,
                    "min_depth": spec.min_depth_10bps_usdt,
                    "max_assets": spec.max_assets,
                },
            ).fetchall()
        return [str(r[0]) for r in rows]

    def load_point_in_time_panel(
        self,
        symbols: list[str],
        cadence: str,
        start_utc: datetime,
        end_utc: datetime,
        decision_offset_ms: int = 150,
    ) -> pl.LazyFrame:
        """Build a canonical PiT panel with zero look-ahead via ASOF joins."""
        if not symbols:
            raise ValueError("load_point_in_time_panel requires at least one symbol")

        start_us = int(start_utc.timestamp() * 1_000_000)
        end_us = int(end_utc.timestamp() * 1_000_000)
        offset_us = decision_offset_ms * 1_000
        bar_us = {
            "1m": 60_000_000,
            "5m": 300_000_000,
            "15m": 900_000_000,
            "1h": 3_600_000_000,
            "4h": 14_400_000_000,
        }[cadence]

        query = """
        WITH symbols_filter AS (SELECT UNNEST($symbols) AS symbol),
        klines AS (
            SELECT
                k.symbol,
                k.timestamp_us,
                k.available_at_us AS kline_avail_us,
                (k.timestamp_us + $offset_us) AS decision_time_us,
                k.open, k.high, k.low, k.close, k.volume, k.quote_volume
            FROM read_parquet($klines, hive_partitioning = true, union_by_name = true) k
            INNER JOIN symbols_filter s ON k.symbol = s.symbol
            WHERE k.timestamp_us BETWEEN $start_us AND $end_us
              AND k.available_at_us <= (k.timestamp_us + $offset_us)
        ),
        marks AS (
            SELECT symbol, available_at_us, mark_price, mark_high, mark_low
            FROM read_parquet($marks, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN $start_us AND $end_us
        ),
        books AS (
            SELECT symbol, available_at_us, best_bid, best_ask, depth_10bps_usdt
            FROM read_parquet($books, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN ($start_us - 60000000) AND ($end_us + $offset_us)
        ),
        fundings AS (
            SELECT symbol, available_at_us, funding_timestamp_us, last_funding_rate
            FROM read_parquet($funding, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN ($start_us - 28800000000) AND ($end_us + $offset_us)
        ),
        oi AS (
            SELECT symbol, available_at_us, open_interest_usdt
            FROM read_parquet($metrics, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN ($start_us - 3600000000) AND ($end_us + $offset_us)
        )
        SELECT
            k.timestamp_us,
            k.decision_time_us,
            GREATEST(
                k.kline_avail_us,
                COALESCE(m.available_at_us, k.kline_avail_us),
                COALESCE(b.available_at_us, k.kline_avail_us),
                COALESCE(f.available_at_us, k.kline_avail_us),
                COALESCE(o.available_at_us, k.kline_avail_us)
            ) AS available_at_us,
            k.symbol,
            k.open, k.high, k.low, k.close, k.volume, k.quote_volume,
            COALESCE(m.mark_price, k.close) AS mark_price,
            COALESCE(m.mark_high, k.high) AS mark_high,
            COALESCE(m.mark_low, k.low) AS mark_low,
            b.best_bid,
            b.best_ask,
            COALESCE(b.depth_10bps_usdt, 100000.0) AS depth_10bps_usdt,
            COALESCE(f.last_funding_rate, 0.0) AS last_funding_rate,
            (
                f.funding_timestamp_us <= k.timestamp_us
                AND f.funding_timestamp_us > (k.timestamp_us - $bar_us)
            ) AS is_funding_cut,
            o.open_interest_usdt
        FROM klines k
        ASOF LEFT JOIN marks m
            ON k.symbol = m.symbol AND m.available_at_us <= k.decision_time_us
        ASOF LEFT JOIN books b
            ON k.symbol = b.symbol AND b.available_at_us <= k.decision_time_us
        ASOF LEFT JOIN fundings f
            ON k.symbol = f.symbol AND f.available_at_us <= k.decision_time_us
        ASOF LEFT JOIN oi o
            ON k.symbol = o.symbol AND o.available_at_us <= k.decision_time_us
        ORDER BY k.timestamp_us ASC, k.symbol ASC
        """
        with self._connect() as con:
            relation = con.sql(
                query,
                params={
                    "symbols": symbols,
                    "klines": self._glob(f"klines_{cadence}"),
                    "marks": self._glob(f"mark_index_{cadence}"),
                    "books": self._glob("book_ticker"),
                    "funding": self._glob("funding"),
                    "metrics": self._glob("metrics"),
                    "start_us": start_us,
                    "end_us": end_us,
                    "offset_us": offset_us,
                    "bar_us": bar_us,
                },
            )
            if relation is None:
                raise RuntimeError("DuckDB did not return a relation for the PiT panel query")
            arrow = relation.to_arrow_table()
        return pl.from_arrow(arrow).lazy()  # type: ignore[union-attr]
