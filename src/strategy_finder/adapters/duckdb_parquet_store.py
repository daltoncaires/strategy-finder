"""DuckDB + Parquet Point-in-Time Lakehouse adapter."""

from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl


class DuckDBParquetLakehouse:
    """Zero-copy Arrow/Polars query engine over Hive-partitioned PiT Parquet."""

    def __init__(self, lakehouse_root: Path) -> None:
        self.root = lakehouse_root / "curated_pit" / "exchange=binance_usdm"
        self.conn = duckdb.connect(database=":memory:")

    def load_point_in_time_panel(
        self,
        symbols: list[str],
        start_us: int,
        end_us: int,
        decision_offset_ms: int = 150,
    ) -> pl.LazyFrame:
        """Load PiT-aligned klines + book_ticker + funding + metrics via ASOF LEFT JOIN."""
        offset_us = decision_offset_ms * 1000
        sym_list = ", ".join(f"'{s}'" for s in symbols)
        klines_glob = str(self.root / "dataset=klines_1m" / "**" / "*.parquet")
        book_glob = str(self.root / "dataset=book_ticker" / "**" / "*.parquet")
        funding_glob = str(self.root / "dataset=funding" / "**" / "*.parquet")
        metrics_glob = str(self.root / "dataset=metrics" / "**" / "*.parquet")

        query = f"""
        SELECT
            k.symbol,
            k.timestamp_us,
            k.open,
            k.high,
            k.low,
            k.close,
            k.volume,
            b.bid_price,
            b.ask_price,
            f.funding_rate,
            m.sum_open_interest_value
        FROM read_parquet('{klines_glob}', hive_partitioning=true) k
        ASOF LEFT JOIN read_parquet('{book_glob}', hive_partitioning=true) b
            ON k.symbol = b.symbol AND b.available_at_us <= k.timestamp_us + {offset_us}
        ASOF LEFT JOIN read_parquet('{funding_glob}', hive_partitioning=true) f
            ON k.symbol = f.symbol AND f.available_at_us <= k.timestamp_us + {offset_us}
        ASOF LEFT JOIN read_parquet('{metrics_glob}', hive_partitioning=true) m
            ON k.symbol = m.symbol AND m.available_at_us <= k.timestamp_us + {offset_us}
        WHERE k.symbol IN ({sym_list})
          AND k.timestamp_us BETWEEN {start_us} AND {end_us}
        ORDER BY k.symbol, k.timestamp_us
        """
        arrow_table = self.conn.execute(query).fetch_arrow_table()
        return pl.from_arrow(arrow_table).lazy()  # type: ignore[union-attr]
