"""DuckDB + Parquet Point-in-Time lakehouse adapter.

Resolves a survival-bias-free rolling universe and builds a PiT-aligned panel
via ASOF joins across klines, mark/index klines, book ticker, funding, open
interest, index price and (optional) liquidation archives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl

US_PER_DAY = 86_400 * 1_000_000

_BAR_US = {
    "1m": 60_000_000,
    "5m": 300_000_000,
    "15m": 900_000_000,
    "1h": 3_600_000_000,
    "4h": 14_400_000_000,
}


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
        preserve_insertion_order: bool = False,
    ) -> None:
        if not re.fullmatch(
            r"\d+(\.\d+)?\s?(KB|MB|GB|TB)", str(memory_limit).strip(), re.IGNORECASE
        ):
            raise ValueError(f"Invalid DuckDB memory_limit: {memory_limit!r} (expected e.g. '4GB')")
        self._root = lakehouse_root.resolve()
        self._base = self._root / "curated_pit" / "exchange=binance_usdm"
        self._memory_limit = memory_limit
        self._threads = threads
        self._preserve_insertion_order = preserve_insertion_order

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=":memory:")
        con.execute(f"SET memory_limit = '{self._memory_limit}';")
        con.execute(f"SET threads = {self._threads};")
        preserve = str(self._preserve_insertion_order).lower()
        con.execute(f"SET preserve_insertion_order = {preserve};")
        return con

    def _glob(self, dataset: str) -> str:
        return str(self._base / f"dataset={dataset}" / "**" / "*.parquet")

    def _has_dataset(self, dataset: str) -> bool:
        return any((self._base / f"dataset={dataset}").glob("**/*.parquet"))

    def resolve_rolling_universe(
        self,
        as_of_utc: datetime,
        spec: UniverseFilterSpec,
    ) -> list[str]:
        """Select eligible symbols strictly from data available up to ``as_of_utc``."""
        as_of_us = int(as_of_utc.timestamp() * 1_000_000)
        thirty_days_us = 30 * US_PER_DAY
        min_age_us = spec.min_listing_age_days * US_PER_DAY

        has_exchange_info = self._has_dataset("exchange_info")
        listings_cte = ""
        listings_join = ""
        listing_age_expr = "($as_of_us - l.first_seen_us)"
        if has_exchange_info:
            listings_cte = """
            , listings AS (
                SELECT symbol, MAX(onboard_date_us) AS onboard_us
                FROM read_parquet($exchange_info, hive_partitioning = true, union_by_name = true)
                WHERE ingested_at_us <= $as_of_us
                GROUP BY symbol
            )
            """
            listings_join = "LEFT JOIN listings x ON a.symbol = x.symbol"
            listing_age_expr = "($as_of_us - COALESCE(x.onboard_us, l.first_seen_us))"

        # Internal constant SQL fragments only; every user value is a bound parameter.
        query = f"""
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
        {listings_cte}
        SELECT a.symbol
        FROM adv_stats a
        JOIN listing_bounds l ON a.symbol = l.symbol
        JOIN book_stats b ON a.symbol = b.symbol
        {listings_join}
        WHERE {listing_age_expr} >= $min_age_us
          AND a.adv_30d_usdt >= $min_adv
          AND b.med_spread_bps <= $max_spread
          AND b.med_depth_10bps >= $min_depth
        ORDER BY a.adv_30d_usdt DESC, a.symbol ASC
        LIMIT $max_assets
        """  # nosec B608
        params: dict[str, object] = {
            "klines": self._glob("klines_1m"),
            "books": self._glob("book_ticker"),
            "as_of_us": as_of_us,
            "thirty_days_us": thirty_days_us,
            "min_age_us": min_age_us,
            "min_adv": spec.min_adv_30d_usdt,
            "max_spread": spec.max_spread_bps,
            "min_depth": spec.min_depth_10bps_usdt,
            "max_assets": spec.max_assets,
        }
        if has_exchange_info:
            params["exchange_info"] = self._glob("exchange_info")
        with self._connect() as con:
            rows = con.execute(query, params).fetchall()
        return [str(r[0]) for r in rows]

    def load_point_in_time_panel(
        self,
        symbols: list[str],
        cadence: str,
        start_utc: datetime,
        end_utc: datetime,
        decision_offset_ms: int = 150,
        universe_filter: UniverseFilterSpec | None = None,
    ) -> pl.LazyFrame:
        """Build a canonical PiT panel with zero look-ahead via ASOF joins."""
        if not symbols:
            raise ValueError("load_point_in_time_panel requires at least one symbol")

        start_us = int(start_utc.timestamp() * 1_000_000)
        end_us = int(end_utc.timestamp() * 1_000_000)
        offset_us = decision_offset_ms * 1_000
        bar_us = _BAR_US[cadence]

        # Per-bar rolling-universe eligibility (adv30 + listing age +
        # rolling median spread/depth at bar time): the compiler masks
        # entries on ineligible bars, so the rolling universe is enforced
        # bar-by-bar, not only at resolution dates.  Spread/depth criteria
        # bind only on bars with book data (COALESCE pass otherwise; the
        # resolution-time book_stats JOIN already excludes bookless symbols).
        elig_cte = ""
        elig_select = "TRUE AS universe_eligible"
        elig_join = ""
        elig_params: dict[str, object] = {}
        if universe_filter is not None:
            elig_cte = (
                ", book_elig AS ("
                " SELECT symbol, bar_close_us,"
                " MEDIAN((best_ask - best_bid) / NULLIF((best_ask + best_bid) * 0.5, 0) * 10000.0)"
                "   OVER (PARTITION BY symbol ORDER BY bar_close_us"
                "         ROWS BETWEEN $adv_window_bars PRECEDING AND CURRENT ROW) AS roll_spread,"
                " MEDIAN(depth_10bps_usdt)"
                "   OVER (PARTITION BY symbol ORDER BY bar_close_us"
                "         ROWS BETWEEN $adv_window_bars PRECEDING AND CURRENT ROW) AS roll_depth"
                " FROM books),"
                " eligibility AS ("
                " SELECT k.symbol, k.bar_close_us,"
                " (k.bar_close_us - MIN(k.bar_close_us) OVER (PARTITION BY k.symbol)"
                "     >= $min_age_us"
                " AND SUM(k.quote_volume) OVER ("
                "     PARTITION BY k.symbol ORDER BY k.bar_close_us"
                "     ROWS BETWEEN $adv_window_bars PRECEDING AND CURRENT ROW"
                " ) / 30.0 >= $min_adv"
                " AND COALESCE(b.roll_spread, 0.0) <= $max_spread"
                " AND COALESCE(b.roll_depth, 1e18) >= $min_depth) AS universe_eligible"
                " FROM klines k"
                " LEFT JOIN book_elig b ON b.symbol = k.symbol AND b.bar_close_us = k.bar_close_us)"
            )
            elig_select = "COALESCE(e.universe_eligible, TRUE) AS universe_eligible"
            elig_join = (
                "LEFT JOIN eligibility e ON e.symbol = k.symbol AND e.bar_close_us = k.bar_close_us"
            )
            elig_params = {
                "min_age_us": universe_filter.min_listing_age_days * US_PER_DAY,
                "min_adv": universe_filter.min_adv_30d_usdt,
                "adv_window_bars": max(0, (30 * 86_400_000_000) // bar_us),
                "max_spread": universe_filter.max_spread_bps,
                "min_depth": universe_filter.min_depth_10bps_usdt,
            }

        has_index = self._has_dataset("index_1m")
        has_liquidations = self._has_dataset("liquidations")
        has_metrics = self._has_dataset("metrics")

        klines_cte = self._klines_cte(cadence, bar_us)
        marks_cte = self._marks_cte(cadence, bar_us)
        index_cte = self._index_cte(cadence, bar_us) if has_index else ""
        index_select = (
            "COALESCE(i.index_price, m.mark_price) AS index_price, "
            "COALESCE(i.index_high, m.mark_high) AS index_high, "
            "COALESCE(i.index_low, m.mark_low) AS index_low"
            if has_index
            else "m.mark_price AS index_price, m.mark_high AS index_high, m.mark_low AS index_low"
        )
        index_join = (
            "ASOF LEFT JOIN idx i "
            "ON k.symbol = i.symbol AND i.available_at_us <= k.decision_time_us"
            if has_index
            else ""
        )
        index_avail = (
            ",\n                COALESCE(i.available_at_us, k.kline_avail_us)" if has_index else ""
        )
        oi_cte = (
            """oi AS (
                SELECT symbol, available_at_us, open_interest_usdt
                FROM read_parquet($metrics, hive_partitioning = true, union_by_name = true)
                WHERE timestamp_us BETWEEN ($start_us - 3600000000) AND ($end_us + $offset_us)
                  AND symbol IN (SELECT symbol FROM symbols_filter)
            )"""
            if has_metrics
            else """oi AS (
                SELECT CAST(NULL AS VARCHAR) AS symbol,
                       CAST(NULL AS BIGINT) AS available_at_us,
                       CAST(NULL AS DOUBLE) AS open_interest_usdt
                WHERE FALSE
            )"""
        )
        liq_cte = ""
        liq_join = ""
        liq_select = "0.0 AS liquidation_buy_usdt, 0.0 AS liquidation_sell_usdt"
        if has_liquidations:
            liq_cte = """
            , liquidations AS (
                SELECT symbol,
                       ((timestamp_us // $bar_us) * $bar_us + $bar_us) AS bar_close_us,
                       SUM(CASE WHEN upper(side) = 'BUY'
                               AND available_at_us <= ((timestamp_us // $bar_us) * $bar_us
                                   + $bar_us + $offset_us)
                               THEN notional_usdt ELSE 0.0 END)
                           AS liquidation_buy_usdt,
                       SUM(CASE WHEN upper(side) = 'SELL'
                               AND available_at_us <= ((timestamp_us // $bar_us) * $bar_us
                                   + $bar_us + $offset_us)
                               THEN notional_usdt ELSE 0.0 END)
                           AS liquidation_sell_usdt
                FROM read_parquet($liquidations, hive_partitioning = true, union_by_name = true)
                WHERE timestamp_us BETWEEN ($start_us - $bar_us) AND $end_us
                  AND symbol IN (SELECT symbol FROM symbols_filter)
                GROUP BY symbol, bar_close_us
            )
            """
            liq_join = (
                "LEFT JOIN liquidations lq "
                "ON lq.symbol = k.symbol AND lq.bar_close_us = k.bar_close_us"
            )
            liq_select = (
                "COALESCE(lq.liquidation_buy_usdt, 0.0) AS liquidation_buy_usdt, "
                "COALESCE(lq.liquidation_sell_usdt, 0.0) AS liquidation_sell_usdt"
            )

        # Internal constant SQL fragments only; every user value is a bound parameter.
        query = f"""
        WITH symbols_filter AS (SELECT UNNEST($symbols) AS symbol),
        {klines_cte},
        {marks_cte},
        books AS (
            -- Collapse the tick-level book to one quote per bar before the ASOF
            -- join: a twelve-month panel otherwise sorts hundreds of millions of
            -- bookTicker rows. Only the newest quote of a bar can win the ASOF
            -- comparison, so collapsing first is equivalent; a bar whose quote is
            -- still too fresh simply loses to the previous bar, exactly as before.
            SELECT symbol,
                   ((timestamp_us // $bar_us) * $bar_us + $bar_us) AS bar_close_us,
                   arg_max(available_at_us, timestamp_us) AS available_at_us,
                   arg_max(best_bid, timestamp_us) AS best_bid,
                   arg_max(best_ask, timestamp_us) AS best_ask,
                   arg_max(depth_10bps_usdt, timestamp_us) AS depth_10bps_usdt
            FROM read_parquet($books, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN ($start_us - $bar_us) AND ($end_us + $offset_us)
              AND symbol IN (SELECT symbol FROM symbols_filter)
            GROUP BY symbol, ((timestamp_us // $bar_us) * $bar_us + $bar_us)
        ),
        fundings AS (
            SELECT symbol, available_at_us, funding_timestamp_us, last_funding_rate
            FROM read_parquet($funding, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN ($start_us - 28800000000) AND ($end_us + $offset_us)
              AND symbol IN (SELECT symbol FROM symbols_filter)
        ),
        {oi_cte}
        {index_cte}
        {liq_cte}
        {elig_cte}
        SELECT
            k.timestamp_us,
            k.decision_time_us,
            GREATEST(
                k.kline_avail_us,
                COALESCE(m.available_at_us, k.kline_avail_us),
                COALESCE(b.available_at_us, k.kline_avail_us),
                COALESCE(f.available_at_us, k.kline_avail_us),
                COALESCE(o.available_at_us, k.kline_avail_us){index_avail}
            ) AS available_at_us,
            k.symbol,
            k.open, k.high, k.low, k.close, k.volume, k.quote_volume,
            COALESCE(m.mark_price, k.close) AS mark_price,
            COALESCE(m.mark_high, k.high) AS mark_high,
            COALESCE(m.mark_low, k.low) AS mark_low,
            {index_select},
            b.best_bid,
            b.best_ask,
            COALESCE(b.depth_10bps_usdt, 100000.0) AS depth_10bps_usdt,
            COALESCE(f.last_funding_rate, 0.0) AS last_funding_rate,
            (
                -- Settle at the FIRST bar where the funding row is visible
                -- (available_at_us <= decision_time_us): funding available
                -- 100ms after the cut with decision_offset_ms < 100 would
                -- otherwise miss its own bar and every later bar (strict
                -- interval), silently never charging 8h funding.
                f.funding_timestamp_us <= k.timestamp_us
                AND f.available_at_us <= k.decision_time_us
                AND f.available_at_us > (k.decision_time_us - $bar_us)
            ) AS is_funding_cut,
            o.open_interest_usdt,
            {elig_select},
            {liq_select}
        FROM klines k
        ASOF LEFT JOIN marks m
            ON k.symbol = m.symbol AND m.available_at_us <= k.decision_time_us
        ASOF LEFT JOIN books b
            ON k.symbol = b.symbol AND b.available_at_us <= k.decision_time_us
        ASOF LEFT JOIN fundings f
            ON k.symbol = f.symbol AND f.available_at_us <= k.decision_time_us
        ASOF LEFT JOIN oi o
            ON k.symbol = o.symbol AND o.available_at_us <= k.decision_time_us
        {index_join}
        {elig_join}
        {liq_join}
        WHERE k.kline_avail_us <= k.decision_time_us
        ORDER BY k.timestamp_us ASC, k.symbol ASC
        """  # nosec B608
        params: dict[str, object] = {
            "symbols": symbols,
            "books": self._glob("book_ticker"),
            "funding": self._glob("funding"),
            "start_us": start_us,
            "end_us": end_us,
            "offset_us": offset_us,
            "bar_us": bar_us,
        }
        params.update(self._bars_params(bar_us))
        params.update(elig_params)
        if has_index:
            params["index_1m"] = self._glob("index_1m")
        if has_liquidations:
            params["liquidations"] = self._glob("liquidations")
        if has_metrics:
            params["metrics"] = self._glob("metrics")

        with self._connect() as con:
            relation = con.sql(query, params=params)
            if relation is None:
                raise RuntimeError("DuckDB did not return a relation for the PiT panel query")
            arrow = relation.to_arrow_table()
        return pl.from_arrow(arrow).lazy()  # type: ignore[union-attr]

    def _bars_params(self, bar_us: int) -> dict[str, object]:
        return {
            "klines_1m": self._glob("klines_1m"),
            "marks_1m": self._glob("mark_index_1m"),
            "bar_us": bar_us,
        }

    def _klines_cte(self, cadence: str, bar_us: int) -> str:
        if cadence == "1m":
            return """
            klines AS (
                SELECT
                    k.symbol,
                    k.timestamp_us,
                    k.available_at_us AS kline_avail_us,
                    (k.timestamp_us + $offset_us) AS decision_time_us,
                    ((k.timestamp_us // $bar_us) * $bar_us + $bar_us) AS bar_close_us,
                    k.open, k.high, k.low, k.close, k.volume, k.quote_volume
                FROM read_parquet($klines_1m, hive_partitioning = true, union_by_name = true) k
                INNER JOIN symbols_filter s ON k.symbol = s.symbol
                WHERE k.timestamp_us BETWEEN $start_us AND $end_us
            )
            """
        return """
        klines AS (
            SELECT
                k.symbol,
                ((k.timestamp_us // $bar_us) * $bar_us + $bar_us) AS timestamp_us,
                MAX(k.available_at_us) AS kline_avail_us,
                (((k.timestamp_us // $bar_us) * $bar_us + $bar_us) + $offset_us)
                    AS decision_time_us,
                ((k.timestamp_us // $bar_us) * $bar_us + $bar_us) AS bar_close_us,
                first(k.open ORDER BY k.timestamp_us) AS open,
                MAX(k.high) AS high,
                MIN(k.low) AS low,
                last(k.close ORDER BY k.timestamp_us) AS close,
                SUM(k.volume) AS volume,
                SUM(k.quote_volume) AS quote_volume
            FROM read_parquet($klines_1m, hive_partitioning = true, union_by_name = true) k
            INNER JOIN symbols_filter s ON k.symbol = s.symbol
            WHERE k.timestamp_us BETWEEN ($start_us - $bar_us) AND $end_us
            GROUP BY k.symbol, ((k.timestamp_us // $bar_us) * $bar_us + $bar_us)
        )
        """

    def _marks_cte(self, cadence: str, bar_us: int) -> str:
        if cadence == "1m":
            return """
            marks AS (
                SELECT symbol, available_at_us, mark_price, mark_high, mark_low
                FROM read_parquet($marks_1m, hive_partitioning = true, union_by_name = true)
                WHERE timestamp_us BETWEEN $start_us AND $end_us
                  AND symbol IN (SELECT symbol FROM symbols_filter)
            )
            """
        return """
        marks AS (
            SELECT symbol,
                   MAX(available_at_us) AS available_at_us,
                   last(mark_price ORDER BY timestamp_us) AS mark_price,
                   MAX(mark_high) AS mark_high,
                   MIN(mark_low) AS mark_low
            FROM read_parquet($marks_1m, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN ($start_us - $bar_us) AND $end_us
              AND symbol IN (SELECT symbol FROM symbols_filter)
            GROUP BY symbol, ((timestamp_us // $bar_us) * $bar_us + $bar_us)
        )
        """

    def _index_cte(self, cadence: str, bar_us: int) -> str:
        if cadence == "1m":
            return """
            , idx AS (
                SELECT symbol, available_at_us, index_price, index_high, index_low
                FROM read_parquet($index_1m, hive_partitioning = true, union_by_name = true)
                WHERE timestamp_us BETWEEN $start_us AND $end_us
                  AND symbol IN (SELECT symbol FROM symbols_filter)
            )
            """
        return """
        , idx AS (
            SELECT symbol,
                   MAX(available_at_us) AS available_at_us,
                   last(index_price ORDER BY timestamp_us) AS index_price,
                   MAX(index_high) AS index_high,
                   MIN(index_low) AS index_low
            FROM read_parquet($index_1m, hive_partitioning = true, union_by_name = true)
            WHERE timestamp_us BETWEEN ($start_us - $bar_us) AND $end_us
              AND symbol IN (SELECT symbol FROM symbols_filter)
            GROUP BY symbol, ((timestamp_us // $bar_us) * $bar_us + $bar_us)
        )
        """
