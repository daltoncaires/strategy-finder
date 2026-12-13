"""Load per-contract physical specs for the Stage 03 per-contract gate.

Reads the latest ``exchange_info`` snapshot (physical filters persisted by
the ETL: minNotional / LOT_SIZE stepSize / PRICE_FILTER tickSize) and joins
market statistics computed from the PiT lakehouse itself (last mark price,
30d ADV, median spread, cadence-bar volatility).  Fail-closed: a missing
snapshot, missing filter columns (pre-filters ETL), or a symbol without
market data raises instead of fabricating contract physics.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from strategy_finder.stages.s03_feasibility import ExchangeContractSpec

_BAR_US: dict[str, int] = {
    "1m": 60_000_000,
    "5m": 300_000_000,
    "15m": 900_000_000,
    "1h": 3_600_000_000,
    "4h": 14_400_000_000,
}
_US_PER_DAY = 86_400_000_000


def _latest_exchange_info(base: Path) -> str:
    snapshots = sorted(
        (base / "dataset=exchange_info").glob("snapshot_date=*/exchange_info.parquet")
    )
    if not snapshots:
        raise ValueError(
            "No exchange_info snapshot found; run `strategy-finder ingest-exchange-info` first."
        )
    return str(snapshots[-1])


def load_exchange_contract_specs(
    lakehouse_root: Path | str,
    cadence: str = "5m",
    *,
    memory_limit: str = "4GB",
    threads: int = 4,
) -> list[ExchangeContractSpec]:
    """Build ExchangeContractSpec rows for every TRADING perpetual symbol."""
    if cadence not in _BAR_US:
        raise ValueError(f"Unsupported cadence: {cadence!r}")
    base = Path(lakehouse_root).resolve() / "curated_pit" / "exchange=binance_usdm"
    info_path = _latest_exchange_info(base)
    klines_glob = str(base / "dataset=klines_1m" / "**" / "*.parquet")
    marks_glob = str(base / "dataset=mark_index_1m" / "**" / "*.parquet")
    books_glob = str(base / "dataset=book_ticker" / "**" / "*.parquet")
    bar_us = _BAR_US[cadence]

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit = '{memory_limit}';")
        con.execute(f"SET threads = {int(threads)};")
        cols = {
            r[0]
            for r in con.execute(
                "SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet(?))", [info_path]
            ).fetchall()
        }
        required = {"min_notional_usdt", "step_size", "tick_size"}
        if not required.issubset(cols):
            raise ValueError(
                "exchange_info snapshot lacks contract filter columns "
                f"{sorted(required - cols)}; re-run ingest-exchange-info with the current ETL."
            )
        max_ts = con.execute(
            "SELECT MAX(timestamp_us) FROM read_parquet(?,"
            " hive_partitioning=true, union_by_name=true)",
            [klines_glob],
        ).fetchone()
        if not max_ts or max_ts[0] is None:
            raise ValueError("No klines_1m partitions found in lakehouse.")
        as_of_us = int(max_ts[0])
        window_start = as_of_us - 30 * _US_PER_DAY
        rows = con.execute(
            """
            WITH info AS (
                SELECT symbol, min_notional_usdt, step_size, tick_size
                FROM read_parquet($info, hive_partitioning = true, union_by_name = true)
                WHERE status = 'TRADING' AND contract_type = 'PERPETUAL'
                ORDER BY ingested_at_us DESC
            ),
            dedup AS (
                SELECT DISTINCT ON (symbol) symbol, min_notional_usdt, step_size, tick_size
                FROM info
            ),
            marks AS (
                SELECT DISTINCT ON (symbol) symbol, mark_price
                FROM read_parquet($marks, hive_partitioning = true, union_by_name = true)
                WHERE timestamp_us <= $as_of_us
                ORDER BY symbol, timestamp_us DESC
            ),
            adv AS (
                SELECT symbol, SUM(quote_volume) / 30.0 AS adv_30d_usdt
                FROM read_parquet($klines, hive_partitioning = true, union_by_name = true)
                WHERE timestamp_us BETWEEN $window_start AND $as_of_us
                GROUP BY symbol
            ),
            spreads AS (
                SELECT symbol,
                       MEDIAN((best_ask - best_bid)
                              / NULLIF((best_ask + best_bid) * 0.5, 0) * 10000.0)
                           AS median_spread_bps
                FROM read_parquet($books, hive_partitioning = true, union_by_name = true)
                WHERE timestamp_us BETWEEN $window_start AND $as_of_us
                GROUP BY symbol
            ),
            bars AS (
                SELECT symbol,
                       ((timestamp_us // $bar_us) * $bar_us + $bar_us) AS bar_close_us,
                       LAST(close ORDER BY timestamp_us) AS bar_close_price
                FROM read_parquet($klines, hive_partitioning = true, union_by_name = true)
                WHERE timestamp_us BETWEEN $window_start AND $as_of_us
                GROUP BY symbol, bar_close_us
            ),
            rets AS (
                SELECT symbol,
                       LN(bar_close_price / NULLIF(LAG(bar_close_price) OVER w, 0)) AS log_ret
                FROM bars
                WINDOW w AS (PARTITION BY symbol ORDER BY bar_close_us)
            ),
            vols AS (
                SELECT symbol, STDDEV(log_ret) AS bar_volatility_pct
                FROM rets WHERE log_ret IS NOT NULL GROUP BY symbol
            )
            SELECT d.symbol, d.min_notional_usdt, d.step_size, d.tick_size,
                   m.mark_price, a.adv_30d_usdt, s.median_spread_bps, v.bar_volatility_pct
            FROM dedup d
            JOIN marks m ON m.symbol = d.symbol
            JOIN adv a ON a.symbol = d.symbol
            JOIN spreads s ON s.symbol = d.symbol
            JOIN vols v ON v.symbol = d.symbol
            ORDER BY d.symbol
            """,
            {
                "info": info_path,
                "marks": marks_glob,
                "klines": klines_glob,
                "books": books_glob,
                "as_of_us": as_of_us,
                "window_start": window_start,
                "bar_us": bar_us,
            },
        ).fetchall()
    finally:
        con.close()

    specs: list[ExchangeContractSpec] = []
    for symbol, min_notional, step_size, tick_size, mark, adv, spread, vol in rows:
        if None in (min_notional, step_size, tick_size, mark, adv, spread, vol):
            raise ValueError(
                f"Incomplete contract spec for {symbol!r}: missing physical/market fields; "
                "refusing to fabricate contract physics."
            )
        specs.append(
            ExchangeContractSpec(
                symbol=str(symbol),
                min_notional_usdt=float(min_notional),
                step_size=float(step_size),
                tick_size=float(tick_size),
                mark_price_usdt=float(mark),
                median_spread_bps=float(spread),
                bar_volatility_pct=float(vol),
                adv_30d_usdt=float(adv),
            )
        )
    if not specs:
        raise ValueError("No TRADING perpetual contracts with complete specs in lakehouse.")
    return specs
