"""DuckDB PiT adapter: rolling universe and ASOF-aligned panel."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from strategy_finder.adapters.duckdb_parquet_store import (
    DuckDBParquetLakehouse,
    UniverseFilterSpec,
)

BASE = datetime(2025, 1, 1, tzinfo=UTC)


def _write(root: Path, dataset: str, df: pl.DataFrame) -> None:
    path = (
        root
        / "curated_pit"
        / "exchange=binance_usdm"
        / f"dataset={dataset}"
        / "symbol=BTCUSDT"
        / "year=2025"
        / "month=01"
    )
    path.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path / "part-000.parquet")


def _build_lakehouse(root: Path, n: int = 100) -> None:
    close_ms = np.array(
        [int((BASE + timedelta(minutes=i)).timestamp() * 1000) for i in range(n)],
        dtype=np.int64,
    )
    ts = close_ms * 1000
    close = 100.0 + np.arange(n) * 0.01

    _write(
        root,
        "klines_1m",
        pl.DataFrame(
            {
                "timestamp_us": ts,
                "available_at_us": ts + 50_000,
                "symbol": ["BTCUSDT"] * n,
                "open": close,
                "high": close * 1.001,
                "low": close * 0.999,
                "close": close,
                "volume": np.full(n, 5.0),
                "quote_volume": np.full(n, 500_000.0),
                "trade_count": np.full(n, 100, dtype=np.int32),
            }
        ),
    )
    _write(
        root,
        "mark_index_1m",
        pl.DataFrame(
            {
                "timestamp_us": ts,
                "available_at_us": ts + 50_000,
                "symbol": ["BTCUSDT"] * n,
                "mark_price": close,
                "mark_high": close * 1.001,
                "mark_low": close * 0.999,
            }
        ),
    )
    _write(
        root,
        "book_ticker",
        pl.DataFrame(
            {
                "timestamp_us": ts - 1_000,
                "available_at_us": ts + 50_000,
                "symbol": ["BTCUSDT"] * n,
                "best_bid": close - 0.01,
                "best_ask": close + 0.01,
                "depth_10bps_usdt": np.full(n, 250_000.0),
            }
        ),
    )
    fund_idx = np.arange(0, n, 8)
    _write(
        root,
        "funding",
        pl.DataFrame(
            {
                "timestamp_us": ts[fund_idx],
                "funding_timestamp_us": ts[fund_idx],
                "available_at_us": ts[fund_idx] + 100_000,
                "symbol": ["BTCUSDT"] * len(fund_idx),
                "funding_interval_hours": np.full(len(fund_idx), 8, dtype=np.int8),
                "last_funding_rate": np.full(len(fund_idx), 0.0001),
            }
        ),
    )
    _write(
        root,
        "metrics",
        pl.DataFrame(
            {
                "timestamp_us": ts - 2_000_000,
                "available_at_us": ts - 1_000_000,
                "symbol": ["BTCUSDT"] * n,
                "open_interest_usdt": np.full(n, 1e9),
            }
        ),
    )


def test_rolling_universe_and_pit_panel(tmp_path: Path) -> None:
    _build_lakehouse(tmp_path)
    lake = DuckDBParquetLakehouse(tmp_path)
    spec = UniverseFilterSpec(
        min_adv_30d_usdt=1e6,
        max_spread_bps=5.0,
        min_depth_10bps_usdt=1e5,
        min_listing_age_days=0,
        max_assets=5,
    )
    as_of = BASE + timedelta(days=2)
    assert lake.resolve_rolling_universe(as_of, spec) == ["BTCUSDT"]

    panel = lake.load_point_in_time_panel(
        symbols=["BTCUSDT"],
        cadence="1m",
        start_utc=BASE,
        end_utc=BASE + timedelta(minutes=99),
        decision_offset_ms=150,
    ).collect()

    for col in (
        "mark_price",
        "best_bid",
        "best_ask",
        "last_funding_rate",
        "is_funding_cut",
        "open_interest_usdt",
        "decision_time_us",
    ):
        assert col in panel.columns

    assert panel.height == 100
    assert (panel["available_at_us"] <= panel["decision_time_us"]).all()
    assert panel["best_bid"].null_count() == 0
    assert panel["is_funding_cut"].sum() > 0
