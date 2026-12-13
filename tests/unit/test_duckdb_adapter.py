"""DuckDB PiT adapter: rolling universe and ASOF-aligned panel."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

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


def test_panel_resamples_1m_klines_to_5m(tmp_path: Path) -> None:
    _build_lakehouse(tmp_path)
    lake = DuckDBParquetLakehouse(tmp_path)

    panel = lake.load_point_in_time_panel(
        symbols=["BTCUSDT"],
        cadence="5m",
        start_utc=BASE,
        end_utc=BASE + timedelta(minutes=99),
        decision_offset_ms=150,
    ).collect()

    assert panel.height == 20
    first = panel.row(0, named=True)
    assert first["timestamp_us"] == int((BASE + timedelta(minutes=5)).timestamp() * 1_000_000)
    assert first["open"] == pytest.approx(100.0)
    assert first["close"] == pytest.approx(100.04)
    assert first["volume"] == pytest.approx(25.0)
    assert (panel["available_at_us"] <= panel["decision_time_us"]).all()


def test_panel_uses_index_price_when_available(tmp_path: Path) -> None:
    _build_lakehouse(tmp_path)
    ts = np.array(
        [int((BASE + timedelta(minutes=i)).timestamp() * 1_000_000) for i in range(100)],
        dtype=np.int64,
    )
    close = 100.0 + np.arange(100) * 0.01
    _write(
        tmp_path,
        "index_1m",
        pl.DataFrame(
            {
                "timestamp_us": ts,
                "available_at_us": ts + 50_000,
                "symbol": ["BTCUSDT"] * 100,
                "index_price": close + 0.5,
                "index_high": close * 1.001 + 0.5,
                "index_low": close * 0.999 + 0.5,
            }
        ),
    )
    lake = DuckDBParquetLakehouse(tmp_path)
    panel = lake.load_point_in_time_panel(
        ["BTCUSDT"], "1m", BASE, BASE + timedelta(minutes=99), 150
    ).collect()

    assert panel["index_price"][0] == pytest.approx(100.5)
    assert (panel["index_price"] - panel["mark_price"]).abs().max() == pytest.approx(0.5)


def test_panel_aggregates_external_liquidations_per_bar(tmp_path: Path) -> None:
    _build_lakehouse(tmp_path)
    base_us = int(BASE.timestamp() * 1_000_000)
    _write(
        tmp_path,
        "liquidations",
        pl.DataFrame(
            {
                "timestamp_us": [base_us + 30_000_000, base_us + 40_000_000],
                "available_at_us": [base_us + 30_050_000, base_us + 40_050_000],
                "symbol": ["BTCUSDT", "BTCUSDT"],
                "side": ["BUY", "SELL"],
                "price": [100.0, 100.0],
                "qty": [2.0, 1.0],
                "notional_usdt": [200.0, 100.0],
            }
        ),
    )
    lake = DuckDBParquetLakehouse(tmp_path)
    panel = lake.load_point_in_time_panel(
        ["BTCUSDT"], "1m", BASE, BASE + timedelta(minutes=99), 150
    ).collect()

    assert panel["liquidation_buy_usdt"].sum() == pytest.approx(200.0)
    assert panel["liquidation_sell_usdt"].sum() == pytest.approx(100.0)


def _spec(min_age_days: int) -> UniverseFilterSpec:
    return UniverseFilterSpec(
        min_adv_30d_usdt=1e6,
        max_spread_bps=5.0,
        min_depth_10bps_usdt=1e5,
        min_listing_age_days=min_age_days,
        max_assets=5,
    )


def test_universe_falls_back_to_first_kline_age(tmp_path: Path) -> None:
    _build_lakehouse(tmp_path)
    lake = DuckDBParquetLakehouse(tmp_path)

    as_of = BASE + timedelta(days=2)
    assert lake.resolve_rolling_universe(as_of, _spec(2)) == ["BTCUSDT"]
    assert lake.resolve_rolling_universe(as_of, _spec(3)) == []


def test_universe_prefers_exchange_info_onboard_date(tmp_path: Path) -> None:
    _build_lakehouse(tmp_path)
    onboard = int((BASE + timedelta(days=1)).timestamp() * 1_000_000)
    _write(
        tmp_path,
        "exchange_info",
        pl.DataFrame(
            {
                "symbol": ["BTCUSDT"],
                "onboard_date_us": [onboard],
                "status": ["TRADING"],
                "contract_type": ["PERPETUAL"],
                "quote_asset": ["USDT"],
                "ingested_at_us": [onboard + 1_000_000],
            }
        ),
    )
    lake = DuckDBParquetLakehouse(tmp_path)

    # first_seen (BASE) would pass a 2-day filter, but exchangeInfo says 1 day.
    as_of = BASE + timedelta(days=2)
    assert lake.resolve_rolling_universe(as_of, _spec(2)) == []
    assert lake.resolve_rolling_universe(as_of, _spec(1)) == ["BTCUSDT"]


def test_duckdb_connection_honours_resource_knobs(tmp_path: Path) -> None:
    lake = DuckDBParquetLakehouse(
        tmp_path, memory_limit="1GB", threads=2, preserve_insertion_order=True
    )
    with lake._connect() as con:
        threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
        memory = con.execute("SELECT current_setting('memory_limit')").fetchone()[0]

    assert int(threads) == 2
    # DuckDB normalises 1GB to just under 1 GiB of usable memory.
    assert memory.endswith(("MiB", "GiB"))


def test_panel_without_metrics_dataset_yields_null_open_interest(tmp_path: Path) -> None:
    # Binance Vision has no monthly ``metrics`` archive, so a real panel may lack
    # the dataset entirely. The conditional ``oi`` CTE must still produce the
    # column (all nulls) instead of failing the query.
    _build_lakehouse(tmp_path)
    metrics_dir = (
        tmp_path
        / "curated_pit"
        / "exchange=binance_usdm"
        / "dataset=metrics"
    )
    for parquet in metrics_dir.glob("**/*.parquet"):
        parquet.unlink()

    lake = DuckDBParquetLakehouse(tmp_path)
    panel = lake.load_point_in_time_panel(
        ["BTCUSDT"], "1m", BASE, BASE + timedelta(minutes=99), 150
    ).collect()

    assert "open_interest_usdt" in panel.columns
    assert panel["open_interest_usdt"].null_count() == panel.height
    assert panel.height == 100


def test_panel_picks_the_last_quote_inside_each_bar(tmp_path: Path) -> None:
    _build_lakehouse(tmp_path)
    base_us = int(BASE.timestamp() * 1_000_000)
    offsets_s = [10, 100, 250, 299, 310]
    _write(
        tmp_path,
        "book_ticker",
        pl.DataFrame(
            {
                "timestamp_us": [base_us + s * 1_000_000 for s in offsets_s],
                "available_at_us": [base_us + s * 1_000_000 + 50_000 for s in offsets_s],
                "symbol": ["BTCUSDT"] * len(offsets_s),
                "best_bid": [100.0, 100.1, 100.2, 100.3, 100.4],
                "best_ask": [100.5, 100.6, 100.7, 100.8, 100.9],
                "depth_10bps_usdt": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        ),
    )
    lake = DuckDBParquetLakehouse(tmp_path)
    panel = lake.load_point_in_time_panel(
        ["BTCUSDT"], "5m", BASE, BASE + timedelta(minutes=99), 150
    ).collect()

    first = panel.row(0, named=True)
    # 299s is the newest quote still inside the first five-minute bar; the 310s
    # tick belongs to the next bar.
    assert first["best_bid"] == pytest.approx(100.3)
    assert first["best_ask"] == pytest.approx(100.8)
    assert first["depth_10bps_usdt"] == pytest.approx(4.0)
    assert first["available_at_us"] <= first["decision_time_us"]


def test_panel_prunes_unrequested_symbols(tmp_path: Path) -> None:
    _build_lakehouse(tmp_path)
    eth_path = (
        tmp_path
        / "curated_pit"
        / "exchange=binance_usdm"
        / "dataset=klines_1m"
        / "symbol=ETHUSDT"
        / "year=2025"
        / "month=01"
    )
    eth_path.mkdir(parents=True)
    ts = np.array(
        [int((BASE + timedelta(minutes=i)).timestamp() * 1_000_000) for i in range(10)],
        dtype=np.int64,
    )
    pl.DataFrame(
        {
            "timestamp_us": ts,
            "available_at_us": ts + 50_000,
            "symbol": ["ETHUSDT"] * 10,
            "open": np.full(10, 50.0),
            "high": np.full(10, 50.1),
            "low": np.full(10, 49.9),
            "close": np.full(10, 50.0),
            "volume": np.full(10, 1.0),
            "quote_volume": np.full(10, 50.0),
            "trade_count": np.full(10, 10, dtype=np.int32),
        }
    ).write_parquet(eth_path / "part-000.parquet")

    lake = DuckDBParquetLakehouse(tmp_path)
    panel = lake.load_point_in_time_panel(
        ["BTCUSDT"], "1m", BASE, BASE + timedelta(minutes=99), 150
    ).collect()

    assert panel.height == 100
    assert panel["symbol"].unique().to_list() == ["BTCUSDT"]


def test_load_panel_requires_at_least_one_symbol(tmp_path: Path) -> None:
    store = DuckDBParquetLakehouse(tmp_path)
    with pytest.raises(ValueError, match="at least one symbol"):
        store.load_point_in_time_panel(
            [], "5m", BASE, BASE + timedelta(minutes=99)
        )


def test_index_cte_aggregates_by_cadence_bar(tmp_path: Path) -> None:
    store = DuckDBParquetLakehouse(tmp_path)
    cte_5m = store._index_cte("5m", 300_000_000)
    assert "idx AS" in cte_5m and "index_price" in cte_5m
    cte_1m = store._index_cte("1m", 60_000_000)
    assert "index_1m" in cte_1m
