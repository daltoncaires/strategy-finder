"""Per-contract spec loader over a synthetic PiT lakehouse (fail-closed paths)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from strategy_finder.adapters.contract_specs import load_exchange_contract_specs

_MIN_US = 60_000_000
_T0 = 1_767_225_600_000_000


def _write_lakehouse(
    root: Path,
    *,
    info_symbol: str = "BTCUSDT",
    market_symbol: str = "BTCUSDT",
    mark_price: float | None = 100.0,
    with_filters: bool = True,
) -> None:
    base = root / "curated_pit" / "exchange=binance_usdm"
    info_cols: dict[str, list[object]] = {
        "symbol": [info_symbol],
        "status": ["TRADING"],
        "contract_type": ["PERPETUAL"],
        "ingested_at_us": [_T0],
    }
    if with_filters:
        info_cols.update({"min_notional_usdt": [5.0], "step_size": [0.001], "tick_size": [0.1]})
    info_path = (
        base / "dataset=exchange_info" / "snapshot_date=2026-01-01" / "exchange_info.parquet"
    )
    info_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(info_cols).write_parquet(info_path)

    n_bars = 3 * 24 * 60
    ts = [_T0 + i * _MIN_US for i in range(n_bars)]
    close = [100.0 + (i % 10) * 0.1 for i in range(n_bars)]

    def _write(dataset: str, frame: pl.DataFrame) -> None:
        path = (
            base
            / f"dataset={dataset}"
            / f"symbol={market_symbol}"
            / "year=2026"
            / "month=01"
            / "part.parquet"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)

    _write(
        "klines_1m",
        pl.DataFrame(
            {
                "symbol": [market_symbol] * n_bars,
                "timestamp_us": ts,
                "close": close,
                "quote_volume": [1000.0] * n_bars,
            }
        ),
    )
    marks_ts = ts[::60]
    _write(
        "mark_index_1m",
        pl.DataFrame(
            {
                "symbol": [market_symbol] * len(marks_ts),
                "timestamp_us": marks_ts,
                "mark_price": pl.Series([mark_price] * len(marks_ts), dtype=pl.Float64),
            }
        ),
    )
    _write(
        "book_ticker",
        pl.DataFrame(
            {
                "symbol": [market_symbol] * len(marks_ts),
                "timestamp_us": marks_ts,
                "best_bid": [99.9] * len(marks_ts),
                "best_ask": [100.1] * len(marks_ts),
            }
        ),
    )


def test_load_exchange_contract_specs_from_lakehouse(tmp_path: Path) -> None:
    _write_lakehouse(tmp_path)

    specs = load_exchange_contract_specs(tmp_path, "5m")

    assert len(specs) == 1
    spec = specs[0]
    assert spec.symbol == "BTCUSDT"
    assert spec.min_notional_usdt == 5.0
    assert spec.step_size == 0.001
    assert spec.tick_size == 0.1
    assert spec.mark_price_usdt == 100.0
    assert spec.adv_30d_usdt == pytest.approx(1000.0 * 3 * 24 * 60 / 30.0)
    assert spec.median_spread_bps == pytest.approx((100.1 - 99.9) / 100.0 * 10_000.0)
    assert spec.bar_volatility_pct > 0.0


def test_loader_rejects_unsupported_cadence(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported cadence"):
        load_exchange_contract_specs(tmp_path, "7m")


def test_loader_requires_exchange_info_snapshot(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No exchange_info snapshot"):
        load_exchange_contract_specs(tmp_path, "5m")


def test_loader_requires_filter_columns(tmp_path: Path) -> None:
    _write_lakehouse(tmp_path, with_filters=False)
    with pytest.raises(ValueError, match="lacks contract filter columns"):
        load_exchange_contract_specs(tmp_path, "5m")


def test_loader_rejects_incomplete_spec_null_mark(tmp_path: Path) -> None:
    _write_lakehouse(tmp_path, mark_price=None)
    with pytest.raises(ValueError, match="Incomplete contract spec"):
        load_exchange_contract_specs(tmp_path, "5m")


def test_loader_requires_complete_specs_present(tmp_path: Path) -> None:
    _write_lakehouse(tmp_path, info_symbol="BTCUSDT", market_symbol="ETHUSDT")
    with pytest.raises(ValueError, match="No TRADING perpetual contracts"):
        load_exchange_contract_specs(tmp_path, "5m")


def test_loader_rejects_empty_klines_partitions(tmp_path: Path) -> None:
    _write_lakehouse(tmp_path)
    klines = (
        tmp_path
        / "curated_pit"
        / "exchange=binance_usdm"
        / "dataset=klines_1m"
        / "symbol=BTCUSDT"
        / "year=2026"
        / "month=01"
        / "part.parquet"
    )
    pl.DataFrame(
        {"symbol": [], "timestamp_us": [], "close": [], "quote_volume": []},
        schema={
            "symbol": pl.Utf8,
            "timestamp_us": pl.Int64,
            "close": pl.Float64,
            "quote_volume": pl.Float64,
        },
    ).write_parquet(klines)

    with pytest.raises(ValueError, match="No klines_1m partitions"):
        load_exchange_contract_specs(tmp_path, "5m")
