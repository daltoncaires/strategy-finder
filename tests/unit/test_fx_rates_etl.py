"""PTAX/SOFR ETL and Stage 09 macro snapshot loading."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import polars as pl
import pytest

from strategy_finder.etl.fx_rates_etl import BrazilianFxRatesETL, load_macro_snapshot

PTAX_PAYLOAD = {
    "value": [
        {
            "cotacaoCompra": 5.10,
            "cotacaoVenda": 5.20,
            "dataHoraCotacao": "2024-01-02 13:00:00.0",
        },
        {
            "cotacaoCompra": 5.30,
            "cotacaoVenda": 5.40,
            "dataHoraCotacao": "2024-01-03 13:00:00.0",
        },
    ]
}
SOFR_CSV = "observation_date,SOFR\n2024-01-02,5.31\n2024-01-03,5.32\n"


def _transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if "olinda.bcb.gov.br" in str(request.url):
            return httpx.Response(200, json=PTAX_PAYLOAD)
        if "fredgraph.csv" in str(request.url):
            return httpx.Response(200, text=SOFR_CSV)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_build_and_persist_writes_ptax_and_sofr(tmp_path: Path) -> None:
    etl = BrazilianFxRatesETL(tmp_path, http_transport=_transport())

    hashes = asyncio.run(etl.build_and_persist(date(2024, 1, 1), date(2024, 1, 31)))

    assert set(hashes) == {"PTAX_USDBRL:2024", "SOFR:2024"}
    ptax_path = (
        tmp_path
        / "curated_pit"
        / "macro_brl"
        / "dataset=PTAX_USDBRL"
        / "year=2024"
        / "rates.parquet"
    )
    frame = pl.read_parquet(ptax_path)
    assert frame.height == 2
    assert frame["ptax_ask"][0] == pytest.approx(5.20)
    assert frame["available_at_us"][0] - frame["timestamp_us"][0] == 300_000_000


def test_empty_payloads_produce_no_partitions(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "olinda" in str(request.url):
            return httpx.Response(200, json={"value": []})
        return httpx.Response(200, text="observation_date,SOFR\n")

    etl = BrazilianFxRatesETL(tmp_path, http_transport=httpx.MockTransport(handler))

    hashes = asyncio.run(etl.build_and_persist(date(2024, 1, 1), date(2024, 1, 31)))

    assert hashes == {}
    assert not (tmp_path / "curated_pit" / "macro_brl").exists()


def test_http_error_propagates(tmp_path: Path) -> None:
    etl = BrazilianFxRatesETL(
        tmp_path, http_transport=httpx.MockTransport(lambda req: httpx.Response(500))
    )

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(etl.build_and_persist(date(2024, 1, 1), date(2024, 1, 31)))


def _write_macro(root: Path, dataset: str, frame: pl.DataFrame) -> None:
    target = root / "curated_pit" / "macro_brl" / f"dataset={dataset}" / "year=2024"
    target.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(target / "rates.parquet")


def _base_us(day: int) -> int:
    return int(datetime(2024, 1, day, tzinfo=UTC).timestamp() * 1_000_000)


def test_load_macro_snapshot_combines_sources(tmp_path: Path) -> None:
    _write_macro(
        tmp_path,
        "PTAX_USDBRL",
        pl.DataFrame(
            {
                "timestamp_us": [_base_us(2), _base_us(3)],
                "available_at_us": [_base_us(2) + 1, _base_us(3) + 1],
                "ptax_bid": [5.10, 5.30],
                "ptax_ask": [5.20, 5.40],
            }
        ),
    )
    _write_macro(
        tmp_path,
        "TESOURO_SELIC_NET_BRL",
        pl.DataFrame(
            {
                "timestamp_us": [_base_us(2), _base_us(3)],
                "available_at_us": [_base_us(2) + 1, _base_us(3) + 1],
                "selic_effective_daily_pct": [0.05, 0.05],
                "tesouro_selic_net_brl_cum_return": [0.0005, 0.001],
            }
        ),
    )
    _write_macro(
        tmp_path,
        "SOFR",
        pl.DataFrame(
            {
                "timestamp_us": [_base_us(2)],
                "available_at_us": [_base_us(2) + 1],
                "sofr_rate": [5.31],
            }
        ),
    )

    snapshot = load_macro_snapshot(tmp_path, date(2024, 1, 1), date(2024, 1, 31))

    assert snapshot is not None
    assert snapshot["usd_brl_entry_ask"] == pytest.approx(5.20)
    assert snapshot["usd_brl_exit_bid"] == pytest.approx(5.30)
    assert snapshot["tesouro_selic_net_brl_return"] == pytest.approx(0.001)
    # Period return: one daily observation of 5.31% p.a. compounds ACT/365
    # for one day — not the annualised rate itself.
    assert snapshot["sofr_return"] == pytest.approx((1.0531) ** (1 / 365.0) - 1.0)
    assert snapshot["horizon_years"] == pytest.approx(1 / 365.25)


def test_load_macro_snapshot_requires_ptax_and_tesouro(tmp_path: Path) -> None:
    assert load_macro_snapshot(tmp_path, date(2024, 1, 1), date(2024, 1, 31)) is None
