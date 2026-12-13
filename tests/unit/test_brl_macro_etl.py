"""BRL macro ETL tests driven by an in-process httpx.MockTransport."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import polars as pl
import pytest

from strategy_finder.etl.brl_macro_etl import (
    BrazilianMacroBenchmarkETL,
    compute_tesouro_selic_net_return,
)

TESOURO_CSV = (
    "Tipo Titulo;Data Vencimento;Data Base;PU Compra Manha;PU Venda Manha\n"
    "Tesouro Selic;01/03/2029;02/01/2026;100,00;100,10\n"
    "Tesouro Selic;01/03/2029;05/01/2026;100,00;100,50\n"
    "Tesouro IPCA+;01/03/2029;05/01/2026;2000,00;2010,00\n"
)

SGS_11 = [
    {"data": "02/01/2026", "valor": "0.0525"},
    {"data": "05/01/2026", "valor": "0.0526"},
]
SGS_432 = [
    {"data": "02/01/2026", "valor": "15.0"},
    {"data": "05/01/2026", "valor": "15.0"},
]


def _handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "api.bcb.gov.br" in url:
        if "sgs.11" in url:
            return httpx.Response(200, json=SGS_11)
        if "sgs.432" in url:
            return httpx.Response(200, json=SGS_432)
        return httpx.Response(404)
    if "tesourotransparente.gov.br" in url:
        return httpx.Response(200, content=TESOURO_CSV.encode("utf-8"))
    return httpx.Response(404)


def _etl(tmp_path: Path) -> BrazilianMacroBenchmarkETL:
    return BrazilianMacroBenchmarkETL(tmp_path, http_transport=httpx.MockTransport(_handler))


async def test_builds_tesouro_partition_with_macro_joins(tmp_path: Path) -> None:
    hashes = await _etl(tmp_path).build_and_persist_benchmarks(date(2026, 1, 1), date(2026, 1, 31))

    assert set(hashes) == {
        "TESOURO_SELIC_NET_BRL:2026",
        "SELIC_EFFECTIVE_BRL:2026",
        "SELIC_TARGET_BRL:2026",
    }
    target = (
        tmp_path
        / "curated_pit"
        / "macro_brl"
        / "dataset=TESOURO_SELIC_NET_BRL"
        / "year=2026"
        / "rates.parquet"
    )
    assert target.exists()

    frame = pl.read_parquet(target)
    assert frame.height == 2
    assert frame["selic_effective_daily_pct"].to_list() == pytest.approx([0.0525, 0.0526])
    assert frame["selic_target_annual_pct"].to_list() == pytest.approx([15.0, 15.0])
    assert frame["elapsed_days"].to_list() == [0, 3]
    assert frame["timestamp_us"].dtype == pl.Int64


async def test_missing_tesouro_rows_raise(tmp_path: Path) -> None:
    etl = _etl(tmp_path)
    with pytest.raises(RuntimeError, match="No Tesouro Selic rows"):
        await etl.build_and_persist_benchmarks(
            date(2026, 1, 1),
            date(2026, 1, 31),
            reference_lft_maturity=date(2030, 1, 1),
        )


def test_net_return_zero_on_degenerate_inputs() -> None:
    assert compute_tesouro_selic_net_return(0.0, 100.0, 30) == 0.0
    assert compute_tesouro_selic_net_return(100.0, 100.0, 0) == 0.0


def test_net_return_returns_negative_gross_before_tax() -> None:
    result = compute_tesouro_selic_net_return(100.0, 99.0, 30)
    assert result == pytest.approx((99.0 / 100.0) - 1.0 - 0.0020 * (30 / 365.25))


@pytest.mark.parametrize(
    ("elapsed_days", "ir_rate"),
    [(90, 0.225), (300, 0.200), (500, 0.175), (900, 0.150)],
)
def test_net_return_applies_ir_brackets(elapsed_days: int, ir_rate: float) -> None:
    pu0, pu1 = 100.0, 200.0
    custody = 0.0020 * (elapsed_days / 365.25)
    expected = (pu1 / pu0 - 1.0 - custody) * (1.0 - ir_rate)
    assert compute_tesouro_selic_net_return(pu0, pu1, elapsed_days) == pytest.approx(expected)
