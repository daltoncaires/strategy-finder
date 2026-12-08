"""Point-in-Time ETL for Brazilian macro benchmarks (Tesouro Selic, SGS 11, SGS 432)."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from strategy_finder.etl.lakehouse_writer import AtomicParquetWriter


def compute_tesouro_selic_net_return(
    pu_compra_inicial: float,
    pu_venda_atual: float,
    elapsed_days: int,
) -> float:
    """Compute net BRL return of Tesouro Selic after B3 custody (0.20% p.a. / 365.25d) & IR."""
    if pu_compra_inicial <= 0.0 or elapsed_days <= 0:
        return 0.0
    gross_ret = (pu_venda_atual / pu_compra_inicial) - 1.0
    # B3 custody fee: 0.20% p.a. over calendar days (365.25)
    custody_fee = 0.0020 * (elapsed_days / 365.25)
    net_before_tax = gross_ret - custody_fee
    if net_before_tax <= 0.0:
        return net_before_tax

    if elapsed_days <= 180:
        ir_rate = 0.225
    elif elapsed_days <= 360:
        ir_rate = 0.200
    elif elapsed_days <= 720:
        ir_rate = 0.175
    else:
        ir_rate = 0.150
    return net_before_tax * (1.0 - ir_rate)


class BrazilianMacroBenchmarkETL:
    """Transforms Tesouro Direto and BCB SGS series into PiT Parquet."""

    def __init__(self, lakehouse_root: Path) -> None:
        self.root = lakehouse_root / "curated_pit" / "macro_brl"

    def ingest_tesouro_selic(self, df_raw: pl.DataFrame, year: int) -> str:
        """Normalize Tesouro Direto CSV columns (no tilde) and write PiT Parquet."""
        df = df_raw.rename(
            {
                "PU Compra Manha": "pu_compra_manha",
                "PU Venda Manha": "pu_venda_manha",
            }
        )
        return AtomicParquetWriter.write_sorted(
            df, self.root / f"dataset=TESOURO_SELIC_NET_BRL/year={year}/part-000.parquet"
        )
