"""Point-in-Time ETL for Brazilian macro benchmarks (Tesouro Selic, SGS 11, SGS 432)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import polars as pl
import structlog

from strategy_finder.etl.lakehouse_writer import AtomicParquetWriter

logger = structlog.get_logger(__name__)


def compute_tesouro_selic_net_return(
    pu_compra_inicial: float,
    pu_venda_atual: float,
    elapsed_days: int,
) -> float:
    """Compute net BRL return of Tesouro Selic after B3 custody (0.20% p.a.) and IR."""
    if pu_compra_inicial <= 0.0 or elapsed_days <= 0:
        return 0.0
    gross_ret = (pu_venda_atual / pu_compra_inicial) - 1.0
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
    """Builds TESOURO_SELIC_NET_BRL, SELIC_EFFECTIVE_BRL (SGS 11) and SELIC_TARGET_BRL (SGS 432)."""

    BCB_SGS_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series_id}/dados"
    TESOURO_CSV_URL = (
        "https://www.tesourotransparente.gov.br/ckan/dataset/"
        "df56aa42-484a-4a59-8184-7676580c81e3/resource/"
        "796d2059-14e9-44e3-80c9-2d9e30b405c1/download/PrecoTaxaTesouroDireto.csv"
    )

    def __init__(
        self,
        lakehouse_root: Path,
        timeout_sec: float = 45.0,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.root = lakehouse_root / "curated_pit" / "macro_brl"
        self._timeout = timeout_sec
        self._transport = http_transport

    async def build_and_persist_benchmarks(
        self,
        start_date: date,
        end_date: date,
        reference_lft_maturity: date = date(2029, 3, 1),
    ) -> dict[str, str]:
        sgs_11 = await self._fetch_bcb_sgs_series(
            11, start_date, end_date, "selic_effective_daily_pct"
        )
        sgs_432 = await self._fetch_bcb_sgs_series(
            432, start_date, end_date, "selic_target_annual_pct"
        )
        lft = await self._fetch_tesouro_selic_pu(start_date, end_date, reference_lft_maturity)

        joined = (
            lft.join(sgs_11, on="date_ref", how="left")
            .join(sgs_432, on="date_ref", how="left")
            .sort("date_ref")
            .with_columns(
                pl.col("selic_effective_daily_pct").forward_fill().fill_null(0.0),
                pl.col("selic_target_annual_pct").forward_fill().fill_null(0.0),
            )
        )
        if joined.is_empty():
            raise RuntimeError("No Tesouro Selic rows for the requested window.")

        pu0 = float(joined["pu_compra_manha"][0])
        d0 = joined["date_ref"][0]
        enriched = (
            joined.with_columns(
                (pl.col("date_ref") - pl.lit(d0)).dt.total_days().alias("elapsed_days"),
                (pl.col("pu_venda_manha") / pl.lit(pu0) - 1.0).alias("gross_mtm_return"),
            )
            .with_columns(
                # Single custody source of truth: linear 0.20% p.a. pro-rata,
                # identical to compute_tesouro_selic_net_return (tested helper).
                (0.0020 * (pl.col("elapsed_days") / 365.25)).alias("b3_custody_drag"),
                pl.when(pl.col("elapsed_days") <= 180)
                .then(0.225)
                .when(pl.col("elapsed_days") <= 360)
                .then(0.200)
                .when(pl.col("elapsed_days") <= 720)
                .then(0.175)
                .otherwise(0.150)
                .alias("ir_tax_rate"),
            )
            .with_columns(
                (
                    (pl.col("gross_mtm_return") - pl.col("b3_custody_drag")).clip(lower_bound=0.0)
                    * pl.col("ir_tax_rate")
                ).alias("ir_tax_drag")
            )
            .with_columns(
                (
                    pl.col("gross_mtm_return") - pl.col("b3_custody_drag") - pl.col("ir_tax_drag")
                ).alias("tesouro_selic_net_brl_cum_return"),
                (pl.col("date_ref").cast(pl.Datetime("us", "UTC")) + pl.duration(hours=13))
                .dt.epoch("us")
                .alias("timestamp_us"),
                (pl.col("date_ref").cast(pl.Datetime("us", "UTC")) + pl.duration(hours=21))
                .dt.epoch("us")
                .alias("available_at_us"),
            )
            .with_columns(pl.col("date_ref").dt.year().alias("_year"))
        )

        hashes: dict[str, str] = {}
        for (yr,), part in enriched.group_by(["_year"], maintain_order=True):
            clean = part.drop("_year")
            target = self.root / f"dataset=TESOURO_SELIC_NET_BRL/year={yr:04d}" / "rates.parquet"
            sha = AtomicParquetWriter.write_sorted(clean, target)
            hashes[f"TESOURO_SELIC_NET_BRL:{yr:04d}"] = sha
            logger.info(
                "brl_macro_partition_written",
                dataset="TESOURO_SELIC_NET_BRL",
                year=yr,
                sha256=sha[:12],
            )

        # Separate PiT series with their own availability rules (docs/10 §1):
        # SGS 11 effective rate is known at 21:00 UTC of D; the SGS 432 target
        # is decided the night of D-1 and effective at 00:00 UTC of D.  The
        # joined TESOURO row above therefore stamps available_at_us = 21:00
        # (the latest component), never the 13:00 PU time alone.
        for dataset, frame_src, _value_col, avail_hours in (
            ("SELIC_EFFECTIVE_BRL", sgs_11, "selic_effective_daily_pct", 21),
            ("SELIC_TARGET_BRL", sgs_432, "selic_target_annual_pct", 0),
        ):
            if frame_src.is_empty():
                continue
            series = frame_src.with_columns(
                pl.col("date_ref")
                .cast(pl.Datetime("us", "UTC"))
                .dt.epoch("us")
                .alias("timestamp_us"),
                (pl.col("date_ref").cast(pl.Datetime("us", "UTC")) + pl.duration(hours=avail_hours))
                .dt.epoch("us")
                .alias("available_at_us"),
                pl.col("date_ref").dt.year().alias("_year"),
            ).sort("timestamp_us")
            for (yr,), part in series.group_by(["_year"], maintain_order=True):
                clean = part.drop("_year")
                target = self.root / f"dataset={dataset}/year={yr:04d}" / "rates.parquet"
                sha = AtomicParquetWriter.write_sorted(clean, target)
                hashes[f"{dataset}:{yr:04d}"] = sha
                logger.info(
                    "brl_macro_partition_written", dataset=dataset, year=yr, sha256=sha[:12]
                )
        return hashes

    async def _fetch_bcb_sgs_series(
        self,
        series_id: int,
        start_date: date,
        end_date: date,
        output_col: str,
    ) -> pl.DataFrame:
        params = {
            "formato": "json",
            "dataInicial": start_date.strftime("%d/%m/%Y"),
            "dataFinal": end_date.strftime("%d/%m/%Y"),
        }
        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            resp = await client.get(self.BCB_SGS_URL.format(series_id=series_id), params=params)
            resp.raise_for_status()
            records = resp.json()
        df = pl.DataFrame(records)
        return df.select(
            pl.col("data").str.to_date("%d/%m/%Y").alias("date_ref"),
            pl.col("valor").cast(pl.Float64).alias(output_col),
        )

    async def _fetch_tesouro_selic_pu(
        self,
        start_date: date,
        end_date: date,
        maturity_date: date,
    ) -> pl.DataFrame:
        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            resp = await client.get(self.TESOURO_CSV_URL)
            resp.raise_for_status()
        raw = pl.read_csv(resp.content, separator=";", decimal_comma=True)
        return (
            raw.filter(
                (pl.col("Tipo Titulo") == "Tesouro Selic")
                & (pl.col("Data Vencimento").str.to_date("%d/%m/%Y") == maturity_date)
            )
            .with_columns(pl.col("Data Base").str.to_date("%d/%m/%Y").alias("date_ref"))
            .filter(pl.col("date_ref").is_between(start_date, end_date))
            .select(
                pl.col("date_ref"),
                pl.col("PU Compra Manha").cast(pl.Float64).alias("pu_compra_manha"),
                pl.col("PU Venda Manha").cast(pl.Float64).alias("pu_venda_manha"),
            )
            .sort("date_ref")
        )
