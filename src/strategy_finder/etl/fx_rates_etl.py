"""Point-in-Time FX and funding benchmarks: BCB PTAX and FRED SOFR."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import structlog

from strategy_finder.etl.lakehouse_writer import AtomicParquetWriter

logger = structlog.get_logger(__name__)


def _year_partition(root: Path, dataset: str, year: int) -> Path:
    return root / f"dataset={dataset}" / f"year={year:04d}" / "rates.parquet"


class BrazilianFxRatesETL:
    """Builds PTAX_USDBRL (BCB Olinda) and SOFR (FRED) PiT partitions."""

    PTAX_URL = (
        "https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata/"
        "CotacaoDolarPeriodo(dataInicial=@dataInicial,dataFinalCotacao=@dataFinalCotacao)"
    )
    SOFR_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR"

    def __init__(
        self,
        lakehouse_root: Path,
        timeout_sec: float = 45.0,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.root = lakehouse_root / "curated_pit" / "macro_brl"
        self._timeout = timeout_sec
        self._transport = http_transport

    async def build_and_persist(self, start_date: date, end_date: date) -> dict[str, str]:
        ptax = await self._fetch_ptax(start_date, end_date)
        sofr = await self._fetch_sofr(start_date, end_date)
        hashes: dict[str, str] = {}
        for dataset, frame in (("PTAX_USDBRL", ptax), ("SOFR", sofr)):
            if frame.is_empty():
                continue
            for (year,), part in frame.group_by(["year"], maintain_order=True):
                target = _year_partition(self.root, dataset, int(year))
                sha = AtomicParquetWriter.write_sorted(part.drop("year"), target)
                hashes[f"{dataset}:{int(year)}"] = sha
                logger.info(
                    "fx_partition_written", dataset=dataset, year=int(year), sha256=sha[:12]
                )
        return hashes

    async def _fetch_ptax(self, start_date: date, end_date: date) -> pl.DataFrame:
        params = {
            "@dataInicial": f"'{start_date.strftime('%m-%d-%Y')}'",
            "@dataFinalCotacao": f"'{end_date.strftime('%m-%d-%Y')}'",
            "$format": "json",
            "$select": "cotacaoCompra,cotacaoVenda,dataHoraCotacao",
        }
        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            resp = await client.get(self.PTAX_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
        records = payload.get("value", []) if isinstance(payload, dict) else []
        if not records:
            return pl.DataFrame(
                schema={
                    "timestamp_us": pl.Int64,
                    "available_at_us": pl.Int64,
                    "ptax_bid": pl.Float64,
                    "ptax_ask": pl.Float64,
                    "year": pl.Int32,
                }
            )
        frame = (
            pl.DataFrame(records)
            .with_columns(
                pl.col("dataHoraCotacao")
                .str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=False)
                .dt.replace_time_zone(
                    "America/Sao_Paulo", ambiguous="earliest", non_existent="null"
                )
                .dt.convert_time_zone("UTC")
                .dt.epoch("us")
                .alias("timestamp_us"),
                pl.col("cotacaoCompra").cast(pl.Float64).alias("ptax_bid"),
                pl.col("cotacaoVenda").cast(pl.Float64).alias("ptax_ask"),
            )
            .drop_nulls("timestamp_us")
        )
        return (
            frame.with_columns(
                (pl.col("timestamp_us") + 300_000_000).alias("available_at_us"),
                pl.col("timestamp_us").cast(pl.Datetime("us", "UTC")).dt.year().alias("year"),
            )
            .select(
                "timestamp_us",
                "available_at_us",
                "ptax_bid",
                "ptax_ask",
                pl.col("year").cast(pl.Int32),
            )
            .sort("timestamp_us")
        )

    async def _fetch_sofr(self, start_date: date, end_date: date) -> pl.DataFrame:
        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            resp = await client.get(self.SOFR_URL)
            resp.raise_for_status()
        raw = pl.read_csv(resp.content)
        value_col = "SOFR" if "SOFR" in raw.columns else raw.columns[-1]
        date_col = "observation_date" if "observation_date" in raw.columns else raw.columns[0]
        frame = (
            raw.with_columns(
                pl.col(date_col).str.to_date("%Y-%m-%d", strict=False).alias("date_ref"),
                pl.col(value_col).cast(pl.Float64, strict=False).alias("sofr_rate"),
            )
            .drop_nulls(["date_ref", "sofr_rate"])
            .filter(pl.col("date_ref").is_between(start_date, end_date))
        )
        if frame.is_empty():
            return pl.DataFrame(
                schema={
                    "timestamp_us": pl.Int64,
                    "available_at_us": pl.Int64,
                    "sofr_rate": pl.Float64,
                    "year": pl.Int32,
                }
            )
        return (
            frame.with_columns(
                (pl.col("date_ref").cast(pl.Datetime("us", "UTC")).dt.epoch("us")).alias(
                    "timestamp_us"
                )
            )
            .with_columns(
                (pl.col("timestamp_us") + 86_400_000_000).alias("available_at_us"),
                pl.col("date_ref").dt.year().alias("year"),
            )
            .select(
                "timestamp_us",
                "available_at_us",
                "sofr_rate",
                pl.col("year").cast(pl.Int32),
            )
            .sort("timestamp_us")
        )


def _read_partition(
    root: Path, dataset: str, start_date: date, end_date: date
) -> pl.DataFrame | None:
    files = sorted((root / f"dataset={dataset}").glob("year=*/rates.parquet"))
    if not files:
        return None
    frame = pl.scan_parquet([str(f) for f in files]).collect()
    start_us = int(datetime.combine(start_date, datetime.min.time(), UTC).timestamp() * 1e6)
    end_us = int(
        datetime.combine(end_date + timedelta(days=1), datetime.min.time(), UTC).timestamp() * 1e6
    )
    filtered = frame.filter(
        pl.col("timestamp_us").is_between(start_us, end_us, closed="left")
    ).sort("timestamp_us")
    return filtered if not filtered.is_empty() else None


def load_macro_snapshot(
    lakehouse_root: Path | str, start_date: date, end_date: date
) -> dict[str, float] | None:
    """Load PIT FX, Tesouro Selic and SOFR inputs for the Stage 09 ledger."""
    root = Path(lakehouse_root) / "curated_pit" / "macro_brl"
    ptax = _read_partition(root, "PTAX_USDBRL", start_date, end_date)
    tesouro = _read_partition(root, "TESOURO_SELIC_NET_BRL", start_date, end_date)
    if ptax is None or tesouro is None:
        return None
    sofr = _read_partition(root, "SOFR", start_date, end_date)

    horizon_days = max(
        1,
        (tesouro["timestamp_us"][-1] - tesouro["timestamp_us"][0]) // 86_400_000_000,
    )
    selic_frame = _read_partition(root, "SELIC_EFFECTIVE_BRL", start_date, end_date)
    selic_source = (
        selic_frame
        if selic_frame is not None and "selic_effective_daily_pct" in selic_frame.columns
        else tesouro
    )
    selic_effective = float(
        (1.0 + selic_source["selic_effective_daily_pct"] / 100.0).product() - 1.0
    )
    snapshot: dict[str, Any] = {
        "usd_brl_entry_ask": float(ptax["ptax_ask"][0]),
        "usd_brl_exit_bid": float(ptax["ptax_bid"][-1]),
        "tesouro_selic_net_brl_return": float(tesouro["tesouro_selic_net_brl_cum_return"][-1]),
        "selic_effective_return": selic_effective,
        "horizon_years": float(horizon_days) / 365.25,
    }
    if sofr is not None:
        # Period return (docs/03 covered-parity ratio), NOT the last annualised
        # rate: compound each daily SOFR observation (ACT/365) over the gaps
        # between observations in the window.
        factor = 1.0
        prev_ts: int | None = None
        for ts_us, rate_pct in zip(
            sofr["timestamp_us"].to_list(), sofr["sofr_rate"].to_list(), strict=True
        ):
            gap_days = 1.0 if prev_ts is None else max(1.0, (ts_us - prev_ts) / 86_400_000_000)
            factor *= (1.0 + float(rate_pct) / 100.0) ** (gap_days / 365.0)
            prev_ts = int(ts_us)
        snapshot["sofr_return"] = factor - 1.0
    return snapshot
