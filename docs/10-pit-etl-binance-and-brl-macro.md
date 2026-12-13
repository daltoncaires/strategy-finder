O pipeline de ingestão e normalização (*ETL Point-in-Time*) transforma fontes externas heterogêneas (arquivos ZIP da Binance Vision, API REST USDⓈ-M, API SGS do Banco Central e séries históricas do Tesouro Direto) em partições **Parquet v2 imutáveis, idempotentes e livres de *look-ahead***.

---

## 1. Regras de Disponibilidade Temporal (*Point-in-Time Stamping*)

Cada fonte possui uma latência física de publicação que deve ser explicitamente codificada em `available_at_us` antes da gravação no *lakehouse*:

| Fonte / Dataset | Chave Temporal do Evento (`timestamp_us`) | Regra de Disponibilidade (`available_at_us`) |
| --- | --- | --- |
| **`klines_1m` / `mark_index_1m**` | Fechamento da barra (`close_time_us`; a implementação usa o tempo de fechamento como `timestamp_us`, causal porque `available_at_us = close + 50ms` e o resample agrupa por `(ts // bar)`) | `close_time_us + 50_000` (50 ms após fechamento da vela). |
| **`funding`** | Instante do corte (`funding_time_us`: `00:00`, `08:00`, `16:00 UTC`) | `funding_time_us + 100_000` (taxa efetiva liquidada). |
| **`metrics` (Open Interest 5m)** | Timestamp do snapshot (`create_time_us`) | `create_time_us + 2_000_000` (latência real do endpoint `/futures/data/openInterestHist`). |
| **`SELIC_EFFECTIVE_BRL` (SGS 11)** | Data de referência ($D$) | Fechamento do dia útil $D$ (`21:00 UTC` de $D$). |
| **`SELIC_TARGET_BRL` (SGS 432)** | Data de vigência ($D$) | Decisão Copom publicada na noite de $D-1$ (`00:00 UTC` de $D$). |
| **`TESOURO_SELIC_NET_BRL`** | Data do PU de compra/venda ($D$) | Divulgação oficial do Tesouro Direto (`13:00 UTC` / `10:00 BRT` do dia útil $D$). |

---

## 2. Escritor Físico Parquet Otimizado (`src/strategy_finder/etl/lakehouse_writer.py`)

Este módulo encapsula as otimizações físicas exigidas: ordenação estrita `(timestamp_us ASC)`, **Parquet v2**, compressão **ZSTD (nível 4)**, codificação **`DELTA_BINARY_PACKED`** para colunas de tempo/IDs inteiros, **Page Index** habilitado e gravação atômica via arquivo temporário + SHA-256.

```python
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq


class AtomicParquetWriter:
    """
    Gravador físico determinístico para o Data Lakehouse.
    Aplica Parquet v2, ZSTD, DELTA_BINARY_PACKED em colunas monotônicas
    e escreva atômica com verificação de integridade SHA-256.
    """

    def __init__(
        self,
        lakehouse_root: Path,
        row_group_size: int = 150_000,
        zstd_level: int = 4,
    ) -> None:
        self._root = lakehouse_root.resolve()
        self._row_group_size = row_group_size
        self._zstd_level = zstd_level

    # NOTA (implementação): AtomicParquetWriter real é stateless —
    # `write_sorted(df, target) -> sha256` (sem construtor root/store_schema).
    def write_partition(
        self,
        df: pl.DataFrame,
        relative_partition_dir: str,
        filename: str = "part-000.parquet",
        sort_cols: list[str] | None = None,
        delta_encoded_cols: list[str] | None = None,
    ) -> tuple[Path, str]:
        """
        Ordena o DataFrame, aplica encodings físicos no PyArrow e persiste
        atomicamente no diretório Hive-partitioned. Retorna (caminho, sha256).
        """
        if df.is_empty():
            raise ValueError(f"Tentativa de gravar partição vazia em {relative_partition_dir}")

        order_cols = sort_cols or ["timestamp_us"]
        delta_cols = set(delta_encoded_cols or ["timestamp_us", "available_at_us"])

        # Ordenação física obrigatória para maximizar Page Index Min/Max pruning
        sorted_df = df.sort(order_cols)
        arrow_table: pa.Table = sorted_df.to_arrow()

        # Configura encoding por coluna (DELTA_BINARY_PACKED para inteiros monotônicos)
        column_encoding: dict[str, str] = {}
        use_dictionary: list[str] = []

        for field in arrow_table.schema:
            col_name = field.name
            if col_name in delta_cols and pa.types.is_integer(field.type):
                column_encoding[col_name] = "DELTA_BINARY_PACKED"
            elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                use_dictionary.append(col_name)

        target_dir = self._root / relative_partition_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        final_path = target_dir / filename

        # Escrita atômica em arquivo temporário no mesmo filesystem
        fd, tmp_name = tempfile.mkstemp(dir=target_dir, prefix=".tmp_", suffix=".parquet")
        os.close(fd)
        tmp_path = Path(tmp_name)

        try:
            pq.write_table(
                arrow_table,
                where=str(tmp_path),
                version="2.6",
                compression="ZSTD",
                compression_level=self._zstd_level,
                row_group_size=self._row_group_size,
                use_dictionary=use_dictionary,
                column_encoding=column_encoding,
                write_statistics=True,
                write_page_index=True,
                store_schema=True,
            )

            sha256_digest = self._compute_file_sha256(tmp_path)
            os.replace(tmp_path, final_path)
            return final_path, sha256_digest
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _compute_file_sha256(filepath: Path) -> str:
        hasher = hashlib.sha256()
        with filepath.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

```

---

## 3. Ingestor Histórico e Incremental Binance USDⓈ-M (`src/strategy_finder/etl/binance_usdm_etl.py`)

Baixa os arquivos mensais oficiais do repositório público `data.binance.vision` (sem consumir limites de rate-limit da API REST para histórico profundo) e aplica o carimbo *Point-in-Time* e tipagem compacta (`Float32` / `Int64`).

```python
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx
import polars as pl
import structlog

from strategy_finder.etl.lakehouse_writer import AtomicParquetWriter

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class PartitionManifestRecord:
    dataset: str
    symbol: str
    year: int
    month: int
    parquet_path: str
    sha256: str
    row_count: int


class BinanceUsdmVisionETL:
    """
    Pipeline ETL Point-in-Time para Binance USD-M Futures via data.binance.vision.
    Normaliza klines_1m, mark_index_1m, fundingRate e metrics (Open Interest).
    """

    BASE_VISION_URL = "https://data.binance.vision/data/futures/um/monthly"

    def __init__(
        self,
        writer: AtomicParquetWriter,
        http_timeout_sec: float = 60.0,
    ) -> None:
        self._writer = writer
        self._timeout = http_timeout_sec

    async def ingest_monthly_klines(
        self,
        symbol: str,
        year: int,
        month: int,
        is_mark_price: bool = False,
    ) -> PartitionManifestRecord:
        ym = f"{year:04d}-{month:02d}"
        folder = "markPriceKlines" if is_mark_price else "klines"
        dataset_name = "mark_index_1m" if is_mark_price else "klines_1m"
        url = f"{self.BASE_VISION_URL}/{folder}/{symbol}/1m/{symbol}-1m-{ym}.zip"

        raw_csv = await self._download_and_extract_csv(url)

        # Binance Vision inclui cabeçalho a partir de 2022; detecta dinamicamente
        first_line = raw_csv.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
        has_header = "open_time" in first_line

        col_names = [
            "open_time_ms",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time_ms",
            "quote_volume",
            "trade_count",
            "taker_buy_base_vol",
            "taker_buy_quote_vol",
            "ignore",
        ]

        df = pl.read_csv(
            io.BytesIO(raw_csv),
            has_header=has_header,
            new_columns=col_names,
            schema_overrides={
                "open_time_ms": pl.Int64,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Float64,
                "close_time_ms": pl.Int64,
                "quote_volume": pl.Float64,
                "trade_count": pl.Int64,
            },
        )

        # Carimbo Point-in-Time: dado disponível 50ms após o close_time da vela
        if is_mark_price:
            normalized = df.select([
                (pl.col("open_time_ms") * 1_000).alias("timestamp_us"),
                (pl.col("close_time_ms") * 1_000 + 50_000).alias("available_at_us"),
                pl.lit(symbol).alias("symbol"),
                pl.col("close").alias("mark_price"),
                pl.col("high").alias("mark_high"),
                pl.col("low").alias("mark_low"),
            ])
        else:
            normalized = df.select([
                (pl.col("open_time_ms") * 1_000).alias("timestamp_us"),
                (pl.col("close_time_ms") * 1_000 + 50_000).alias("available_at_us"),
                pl.lit(symbol).alias("symbol"),
                pl.col("open"),
                pl.col("high"),
                pl.col("low"),
                pl.col("close"),
                pl.col("volume"),
                pl.col("quote_volume"),
                pl.col("trade_count").cast(pl.Int32),
                pl.col("taker_buy_quote_vol").cast(pl.Float32),
            ])

        rel_dir = f"curated_pit/exchange=binance_usdm/dataset={dataset_name}/symbol={symbol}/year={year:04d}/month={month:02d}"
        out_path, sha256 = self._writer.write_partition(
            df=normalized,
            relative_partition_dir=rel_dir,
            sort_cols=["timestamp_us"],
            delta_encoded_cols=["timestamp_us", "available_at_us"],
        )

        logger.info(
            "binance_partition_ingested",
            dataset=dataset_name,
            symbol=symbol,
            period=ym,
            rows=normalized.height,
            sha256=sha256[:12],
        )

        return PartitionManifestRecord(
            dataset=dataset_name,
            symbol=symbol,
            year=year,
            month=month,
            parquet_path=str(out_path),
            sha256=sha256,
            row_count=normalized.height,
        )

    async def ingest_monthly_funding(
        self,
        symbol: str,
        year: int,
        month: int,
    ) -> PartitionManifestRecord:
        ym = f"{year:04d}-{month:02d}"
        url = f"{self.BASE_VISION_URL}/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
        raw_csv = await self._download_and_extract_csv(url)

        first_line = raw_csv.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
        has_header = "calc_time" in first_line

        df = pl.read_csv(
            io.BytesIO(raw_csv),
            has_header=has_header,
            new_columns=["calc_time_ms", "funding_interval_hours", "last_funding_rate"],
            schema_overrides={
                "calc_time_ms": pl.Int64,
                "funding_interval_hours": pl.Int32,
                "last_funding_rate": pl.Float64,
            },
        )

        normalized = df.select([
            (pl.col("calc_time_ms") * 1_000).alias("timestamp_us"),
            (pl.col("calc_time_ms") * 1_000).alias("funding_timestamp_us"),
            (pl.col("calc_time_ms") * 1_000 + 100_000).alias("available_at_us"),
            pl.lit(symbol).alias("symbol"),
            pl.col("funding_interval_hours").cast(pl.Int8),
            pl.col("last_funding_rate"),
        ])

        rel_dir = f"curated_pit/exchange=binance_usdm/dataset=funding/symbol={symbol}/year={year:04d}/month={month:02d}"
        out_path, sha256 = self._writer.write_partition(
            df=normalized,
            relative_partition_dir=rel_dir,
            sort_cols=["timestamp_us"],
            delta_encoded_cols=["timestamp_us", "funding_timestamp_us", "available_at_us"],
        )

        return PartitionManifestRecord(
            dataset="funding",
            symbol=symbol,
            year=year,
            month=month,
            parquet_path=str(out_path),
            sha256=sha256,
            row_count=normalized.height,
        )

    async def _download_and_extract_csv(self, url: str) -> bytes:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.get(url)
            resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                raise RuntimeError(f"Arquivo ZIP sem CSV interno: {url}")
            return zf.read(csv_names[0])

```

---

### 3.1 Uso do CLI e profundidade L2 (`--l2-depth-root`)

O `bookTicker` da Binance Vision expõe apenas L1 (melhor bid/ask). Para usar profundidade L2 real, informe um diretório Hive particionado com snapshots de livro:

```bash
strategy-finder etl-binance \
  --symbol BTCUSDT \
  --year 2026 \
  --month 12 \
  --lakehouse ./lakehouse \
  --l2-depth-root ./external_book_depth
```

Layout esperado (um Parquet por partição, mesma convenção do lakehouse):

```text
external_book_depth/
└── symbol=BTCUSDT/
    └── year=2026/
        └── month=12/
            └── part-000.parquet
```

Colunas obrigatórias do Parquet L2:

| Coluna | Tipo | Descrição |
| --- | --- | --- |
| `timestamp_us` | `Int64` | Instante do snapshot em microssegundos UTC |
| `symbol` | `Utf8` | Contrato USDⓈ-M (ex.: `BTCUSDT`) |
| `side` | `Utf8` | `BID` ou `ASK` |
| `price` | `Float64` | Preço do nível |
| `qty` | `Float64` | Quantidade do nível |

O ETL agrega o notional dentro de ±10 bps do mid (`compute_depth_10bps`/`aggregate_depth_10bps`) e faz `join_asof` retroativo por símbolo: cada evento `bookTicker` recebe o último snapshot L2 disponível. A coluna final `depth_10bps_usdt` é a mesma consumida pelo Estágio 07, e `depth_source` registra a origem:

- `L2_10BPS` — havia snapshot L2 até aquele instante;
- `L1_PROXY` — fallback `best_bid * best_bid_qty + best_ask * best_ask_qty`.

Sem `--l2-depth-root`, todas as linhas ficam em `L1_PROXY`. O `join_asof` não interpola: snapshots esparsos permanecem válidos até o próximo, então monitore a cadência da fonte L2. Uso programático:

```python
from pathlib import Path

from strategy_finder.etl.binance_usdm_etl import BinanceUsdmVisionETL
from strategy_finder.etl.book_depth import ParquetL2DepthSource

etl = BinanceUsdmVisionETL(
    Path("lakehouse"),
    l2_depth_source=ParquetL2DepthSource(Path("external_book_depth")),
)
```

### 3.2 Disponibilidade dos arquivos mensais na Binance Vision

Nem todo dataset existe para todo símbolo-mês. O `ingest_month` trata as fontes
em duas classes:

| Dataset | Classe | Comportamento em HTTP 404 |
| --- | --- | --- |
| `klines_1m`, `mark_index_1m`, `book_ticker` | obrigatório | aborta o símbolo-mês (`HTTPStatusError`) |
| `index_1m`, `funding`, `metrics` | opcional | registra `optional_dataset_missing` e segue |

Restrições verificadas contra o bucket (`data/futures/um/monthly`):

- **`bookTicker` mensal só existe de 2023-05 a 2024-04.** A partir de 2024-05 o
  arquivo mensal não é publicado (nem há versão diária), então uma campanha que
  dependa de `best_bid`/`best_ask` — o filtro de universo e o painel PiT — precisa
  ficar dentro dessa janela. O arquivo de **2024-04 está truncado**: cobre apenas
  2024-04-01 00:00–06:47 UTC, então o último mês utilizável termina em 2024-04-01.
- **`metrics` (open interest) não existe em granularidade mensal** para nenhum símbolo na Vision; o ETL tenta o arquivo mensal e, em 404, consolida os arquivos **diários** do mês (`um/daily/metrics/<SYMBOL>/<SYMBOL>-metrics-<YYYY-MM-DD>.zip`). **Nota:**
  símbolo; só há o arquivo diário. Sem o dataset, o painel emite
  `open_interest_usdt` nulo (o CTE `oi` é substituído por um conjunto vazio) e o
  `depth-coverage`/`incomplete` continuam válidos.
- Os `bookTicker` mensais são grandes (0,4–7 GB por símbolo-mês); planeje o
  backfill por universo pequeno e janela curta.

---

## 4. Ingestor dos Benchmarks Econômicos Brasileiros (`src/strategy_finder/etl/brl_macro_etl.py`)

Constrói as três séries de referência institucionais em BRL (`TESOURO_SELIC_NET_BRL`, `SELIC_EFFECTIVE_BRL` via **BCB SGS 11**, e `SELIC_TARGET_BRL` via **BCB SGS 432**), calculando o retorno líquido diário da LFT marcada a mercado com descontos reais de **custódia B3 (0,20% a.a.)** e **IR regressivo**.

```python
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import polars as pl
import structlog

from strategy_finder.etl.lakehouse_writer import AtomicParquetWriter

logger = structlog.get_logger(__name__)


class BrazilianMacroBenchmarkETL:
    """
    Ingere e normaliza Point-in-Time:
    1. SELIC_EFFECTIVE_BRL (BCB SGS 11 - taxa diária efetiva)
    2. SELIC_TARGET_BRL (BCB SGS 432 - meta Copom anualizada)
    3. TESOURO_SELIC_NET_BRL (Preços efetivos de compra/resgate LFT marcados a mercado,
       líquidos de custódia B3 0.20% a.a. e tabela regressiva de IR).
    """

    BCB_SGS_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series_id}/dados"
    TESOURO_CSV_URL = (
        "https://www.tesourotransparente.gov.br/ckan/dataset/"
        "df56aa42-484a-4a59-8184-7676580c81e3/resource/"
        "796d2059-14e9-44e3-80c9-2d9e30b405c1/download/PrecoTaxaTesouroDireto.csv"
    )

    def __init__(self, writer: AtomicParquetWriter, timeout_sec: float = 45.0) -> None:
        self._writer = writer
        self._timeout = timeout_sec

    async def build_and_persist_benchmarks(
        self,
        start_date: date,
        end_date: date,
        reference_lft_maturity: date = date(2029, 3, 1),
    ) -> dict[str, str]:
        sgs_11 = await self._fetch_bcb_sgs_series(11, start_date, end_date, "selic_effective_daily_pct")
        sgs_432 = await self._fetch_bcb_sgs_series(432, start_date, end_date, "selic_target_annual_pct")
        lft_df = await self._fetch_tesouro_selic_pu(start_date, end_date, reference_lft_maturity)

        # Une as séries por data de referência (date_ref)
        joined = (
            lft_df.join(sgs_11, on="date_ref", how="left")
            .join(sgs_432, on="date_ref", how="left")
            .sort("date_ref")
            .with_columns([
                pl.col("selic_effective_daily_pct").forward_fill().fill_null(0.0),
                pl.col("selic_target_annual_pct").forward_fill().fill_null(0.0),
            ])
        )

        # Calcula retorno bruto marcado a mercado via PU Compra (t0) -> PU Venda/Resgate (t)
        pu_compra_inicial = float(joined["pu_compra_manhã"][0])
        date_inicial = joined["date_ref"][0]

        enriched = (
            joined.with_columns([
                (pl.col("date_ref") - pl.lit(date_inicial)).dt.total_days().alias("elapsed_days"),
                (pl.col("pu_venda_manhã") / pl.lit(pu_compra_inicial) - 1.0).alias("gross_mtm_return"),
            ])
            .with_columns([
                # Taxa de custódia B3: 0.20% a.a. pro-rata die (base 252 dias úteis)
                (
                    (1.0 + 0.0020) ** (pl.col("elapsed_days") / 365.25) - 1.0
                ).alias("b3_custody_drag"),
                # Alíquota regressiva de IR conforme prazo corrido
                pl.when(pl.col("elapsed_days") <= 180)
                .then(0.225)
                .when(pl.col("elapsed_days") <= 360)
                .then(0.200)
                .when(pl.col("elapsed_days") <= 720)
                .then(0.175)
                .otherwise(0.150)
                .alias("ir_tax_rate"),
            ])
            .with_columns([
                (
                    (pl.col("gross_mtm_return") - pl.col("b3_custody_drag")).clip(lower_bound=0.0)
                    * pl.col("ir_tax_rate")
                ).alias("ir_tax_drag"),
            ])
            .with_columns([
                # Retorno líquido acumulado do Tesouro Selic em BRL
                (
                    pl.col("gross_mtm_return") - pl.col("b3_custody_drag") - pl.col("ir_tax_drag")
                ).alias("tesouro_selic_net_brl_cum_return"),
                # Timestamp UTC (13:00 UTC = divulgação oficial do Tesouro Direto)
                (
                    pl.col("date_ref").cast(pl.Datetime("us", "UTC"))
                    + pl.duration(hours=13)
                )
                .dt.epoch("us")
                .alias("timestamp_us"),
                (
                    pl.col("date_ref").cast(pl.Datetime("us", "UTC"))
                    + pl.duration(hours=13, minutes=5)
                )
                .dt.epoch("us")
                .alias("available_at_us"),
            ])
        )

        # Grava particionado por ano
        hashes: dict[str, str] = {}
        enriched_with_year = enriched.with_columns(pl.col("date_ref").dt.year().alias("_year"))

        for (yr,), part_df in enriched_with_year.group_by(["_year"], maintain_order=True):
            clean_df = part_df.drop("_year")
            out_path, sha256 = self._writer.write_partition(
                df=clean_df,
                relative_partition_dir=f"macro_benchmarks/brl_rates/year={yr:04d}",
                filename="rates.parquet",
                sort_cols=["timestamp_us"],
                delta_encoded_cols=["timestamp_us", "available_at_us"],
            )
            hashes[str(yr)] = sha256
            logger.info("brl_macro_partition_written", year=yr, path=str(out_path), sha256=sha256[:12])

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
        url = self.BCB_SGS_URL.format(series_id=series_id)

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            records = resp.json()

        df = pl.DataFrame(records)
        return df.select([
            pl.col("data").str.to_date("%d/%m/%Y").alias("date_ref"),
            pl.col("valor").cast(pl.Float64).alias(output_col),
        ])

    async def _fetch_tesouro_selic_pu(
        self,
        start_date: date,
        end_date: date,
        maturity_date: date,
    ) -> pl.DataFrame:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.get(self.TESOURO_CSV_URL)
            resp.raise_for_status()

        raw_df = pl.read_csv(
            resp.content,
            separator=";",
            decimal_comma=True,
        )

        return (
            raw_df.filter(
                (pl.col("Tipo Titulo") == "Tesouro Selic")
                & (pl.col("Data Vencimento").str.to_date("%d/%m/%Y") == maturity_date)
            )
            .with_columns(pl.col("Data Base").str.to_date("%d/%m/%Y").alias("date_ref"))
            .filter(pl.col("date_ref").is_between(start_date, end_date))
            .select([
                pl.col("date_ref"),
                pl.col("PU Compra Manha").cast(pl.Float64).alias("pu_compra_manhã"),
                pl.col("PU Venda Manha").cast(pl.Float64).alias("pu_venda_manhã"),
                pl.col("Taxa Compra Manha").cast(pl.Float64).alias("agio_compra_pct"),
                pl.col("Taxa Venda Manha").cast(pl.Float64).alias("agio_venda_pct"),
            ])
            .sort("date_ref")
        )

```

---

## 5. Garantias de Integridade do Data Lakehouse

* **Escrita Idempotente e Atômica:** Como `AtomicParquetWriter` grava em `.tmp_*.parquet` dentro do mesmo diretório Hive e executa `os.replace`, uma queda de energia ou interrupção de rede jamais deixa arquivos Parquet corrompidos no *lakehouse*.
* **Compressão e Pruning Máximos:** O uso combinado de `version="2.6"`, `compression="ZSTD"`, `column_encoding={"timestamp_us": "DELTA_BINARY_PACKED"}` e `write_page_index=True` permite que o `DuckDBParquetLakehouse` salte blocos inteiros sem descompactá-los durante consultas *ASOF* de longo prazo.
* **Linhagem Criptográfica:** Os hashes `sha256` devolvidos por `ingest_monthly_klines` e `build_and_persist_benchmarks` alimentam diretamente a árvore de Merkle gravada em `pit_dataset_snapshots.parquet_merkle_root` e `selic_benchmark_hash` no PostgreSQL.
* **Profundidade de Livro (L2 opcional, L1 como fallback):** `depth_10bps_usdt` pode ser calculado a partir de snapshots L2 externos via `L2DepthSource` — `ParquetL2DepthSource` lê partições Hive `symbol=/year=/month=` com colunas `timestamp_us, symbol, side, price, qty` e agrega o notional dentro de ±10 bps do mid. Sem fonte L2, o ETL usa o notional L1 (`best_bid * best_bid_qty + best_ask * best_ask_qty`) e grava `depth_source = 'L1_PROXY'`; com L2, grava `depth_source = 'L2_10BPS'`. O Estágio 07 consome o valor final como limite conservador de impacto.

---
## 6. Operação dos ETLs (backfill, listagem, câmbio e cobertura)

### 6.1 Backfill em lote (`etl-binance-backfill`)

`etl-binance` ingere um par símbolo-mês por invocação. Para popular o lakehouse inteiro use o backfill, que itera símbolos e meses, aplica *retry* exponencial em erros de rede e é idempotente por partição:

```bash
strategy-finder etl-binance-backfill \
  --start 2024-01 \
  --end 2024-12 \
  --symbols-file ./symbols.txt \
  --lakehouse ./lakehouse \
  --max-retries 3 \
  --retry-backoff-sec 2.0
```

* `--symbols` aceita CSV (`BTCUSDT,ETHUSDT`); `--symbols-file` lê um símbolo por linha e ignora `#` comentários. As duas fontes são unidas e deduplicadas.
* `--skip-existing` (padrão `true`) pula o mês quando `dataset=klines_1m/symbol=.../year=.../month=.../part-000.parquet` já existe. Use `--no-skip-existing` para forçar reingestão.
* A saída é um JSON com `symbols`, `months`, `ingested`, `skipped`, `failures`, `missing` e `incomplete`. `missing` lista os pares símbolo-mês sem partição `klines_1m`; `incomplete` lista os pares cuja contagem de linhas ficou abaixo de `--min-coverage` (padrão `0.95`) do esperado (`dias_no_mês × 1440` barras de 1m), com `rows`, `expected_rows` e `coverage`. Erros de rede (`httpx.HTTPError`) são repetidos até `max_retries` com espera `retry_backoff_sec * 2**attempt`; ao esgotar, o par vai para `failures` e o loop continua.
* O comando **não** aplica rate-limit próprio: a Binance Vision responde por arquivo estático e o backoff cobre apenas falhas transitórias. Para catálogos grandes, rode por faixas de meses e monitore `failures`.

### 6.2 Snapshot de listagem (`ingest-exchange-info`)

`resolve_rolling_universe` precisa da data real de listagem para não confundir "primeiro kline baixado" com "primeiro dia do contrato". O comando grava um snapshot de `exchangeInfo`:

```bash
strategy-finder ingest-exchange-info --lakehouse ./lakehouse --as-of 2026-12-08
```

Layout: `dataset=exchange_info/snapshot_date=YYYY-MM-DD/exchange_info.parquet`, com `symbol`, `onboard_date_us`, `status`, `contract_type`, `quote_asset` e `ingested_at_us`. Quando o dataset existe, o universo usa `onboard_date_us` e cai para o primeiro kline apenas se o símbolo não estiver no snapshot — o que remove o viés de seleção de depender de quais arquivos foram baixados. O filtro de idade continua sendo aplicado sobre `as_of_utc`, então snapshots antigos não introduzem *look-ahead*.

### 6.3 Câmbio e juros externos (`etl-fx`)

O duplo ledger BRL e o Gate 09 não podem usar taxa fixa. `etl-fx` baixa PTAX (BCB Olinda) e SOFR (FRED):

```bash
strategy-finder etl-fx --start 2024-01-01 --end 2024-12-31 --lakehouse ./lakehouse
```

Grava `dataset=PTAX_USDBRL/year=YYYY/rates.parquet` e `dataset=SOFR/year=YYYY/rates.parquet`. `load_macro_snapshot(lakehouse_root, start, end)` combina PTAX, Tesouro Selic e SOFR no dicionário aceito por `macro_overrides` do Estágio 09: `usd_brl_entry_ask`, `usd_brl_exit_bid`, `tesouro_selic_net_brl_return`, `selic_effective_return`, `horizon_years` e `sofr_return`. Com `derive_econ_from_sim: true`, esses valores substituem o bloco `econ` do YAML, e `usd_brl_entry_ask` também substitui `usd_brl_rate` como taxa inicial de microestrutura do Estágio 07. `usd_brl_rate` no YAML permanece como *fallback* quando não há partição PTAX no intervalo.

### 6.4 Índice, liquidações e cobertura de profundidade

* **Índice (`index_1m`)** — `etl-binance` também baixa `indexPriceKlines`, gravando `index_price/index_high/index_low`. O painel PiT usa `index_price` quando o dataset existe e cai para `mark_price` caso contrário, viabilizando `BASIS_CONVERGENCE`.
* **Liquidações (`liquidations`)** — a Binance Vision não publica histórico de liquidações. `--liquidations-root` aponta para um arquivo Hive externo (`symbol=/year=/month=`) com `timestamp_us, symbol, side, price, qty`; o ETL agrega notional por lado e grava `liquidation_buy_usdt`/`liquidation_sell_usdt`, viabilizando `LIQUIDATION_CASCADE`. Sem a fonte, o painel traz zeros explícitos — a família não deve ser aprovada nesse cenário.
* **Cobertura (`depth-coverage`)** — `strategy-finder depth-coverage --lakehouse ./lakehouse` retorna `rows`, `l2_rows`, `l1_rows` e `l2_share` a partir de `depth_source`. Rode antes de aprovar campanhas de microestrutura.

**Limitação material:** sem `--l2-depth-root`, todo `depth_10bps_usdt` é `L1_PROXY`, ou seja, apenas o notional no melhor bid/ask. O impacto de mercado para ordens maiores é **subestimado**, e o Estágio 07 trata esse valor como piso conservador de liquidez, não como profundidade executável. `l2_share` abaixo de ~0.9 significa que a simulação não modela *book walking* e que o custo real tende a ser maior que o simulado.

### 6.5 Escala da consulta PiT

`DuckDBParquetLakehouse` expõe três controles por consulta:

| Parâmetro | Padrão | Efeito |
| --- | --- | --- |
| `memory_limit` | `4GB` | Teto do buffer pool do DuckDB; ao exceder, ele derrama para disco em vez de falhar. |
| `threads` | `4` | Paralelismo de leitura/agregação. |
| `preserve_insertion_order` | `False` | Desliga a preservação de ordem para reduzir memória em agregações grandes. |

Todos são configuráveis no YAML da campanha (`duckdb_memory_limit`, `duckdb_threads`) e chegam ao adaptador via `_build_deps`. Além disso, cada CTE do painel (klines, marks, index, book, funding, metrics, liquidações) filtra `symbol IN (SELECT symbol FROM symbols_filter)`; como `symbol` é coluna de partição Hive, o DuckDB poda arquivos antes de lê-los, e o custo passa a depender dos símbolos pedidos, não do tamanho total do lakehouse. Mesmo assim, meses muito distantes de `start_utc/end_utc` ainda são visitados para metadados: para janelas longas, prefira baixar apenas os meses necessários e mantenha `max_assets` do universo limitado.
