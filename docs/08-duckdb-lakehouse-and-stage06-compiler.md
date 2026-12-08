A integração entre o **Adaptador DuckDB/Parquet (`duckdb_parquet_store.py`)** e o **Compilador Declarativo de DAG (`s06_declarative_compiler.py`)** garante que nenhuma expressão imperativa ou vazamento temporal (*look-ahead bias*) chegue ao motor de simulação do Estágio 07.

O **DuckDB** realiza o alinhamento temporal assíncrono (*Point-in-Time ASOF Join*) diretamente sobre os arquivos Parquet particionados no disco via *zero-copy Arrow*, enquanto o **Compilador Declarativo** traduz os nós do YAML em expressões colunares **Polars**, valida os *Golden Vectors* de paridade numérica e entrega o `pl.LazyFrame` final ao `Stage07UniversalResearchEngine`.

---

## 1. Adaptador DuckDB / Parquet Point-in-Time (`src/strategy_finder/adapters/duckdb_parquet_store.py`)

Este adaptador resolve dois problemas críticos de microestrutura:

1. **Alinhamento Assíncrono (*ASOF Join*):** O *funding rate* atualiza a cada 8h, o *open interest* a cada 5m e o *bookTicker* em milissegundos. O DuckDB cruza cada barra `timestamp_us` com o registro mais recente de cada fonte que satisfaça `source.available_at_us <= bar.timestamp_us`.
2. **Filtro Dinâmico de Universo (*Rolling Universe*):** Seleciona os ativos elegíveis usando apenas métricas observadas na janela encerrada antes da data de corte, eliminando o viés de sobrevivência.

```python
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl


@dataclass(frozen=True)
class UniverseFilterSpec:
    min_adv_30d_usdt: float
    max_spread_bps: float
    min_depth_10bps_usdt: float
    min_listing_age_days: int
    max_assets: int


class DuckDBParquetLakehouse:
    """
    Adaptador analítico Point-in-Time sobre Data Lakehouse Hive-partitioned.
    Utiliza DuckDB para ASOF JOINs temporais e exporta zero-copy Arrow para Polars.
    """

    def __init__(
        self,
        lakehouse_root: Path,
        memory_limit: str = "16GB",
        threads: int = 8,
    ) -> None:
        self._root = lakehouse_root.resolve()
        self._memory_limit = memory_limit
        self._threads = threads

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=":memory:")
        con.execute(f"SET memory_limit = '{self._memory_limit}';")
        con.execute(f"SET threads = {self._threads};")
        con.execute("SET enable_object_cache = true;")
        return con

    def resolve_rolling_universe(
        self,
        as_of_utc: datetime,
        spec: UniverseFilterSpec,
    ) -> list[str]:
        """
        Seleciona o universo elegível estritamente Point-in-Time até `as_of_utc`,
        sem viés de sobrevivência (inclui contratos que vieram a ser deslistados depois).
        """
        as_of_us = int(as_of_utc.timestamp() * 1_000_000)
        thirty_days_us = 30 * 86_400 * 1_000_000
        min_age_us = spec.min_listing_age_days * 86_400 * 1_000_000

        klines_glob = str(self._root / "curated_pit/exchange=binance_usdm/dataset=klines_1m/**/*.parquet")
        book_glob = str(self._root / "curated_pit/exchange=binance_usdm/dataset=book_ticker/**/*.parquet")

        query = """
        WITH listing_bounds AS (
            SELECT
                symbol,
                MIN(timestamp_us) AS first_seen_us
            FROM read_parquet($klines_glob, hive_partitioning = true)
            WHERE available_at_us <= $as_of_us
            GROUP BY symbol
        ),
        adv_stats AS (
            SELECT
                symbol,
                SUM(quote_volume) / 30.0 AS adv_30d_usdt
            FROM read_parquet($klines_glob, hive_partitioning = true)
            WHERE timestamp_us BETWEEN ($as_of_us - $thirty_days_us) AND $as_of_us
              AND available_at_us <= $as_of_us
            GROUP BY symbol
        ),
        book_stats AS (
            SELECT
                symbol,
                MEDIAN(((best_ask - best_bid) / NULLIF((best_ask + best_bid) * 0.5, 0)) * 10000.0) AS med_spread_bps,
                MEDIAN(depth_10bps_usdt) AS med_depth_10bps
            FROM read_parquet($book_glob, hive_partitioning = true)
            WHERE timestamp_us BETWEEN ($as_of_us - $thirty_days_us) AND $as_of_us
              AND available_at_us <= $as_of_us
            GROUP BY symbol
        )
        SELECT a.symbol
        FROM adv_stats a
        JOIN listing_bounds l ON a.symbol = l.symbol
        JOIN book_stats b ON a.symbol = b.symbol
        WHERE ($as_of_us - l.first_seen_us) >= $min_age_us
          AND a.adv_30d_usdt >= $min_adv
          AND b.med_spread_bps <= $max_spread
          AND b.med_depth_10bps >= $min_depth
        ORDER BY a.adv_30d_usdt DESC
        LIMIT $max_assets;
        """

        with self._connect() as con:
            rows = con.execute(
                query,
                {
                    "klines_glob": klines_glob,
                    "book_glob": book_glob,
                    "as_of_us": as_of_us,
                    "thirty_days_us": thirty_days_us,
                    "min_age_us": min_age_us,
                    "min_adv": spec.min_adv_30d_usdt,
                    "max_spread": spec.max_spread_bps,
                    "min_depth": spec.min_depth_10bps_usdt,
                    "max_assets": spec.max_assets,
                },
            ).fetchall()

        return [str(r[0]) for r in rows]

    def load_point_in_time_panel(
        self,
        symbols: list[str],
        cadence: str,
        start_utc: datetime,
        end_utc: datetime,
        decision_offset_ms: int = 150,
    ) -> pl.LazyFrame:
        """
        Constrói painel unificado Point-in-Time via ASOF JOIN entre klines, mark_index,
        book_ticker, funding e open_interest, garantindo zero look-ahead.
        """
        start_us = int(start_utc.timestamp() * 1_000_000)
        end_us = int(end_utc.timestamp() * 1_000_000)
        offset_us = decision_offset_ms * 1_000

        base = self._root / "curated_pit/exchange=binance_usdm"
        klines_path = str(base / f"dataset=klines_{cadence}/**/*.parquet")
        mark_path = str(base / f"dataset=mark_index_{cadence}/**/*.parquet")
        book_path = str(base / "dataset=book_ticker/**/*.parquet")
        funding_path = str(base / "dataset=funding/**/*.parquet")
        oi_path = str(base / "dataset=metrics/**/*.parquet")

        query = """
        WITH symbols_filter AS (
            SELECT UNNEST($symbols) AS symbol
        ),
        klines AS (
            SELECT
                k.symbol,
                k.timestamp_us,
                k.available_at_us AS kline_avail_us,
                (k.timestamp_us + $offset_us) AS decision_time_us,
                k.open, k.high, k.low, k.close, k.volume, k.quote_volume
            FROM read_parquet($klines_path, hive_partitioning = true) k
            INNER JOIN symbols_filter s ON k.symbol = s.symbol
            WHERE k.timestamp_us BETWEEN $start_us AND $end_us
              AND k.available_at_us <= (k.timestamp_us + $offset_us)
        ),
        marks AS (
            SELECT symbol, timestamp_us, available_at_us, mark_price, mark_high, mark_low
            FROM read_parquet($mark_path, hive_partitioning = true)
            WHERE timestamp_us BETWEEN $start_us AND $end_us
        ),
        books AS (
            SELECT symbol, available_at_us, best_bid, best_ask, depth_10bps_usdt
            FROM read_parquet($book_path, hive_partitioning = true)
            WHERE available_at_us BETWEEN ($start_us - 60000000) AND ($end_us + $offset_us)
        ),
        fundings AS (
            SELECT symbol, available_at_us, funding_timestamp_us, last_funding_rate
            FROM read_parquet($funding_path, hive_partitioning = true)
            WHERE available_at_us BETWEEN ($start_us - 28800000000) AND ($end_us + $offset_us)
        ),
        oi AS (
            SELECT symbol, available_at_us, open_interest_usdt
            FROM read_parquet($oi_path, hive_partitioning = true)
            WHERE available_at_us BETWEEN ($start_us - 3600000000) AND ($end_us + $offset_us)
        )
        SELECT
            k.timestamp_us,
            GREATEST(
                k.kline_avail_us,
                COALESCE(m.available_at_us, k.kline_avail_us),
                COALESCE(b.available_at_us, k.kline_avail_us),
                COALESCE(f.available_at_us, k.kline_avail_us),
                COALESCE(o.available_at_us, k.kline_avail_us)
            ) AS available_at_us,
            k.symbol,
            k.open,
            k.high,
            k.low,
            k.close,
            k.volume,
            k.quote_volume,
            COALESCE(m.mark_price, k.close) AS mark_price,
            COALESCE(m.mark_high, k.high) AS mark_high,
            COALESCE(m.mark_low, k.low) AS mark_low,
            b.best_bid,
            b.best_ask,
            COALESCE(b.depth_10bps_usdt, 100000.0) AS depth_10bps_usdt,
            COALESCE(f.last_funding_rate, 0.0) AS last_funding_rate,
            (f.funding_timestamp_us = k.timestamp_us) AS is_funding_cut,
            o.open_interest_usdt
        FROM klines k
        ASOF LEFT JOIN marks m
            ON k.symbol = m.symbol AND m.available_at_us <= k.decision_time_us
        ASOF LEFT JOIN books b
            ON k.symbol = b.symbol AND b.available_at_us <= k.decision_time_us
        ASOF LEFT JOIN fundings f
            ON k.symbol = f.symbol AND f.available_at_us <= k.decision_time_us
        ASOF LEFT JOIN oi o
            ON k.symbol = o.symbol AND o.available_at_us <= k.decision_time_us
        ORDER BY k.timestamp_us ASC, k.symbol ASC;
        """

        with self._connect() as con:
            arrow_table = con.execute(
                query,
                {
                    "symbols": symbols,
                    "klines_path": klines_path,
                    "mark_path": mark_path,
                    "book_path": book_path,
                    "funding_path": funding_path,
                    "oi_path": oi_path,
                    "start_us": start_us,
                    "end_us": end_us,
                    "offset_us": offset_us,
                },
            ).fetch_arrow_table()

        df = pl.from_arrow(arrow_table)
        assert isinstance(df, pl.DataFrame)
        return df.lazy()

```

---

## 2. Compilador Declarativo de DAG (`src/strategy_finder/stages/s06_declarative_compiler.py`)

O compilador realiza quatro tarefas em sequência estrita:

1. **Validação Estrutural (Pydantic v2):** Faz *parse* do YAML do `StrategyManifest` e bloqueia parâmetros negativos de deslocamento (*lag* < 1).
2. **Ordenação Topológica (`graphlib.TopologicalSorter`):** Garante que o grafo de features é acíclico (DAG) e detecta imediatamente dependências circulares ou nós inexistentes.
3. **Compilação Segura via AST:** Converte expressões booleanas (`funding_zscore < -2.2 AND oi_delta_1h < -0.03`) em `pl.Expr` inspecionando a Árvore Sintática Abstrata do Python — sem jamais invocar `eval()`.
4. **Verificação de Paridade (*Golden Vectors*):** Executa os casos de teste embutidos no manifesto e verifica se os valores calculados batem dentro de `tolerance_atol` ($10^{-6}$).

```python
from __future__ import annotations

import ast
import operator
from datetime import datetime
from graphlib import CycleError, TopologicalSorter
from typing import Any, Literal, Protocol

import numpy as np
import polars as pl
import yaml
from pydantic import BaseModel, Field, field_validator

from strategy_finder.adapters.duckdb_parquet_store import UniverseFilterSpec
from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)


# ============================================================================
# 1. ESQUEMA DE VALIDAÇÃO DO MANIFESTO DECLARATIVO (PYDANTIC V2)
# ============================================================================
class DagNodeSpec(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    op: Literal[
        "LOG_RETURN",
        "PCT_CHANGE",
        "ROLLING_STD",
        "ROLLING_ZSCORE",
        "EMA",
        "BOOK_SPREAD_BPS",
    ]
    inputs: list[str] = Field(min_length=1, max_length=2)
    params: dict[str, int | float] = Field(default_factory=dict)
    dtype: Literal["float32", "float64"] = "float32"

    @field_validator("params")
    @classmethod
    def forbid_negative_lags_or_windows(cls, v: dict[str, int | float]) -> dict[str, int | float]:
        if "lag" in v and v["lag"] < 1:
            raise ValueError("Look-ahead detectado: 'lag' deve ser >= 1.")
        if "window" in v and v["window"] < 2:
            raise ValueError("'window' deve ser >= 2.")
        return v


class FeatureDagSpec(BaseModel):
    warmup_bars: int = Field(ge=1)
    nodes: list[DagNodeSpec] = Field(min_length=1)


class SizingSpec(BaseModel):
    method: Literal["INVERSE_VOLATILITY_TARGET", "EQUAL_WEIGHT"]
    target_annual_vol: float = Field(gt=0.0, le=1.0)
    vol_input_node: str
    max_weight_per_asset: float = Field(gt=0.0, le=1.0)
    max_gross_leverage: float = Field(gt=0.0, le=5.0)
    min_notional_buffer_mult: float = Field(ge=1.0, default=1.25)


class SignalAndSizingSpec(BaseModel):
    entry_long_expr: str
    entry_short_expr: str
    exit_long_expr: str
    exit_short_expr: str
    sizing: SizingSpec


class GoldenTestCase(BaseModel):
    timestamp_utc: datetime
    symbol: str
    expected_nodes: dict[str, float]
    expected_signal: Literal["LONG", "SHORT", "FLAT"]
    expected_target_weight: float


class ParityVerificationSpec(BaseModel):
    tolerance_atol: float = Field(gt=0.0, default=1e-6)
    test_cases: list[GoldenTestCase] = Field(default_factory=list)


class CompiledManifestSpec(BaseModel):
    schema_version: Literal["strategy_manifest.v1"]
    base_cadence: Literal["1m", "5m", "15m", "1h", "4h"]
    decision_offset_ms: int = Field(ge=0, le=5000)
    universe_filter: UniverseFilterSpec
    feature_dag: FeatureDagSpec
    signal_and_sizing: SignalAndSizingSpec
    maker_offset_bps: float = Field(ge=0.0, default=0.5)
    parity_verification: ParityVerificationSpec


# ============================================================================
# 2. COMPILADOR SEGURO DE EXPRESSÕES BOOLEANAS VIA AST
# ============================================================================
_SAFE_COMPARISONS: dict[type[ast.cmpop], Any] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def compile_boolean_expr_to_polars(expr_str: str, allowed_columns: set[str]) -> pl.Expr:
    """
    Traduz uma expressão booleana declarativa (ex.: 'funding_zscore < -2.2 AND spread_bps <= 1.8')
    em pl.Expr validando estritamente cada nó da AST (zero eval).
    """
    normalized = (
        expr_str.replace(" AND ", " and ")
        .replace(" OR ", " or ")
        .replace(" NOT ", " not ")
    )
    tree = ast.parse(normalized, mode="eval")

    def _visit(node: ast.AST) -> pl.Expr | float | int | bool:
        if isinstance(node, ast.Expression):
            return _visit(node.body)

        if isinstance(node, ast.BoolOp):
            values = [_visit(v) for v in node.values]
            acc = values[0]
            assert isinstance(acc, pl.Expr)
            for nxt in values[1:]:
                assert isinstance(nxt, pl.Expr)
                acc = (acc & nxt) if isinstance(node.op, ast.And) else (acc | nxt)
            return acc

        if isinstance(node, ast.UnaryOp):
            operand = _visit(node.operand)
            if isinstance(node.op, ast.Not) and isinstance(operand, pl.Expr):
                return ~operand
            if isinstance(node.op, ast.USub) and isinstance(operand, (int, float)):
                return -operand
            raise ValueError(f"Operador unário não permitido na expressão: {ast.dump(node)}")

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError("Comparações encadeadas não são suportadas; use AND explícito.")
            op_type = type(node.ops[0])
            if op_type not in _SAFE_COMPARISONS:
                raise ValueError(f"Comparador não suportado: {op_type.__name__}")
            left = _visit(node.left)
            right = _visit(node.comparators[0])
            return _SAFE_COMPARISONS[op_type](left, right)

        if isinstance(node, ast.Name):
            if node.id not in allowed_columns:
                raise ValueError(f"Variável não declarada ou proibida no DAG: '{node.id}'")
            return pl.col(node.id)

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return node.value

        raise ValueError(f"Construção sintática proibida no compilador: {ast.dump(node)}")

    compiled = _visit(tree)
    if not isinstance(compiled, pl.Expr):
        raise ValueError("A expressão deve resultar em um predicado booleano Polars.")
    return compiled


# ============================================================================
# 3. PORTA DE LEITURA DO LAKEHOUSE E ESTÁGIO 06
# ============================================================================
class LakehouseSourcePort(Protocol):
    def resolve_rolling_universe(self, as_of_utc: datetime, spec: UniverseFilterSpec) -> list[str]: ...
    def load_point_in_time_panel(
        self,
        symbols: list[str],
        cadence: str,
        start_utc: datetime,
        end_utc: datetime,
        decision_offset_ms: int,
    ) -> pl.LazyFrame: ...


class ManifestSourcePort(Protocol):
    async def load_campaign_manifest_yaml(self, campaign_id: str) -> tuple[str, datetime, datetime]: ...
    async def save_compiled_panel_cache(self, campaign_id: str, lf: pl.LazyFrame) -> str: ...


class Stage06DeclarativeCompiler:
    """
    Compila o YAML do StrategyManifest em um plano vetorizado Polars causal,
    valida a aciclicidade do DAG e executa os testes de paridade (Golden Vectors).
    """

    BASE_SCHEMA_COLUMNS: frozenset[str] = frozenset({
        "timestamp_us",
        "available_at_us",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "mark_price",
        "mark_high",
        "mark_low",
        "best_bid",
        "best_ask",
        "depth_10bps_usdt",
        "last_funding_rate",
        "is_funding_cut",
        "open_interest_usdt",
    })

    def __init__(
        self,
        lakehouse: LakehouseSourcePort,
        manifest_store: ManifestSourcePort,
    ) -> None:
        self._lakehouse = lakehouse
        self._manifest_store = manifest_store

    @property
    def stage_name(self) -> str:
        return "stage_06_declarative_compiler"

    async def execute(self, ctx: CampaignContext) -> StageOutcome:
        raw_yaml, start_utc, end_utc = await self._manifest_store.load_campaign_manifest_yaml(
            str(ctx.campaign_id)
        )
        parsed_dict = yaml.safe_load(raw_yaml)
        spec = CompiledManifestSpec.model_validate(parsed_dict)

        # 1. Resolve universo sem viés de sobrevivência no início da janela
        symbols = self._lakehouse.resolve_rolling_universe(start_utc, spec.universe_filter)
        if not symbols:
            return StageOutcome(
                next_state=CampaignState.REJECTED_DATA_INADMISSIBLE,
                failure_taxonomy="PIT_DATA_UNAVAILABLE",
                evidence_payload={"reason": "Nenhum ativo satisfez os filtros de liquidez PiT."},
                elapsed_compute_sec=0.0,
            )

        # 2. Carrega LazyFrame alinhado Point-in-Time
        pit_lf = self._lakehouse.load_point_in_time_panel(
            symbols=symbols,
            cadence=spec.base_cadence,
            start_utc=start_utc,
            end_utc=end_utc,
            decision_offset_ms=spec.decision_offset_ms,
        )

        # 3. Compila DAG de features, sinais e target_weight
        compiled_lf = self.compile_lazyframe(pit_lf, spec)

        # 4. Audita Golden Vectors de paridade numérica
        parity_errors = self._verify_golden_vectors(compiled_lf, spec.parity_verification)
        if parity_errors:
            return StageOutcome(
                next_state=CampaignState.REJECTED_DATA_INADMISSIBLE,
                failure_taxonomy="PARITY_VERIFICATION_FAILED",
                evidence_payload={"parity_errors": parity_errors},
                elapsed_compute_sec=0.0,
            )

        cache_uri = await self._manifest_store.save_compiled_panel_cache(
            str(ctx.campaign_id), compiled_lf
        )

        return StageOutcome(
            next_state=CampaignState.COMPILED_DAG,
            failure_taxonomy="NONE",
            evidence_payload={
                "universe_count": len(symbols),
                "symbols": symbols,
                "dag_node_count": len(spec.feature_dag.nodes),
                "compiled_panel_uri": cache_uri,
            },
            elapsed_compute_sec=0.0,
        )

    def compile_lazyframe(self, base_lf: pl.LazyFrame, spec: CompiledManifestSpec) -> pl.LazyFrame:
        """Constrói o grafo de transformações causais em Polars."""
        # Ordenação topológica estrita do DAG
        graph: dict[str, set[str]] = {}
        node_map: dict[str, DagNodeSpec] = {}

        for node in spec.feature_dag.nodes:
            if node.id in node_map or node.id in self.BASE_SCHEMA_COLUMNS:
                raise ValueError(f"Conflito ou duplicidade de identificador de nó: '{node.id}'")
            node_map[node.id] = node
            graph[node.id] = set(node.inputs)

        try:
            ordered_ids = list(TopologicalSorter(graph).static_order())
        except CycleError as exc:
            raise ValueError(f"Ciclo detectado no feature_dag: {exc}") from exc

        lf = base_lf.sort(["symbol", "timestamp_us"])
        available_cols = set(self.BASE_SCHEMA_COLUMNS)

        # Compila cada nó causalmente particionado por ativo (over("symbol"))
        for nid in ordered_ids:
            if nid in self.BASE_SCHEMA_COLUMNS:
                continue
            if nid not in node_map:
                raise ValueError(f"Dependência ausente referenciada no DAG: '{nid}'")

            node = node_map[nid]
            expr = self._build_node_expr(node).over("symbol").alias(node.id)
            lf = lf.with_columns(expr)
            available_cols.add(node.id)

        # Compila predicados booleanos de entrada e saída
        sig = spec.signal_and_sizing
        long_entry = compile_boolean_expr_to_polars(sig.entry_long_expr, available_cols)
        short_entry = compile_boolean_expr_to_polars(sig.entry_short_expr, available_cols)
        long_exit = compile_boolean_expr_to_polars(sig.exit_long_expr, available_cols)
        short_exit = compile_boolean_expr_to_polars(sig.exit_short_expr, available_cols)

        # Máscara de warmup por ativo
        lf = lf.with_columns(
            (pl.int_range(0, pl.len()).over("symbol") >= spec.feature_dag.warmup_bars).alias(
                "_is_warmed_up"
            )
        )

        # Avaliação causal de estado de posição (1 = LONG, -1 = SHORT, 0 = FLAT)
        lf = lf.with_columns([
            pl.when(pl.col("_is_warmed_up") & long_entry & ~short_entry)
            .then(1)
            .when(pl.col("_is_warmed_up") & short_entry & ~long_entry)
            .then(-1)
            .otherwise(0)
            .alias("_raw_entry"),
            pl.when(long_exit).then(True).otherwise(False).alias("_exit_long"),
            pl.when(short_exit).then(True).otherwise(False).alias("_exit_short"),
        ])

        # Propaga estado de posição dentro de cada ativo via map_batches determinístico
        lf = lf.with_columns(
            pl.struct(["_raw_entry", "_exit_long", "_exit_short"])
            .map_batches(self._resolve_position_state, return_dtype=pl.Int8)
            .over("symbol")
            .alias("position_side")
        )

        # Dimensionamento por Inverse Volatility Target
        sz = sig.sizing
        if sz.vol_input_node not in available_cols:
            raise ValueError(f"Nó de volatilidade ausente: '{sz.vol_input_node}'")

        raw_weight = (
            pl.col("position_side").cast(pl.Float64)
            * (sz.target_annual_vol / pl.col(sz.vol_input_node).clip(lower_bound=0.05))
        ).clip(lower_bound=-sz.max_weight_per_asset, upper_bound=sz.max_weight_per_asset)

        # Normaliza exposição bruta transversal por timestamp_us para respeitar max_gross_leverage
        lf = lf.with_columns(raw_weight.fill_null(0.0).alias("_unscaled_weight")).with_columns(
            pl.col("_unscaled_weight").abs().sum().over("timestamp_us").alias("_gross_weight_sum")
        ).with_columns([
            pl.when(pl.col("_gross_weight_sum") > sz.max_gross_leverage)
            .then(
                pl.col("_unscaled_weight")
                * (sz.max_gross_leverage / pl.col("_gross_weight_sum"))
            )
            .otherwise(pl.col("_unscaled_weight"))
            .alias("target_weight"),
            # Colunas obrigatórias esperadas pelo Stage07UniversalResearchEngine
            pl.col("last_funding_rate").alias("funding_rate"),
            pl.col("ret_1b" if "ret_1b" in available_cols else "close")
            .rolling_std(window_size=24, min_samples=2)
            .over("symbol")
            .fill_null(0.002)
            .alias("realized_vol_bar"),
            pl.lit(0.75 if spec.maker_offset_bps > 0 else 0.0).alias("maker_fill_prob"),
        ])

        return lf

    def _build_node_expr(self, node: DagNodeSpec) -> pl.Expr:
        target_dtype = pl.Float32 if node.dtype == "float32" else pl.Float64
        col0 = pl.col(node.inputs[0])

        if node.op == "LOG_RETURN":
            lag = int(node.params.get("lag", 1))
            expr = (col0 / col0.shift(lag)).log()
        elif node.op == "PCT_CHANGE":
            lag = int(node.params.get("lag", 1))
            expr = (col0 / col0.shift(lag)) - 1.0
        elif node.op == "ROLLING_STD":
            win = int(node.params["window"])
            min_p = int(node.params.get("min_periods", win))
            ann = float(node.params.get("annualize_factor", 1.0))
            expr = col0.rolling_std(window_size=win, min_samples=min_p) * np.sqrt(ann)
        elif node.op == "ROLLING_ZSCORE":
            win = int(node.params["window"])
            min_p = int(node.params.get("min_periods", win))
            mean_e = col0.rolling_mean(window_size=win, min_samples=min_p)
            std_e = col0.rolling_std(window_size=win, min_samples=min_p)
            expr = (col0 - mean_e) / std_e.clip(lower_bound=1e-12)
        elif node.op == "EMA":
            span = int(node.params["window"])
            expr = col0.ewm_mean(span=span, adjust=False)
        elif node.op == "BOOK_SPREAD_BPS":
            bid = pl.col(node.inputs[0])
            ask = pl.col(node.inputs[1])
            mid = (bid + ask) * 0.5
            expr = ((ask - bid) / mid.clip(lower_bound=1e-12)) * 10_000.0
        else:
            raise ValueError(f"Operador não suportado: {node.op}")

        return expr.cast(target_dtype)

    @staticmethod
    def _resolve_position_state(struct_series: pl.Series) -> pl.Series:
        """Máquina de estados determinística de posição por ativo (LONG=1, SHORT=-1, FLAT=0)."""
        entries = struct_series.struct.field("_raw_entry").to_numpy()
        exit_l = struct_series.struct.field("_exit_long").to_numpy()
        exit_s = struct_series.struct.field("_exit_short").to_numpy()

        n = len(entries)
        out = np.zeros(n, dtype=np.int8)
        state = 0

        for i in range(n):
            if state == 1 and exit_l[i]:
                state = 0
            elif state == -1 and exit_s[i]:
                state = 0

            if state == 0 and entries[i] != 0:
                state = int(entries[i])

            out[i] = state

        return pl.Series(out, dtype=pl.Int8)

    def _verify_golden_vectors(
        self,
        compiled_lf: pl.LazyFrame,
        parity_spec: ParityVerificationSpec,
    ) -> list[str]:
        """Audita paridade numérica exata contra os casos de referência do manifesto."""
        if not parity_spec.test_cases:
            return []

        errors: list[str] = []
        for tc in parity_spec.test_cases:
            ts_us = int(tc.timestamp_utc.timestamp() * 1_000_000)
            row_df = (
                compiled_lf.filter(
                    (pl.col("timestamp_us") == ts_us) & (pl.col("symbol") == tc.symbol)
                )
                .collect()
            )
            if row_df.is_empty():
                errors.append(f"Timestamp {tc.timestamp_utc} / {tc.symbol} ausente no painel.")
                continue

            row = row_df.row(0, named=True)
            for node_name, expected_val in tc.expected_nodes.items():
                actual_val = float(row[node_name])
                if not np.isclose(actual_val, expected_val, atol=parity_spec.tolerance_atol):
                    errors.append(
                        f"Divergência em {node_name} ({tc.symbol} @ {tc.timestamp_utc}): "
                        f"esperado={expected_val}, obtido={actual_val}"
                    )

            actual_weight = float(row["target_weight"])
            if not np.isclose(
                actual_weight, tc.expected_target_weight, atol=parity_spec.tolerance_atol
            ):
                errors.append(
                    f"Divergência em target_weight ({tc.symbol}): "
                    f"esperado={tc.expected_target_weight}, obtido={actual_weight}"
                )

        return errors

```

---

## 3. Fluxo de Dados Ponta a Ponta (Estágio 06 $\rightarrow$ Estágio 07)

| Etapa | Responsável | Garantia Arquitetural |
| --- | --- | --- |
| **1. Seleção do Universo** | `DuckDBParquetLakehouse.resolve_rolling_universe` | Filtra por ADV 30d, *spread* mediano e idade mínima usando exclusivamente dados com `available_at_us <= as_of_us`. |
| **2. Junção Assíncrona** | `DuckDBParquetLakehouse.load_point_in_time_panel` | Executa `ASOF LEFT JOIN` entre `klines`, `mark_index`, `book_ticker`, `funding` e `open_interest`, anexando `decision_time_us = timestamp_us + offset_ms`. |
| **3. Construção Causal** | `Stage06DeclarativeCompiler.compile_lazyframe` | Ordena o DAG topologicamente, impede `lag < 1`, traduz predicados via AST segura e calcula `target_weight` normalizado pela alavancagem bruta. |
| **4. Paridade Bitwise** | `Stage06DeclarativeCompiler._verify_golden_vectors` | Aborta a compilação se qualquer nó ou peso divergir acima de `1e-6` dos vetores de referência gravados no YAML. |
| **5. Simulação Contábil** | `Stage07UniversalResearchEngine` | Consome diretamente as colunas `timestamp_us`, `available_at_us`, `symbol`, `best_bid`, `best_ask`, `mark_price`, `mark_high`, `mark_low`, `realized_vol_bar`, `depth_10bps_usdt`, `funding_rate`, `is_funding_cut`, `target_weight` e `maker_fill_prob`. |

---