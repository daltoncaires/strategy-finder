"""Stage 06: Declarative compiler (StrategyManifest v1 -> causal Polars LazyFrame)."""

from __future__ import annotations

import ast
import operator
import re
from datetime import datetime, timedelta
from functools import partial
from graphlib import CycleError, TopologicalSorter
from typing import Any, Literal, Protocol

import numpy as np
import polars as pl
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from strategy_finder.adapters.duckdb_parquet_store import UniverseFilterSpec
from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)
from strategy_finder.domain.taxonomy import FailureTaxonomy
from strategy_finder.stages.s08_scientific_validation import BARS_PER_YEAR

# ============================================================================
# 1. Manifest schema (Pydantic v2)
# ============================================================================
NodeOp = Literal[
    "LOG_RETURN",
    "PCT_CHANGE",
    "ROLLING_STD",
    "ROLLING_ZSCORE",
    "EMA",
    "BOOK_SPREAD_BPS",
]


class DagNodeSpec(BaseModel):
    """Single node of the causal feature DAG."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    op: NodeOp
    inputs: list[str] = Field(min_length=1, max_length=2)
    params: dict[str, int | float] = Field(default_factory=dict)
    dtype: Literal["float32", "float64"] = "float32"

    @field_validator("params")
    @classmethod
    def _forbid_lookahead(cls, v: dict[str, int | float]) -> dict[str, int | float]:
        allowed = {"lag", "window", "min_periods", "annualize_factor"}
        unknown = set(v) - allowed
        if unknown:
            raise ValueError(f"Unknown DAG node params: {sorted(unknown)}")
        for key in ("lag", "window", "min_periods"):
            if key in v:
                val = v[key]
                if isinstance(val, bool) or float(val) != int(float(val)):
                    raise ValueError(f"Param '{key}' must be an integer, got {val!r}.")
                v[key] = int(float(val))
        if "lag" in v and v["lag"] < 1:
            raise ValueError("Look-ahead detected: 'lag' must be >= 1.")
        if "window" in v and v["window"] < 2:
            raise ValueError("'window' must be >= 2.")
        if "min_periods" in v and v["min_periods"] < 1:
            raise ValueError("'min_periods' must be >= 1.")
        if "window" in v and "min_periods" in v and v["min_periods"] > v["window"]:
            raise ValueError("'min_periods' must be <= 'window'.")
        if "annualize_factor" in v and not (float(v["annualize_factor"]) > 0.0):
            raise ValueError("'annualize_factor' must be > 0.")
        return v

    @model_validator(mode="after")
    def _check_arity(self) -> DagNodeSpec:
        if self.op == "BOOK_SPREAD_BPS" and len(self.inputs) != 2:
            raise ValueError("BOOK_SPREAD_BPS requires exactly 2 inputs [bid, ask].")
        if self.op != "BOOK_SPREAD_BPS" and len(self.inputs) != 1:
            raise ValueError(f"{self.op} requires exactly 1 input.")
        return self


class FeatureDagSpec(BaseModel):
    """Causal feature DAG with explicit warmup."""

    warmup_bars: int = Field(ge=1)
    nodes: list[DagNodeSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _reject_duplicate_ids(self) -> FeatureDagSpec:
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"Duplicate DAG node ids: {dupes}")
        return self


class SizingSpec(BaseModel):
    """Position sizing specification."""

    method: Literal["INVERSE_VOLATILITY_TARGET", "EQUAL_WEIGHT"] = "EQUAL_WEIGHT"
    target_annual_vol: float = Field(default=0.15, gt=0.0, le=1.0)
    vol_input_node: str | None = None
    max_weight_per_asset: float = Field(default=0.25, gt=0.0, le=1.0)
    max_gross_leverage: float = Field(default=2.0, gt=0.0, le=5.0)
    min_notional_buffer_mult: float = Field(default=1.25, ge=1.0)


class SignalAndSizingSpec(BaseModel):
    """Entry/exit predicates and sizing."""

    entry_long_expr: str
    entry_short_expr: str
    exit_long_expr: str
    exit_short_expr: str
    sizing: SizingSpec


class GoldenTestCase(BaseModel):
    """Reference case for bitwise parity verification."""

    timestamp_utc: datetime
    symbol: str
    expected_nodes: dict[str, float]
    expected_signal: Literal["LONG", "SHORT", "FLAT"]
    expected_target_weight: float


class ParityVerificationSpec(BaseModel):
    """Golden-vector parity tolerance and cases."""

    tolerance_atol: float = Field(default=1e-6, gt=0.0)
    test_cases: list[GoldenTestCase] = Field(default_factory=list)


def _parse_rebalance_days(value: object) -> int:
    if value is None:
        return 30
    text = str(value).strip().lower()
    if text.endswith("d") and text[:-1].isdigit():
        return max(1, int(text[:-1]))
    raise ValueError(f"Unsupported rebalance_cadence: {value!r} (expected e.g. '30d')")


def _expr_names(expr_str: str) -> set[str]:
    normalized = re.sub(r"\b(AND|OR|NOT)\b", lambda m: m.group(1).lower(), expr_str)
    tree = ast.parse(normalized, mode="eval")
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


class ExecutionPolicySpec(BaseModel):
    """Execution constraints carried from StrategyManifest v1 §5 into Stage 07."""

    maker_offset_bps: float = Field(default=0.5, ge=0.0)
    maker_timeout_ms: int | None = Field(default=None, ge=0)
    #: IOC_LIMIT (skip fills breaching max_slippage_bps) or MAKER_ONLY
    #: (skip fills with no maker probability).  maker_timeout_ms is enforced
    #: by the live bot, not the simulator (fills are instantaneous there).
    fallback_action: Literal["IOC_LIMIT", "MAKER_ONLY"] | None = None
    max_slippage_bps: float | None = Field(default=None, ge=0.0)
    max_book_participation: float | None = Field(default=None, gt=0.0, le=1.0)
    reduce_only_on_exit: bool = False


class CompiledManifestSpec(BaseModel):
    """Validated subset of StrategyManifest v1 consumed by the compiler."""

    schema_version: Literal["strategy_manifest.v1"]
    base_cadence: Literal["1m", "5m", "15m", "1h", "4h"] = "5m"
    decision_offset_ms: int = Field(default=150, ge=0, le=5000)
    #: Rolling-universe rebalance interval in days (docs/02 universe_selector).
    universe_rebalance_days: int = Field(default=30, ge=1, le=3650)
    universe_filter: UniverseFilterSpec
    feature_dag: FeatureDagSpec
    signal_and_sizing: SignalAndSizingSpec
    maker_offset_bps: float = Field(default=0.5, ge=0.0)
    execution_policy: ExecutionPolicySpec = Field(default_factory=ExecutionPolicySpec)
    parity_verification: ParityVerificationSpec = Field(default_factory=ParityVerificationSpec)

    @model_validator(mode="after")
    def _check_vol_and_orphans(self) -> CompiledManifestSpec:
        nodes = {n.id: n for n in self.feature_dag.nodes}
        sizing = self.signal_and_sizing.sizing
        if sizing.method == "INVERSE_VOLATILITY_TARGET":
            vol = nodes.get(sizing.vol_input_node or "")
            if vol is None:
                raise ValueError(f"vol_input_node '{sizing.vol_input_node}' is not a DAG node.")
            expected_ann = BARS_PER_YEAR[self.base_cadence]
            ann = float(vol.params.get("annualize_factor", 0.0))
            if vol.op != "ROLLING_STD" or abs(ann - expected_ann) > 0.01 * expected_ann:
                raise ValueError(
                    "vol_input_node must be a ROLLING_STD node annualised with the "
                    f"cadence factor ({expected_ann:g} for {self.base_cadence}); "
                    f"got op={vol.op} annualize_factor={ann:g}."
                )
        sig = self.signal_and_sizing
        roots = (
            _expr_names(sig.entry_long_expr)
            | _expr_names(sig.entry_short_expr)
            | _expr_names(sig.exit_long_expr)
            | _expr_names(sig.exit_short_expr)
        )
        if sizing.vol_input_node:
            roots.add(sizing.vol_input_node)
        for tc in self.parity_verification.test_cases:
            roots |= set(tc.expected_nodes)
        reachable: set[str] = set()
        stack = [r for r in roots if r in nodes]
        while stack:
            nid = stack.pop()
            if nid in reachable:
                continue
            reachable.add(nid)
            stack.extend(i for i in nodes[nid].inputs if i in nodes)
        orphans = sorted(set(nodes) - reachable)
        if orphans:
            raise ValueError(f"DAG nodes not consumed by signal/sizing/parity: {orphans}")
        return self

    @classmethod
    def from_manifest(cls, document: dict[str, Any]) -> CompiledManifestSpec:
        """Parse either the compiled spec or the full StrategyManifest v1 layout.

        ``docs/02`` declares the artifact with ``universe_and_clock`` and nested
        ``entry``/``exit`` predicates, while the compiler works on a flattened
        view. Accepting both keeps a single source of truth: the signed manifest.
        """
        if "universe_filter" in document:
            if "execution_policy" not in document and "maker_offset_bps" in document:
                document = {
                    **document,
                    "execution_policy": {"maker_offset_bps": document["maker_offset_bps"]},
                }
            return cls.model_validate(document)

        clock = document.get("universe_and_clock") or {}
        signal = document.get("signal_and_sizing") or {}
        entry = signal.get("entry") or {}
        exit_ = signal.get("exit") or {}
        mapped = {
            "schema_version": document["schema_version"],
            "base_cadence": clock.get("base_cadence", "5m"),
            "decision_offset_ms": clock.get("decision_offset_ms", 150),
            "universe_rebalance_days": _parse_rebalance_days(
                (clock.get("universe_selector") or {}).get("rebalance_cadence")
            ),
            "universe_filter": (clock.get("universe_selector") or {}).get("constraints") or {},
            "feature_dag": document["feature_dag"],
            "signal_and_sizing": {
                "entry_long_expr": entry["long_expr"],
                "entry_short_expr": entry["short_expr"],
                "exit_long_expr": exit_["long_exit_expr"],
                "exit_short_expr": exit_["short_exit_expr"],
                "sizing": signal.get("sizing") or {},
            },
            "maker_offset_bps": (document.get("execution_policy") or {}).get(
                "maker_offset_bps", 0.5
            ),
            "execution_policy": document.get("execution_policy") or {},
            "parity_verification": document.get("parity_verification") or {},
        }
        return cls.model_validate(mapped)


# ============================================================================
# 2. Safe AST compiler (no eval)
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
    """Translate a declarative boolean expression into a Polars predicate via AST."""
    normalized = re.sub(r"\b(AND|OR|NOT)\b", lambda m: m.group(1).lower(), expr_str)
    tree = ast.parse(normalized, mode="eval")

    def _visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _visit(node.body)

        if isinstance(node, ast.BoolOp):
            values = [_visit(v) for v in node.values]
            acc = values[0]
            if not isinstance(acc, pl.Expr):
                raise ValueError("Boolean operands must be column expressions.")
            for nxt in values[1:]:
                if not isinstance(nxt, pl.Expr):
                    raise ValueError("Boolean operands must be column expressions.")
                acc = (acc & nxt) if isinstance(node.op, ast.And) else (acc | nxt)
            return acc

        if isinstance(node, ast.UnaryOp):
            operand = _visit(node.operand)
            if isinstance(node.op, ast.Not) and isinstance(operand, pl.Expr):
                return ~operand
            if isinstance(node.op, ast.USub) and isinstance(operand, (int, float)):
                return -operand
            raise ValueError(f"Unary operator not allowed: {ast.dump(node)}")

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError("Chained comparisons are not supported; use explicit AND.")
            op_type = type(node.ops[0])
            if op_type not in _SAFE_COMPARISONS:
                raise ValueError(f"Unsupported comparator: {op_type.__name__}")
            return _SAFE_COMPARISONS[op_type](_visit(node.left), _visit(node.comparators[0]))

        if isinstance(node, ast.Name):
            if node.id not in allowed_columns:
                raise ValueError(f"Undeclared or forbidden DAG variable: '{node.id}'")
            return pl.col(node.id)

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return node.value

        raise ValueError(f"Syntax forbidden in compiler: {ast.dump(node)}")

    compiled = _visit(tree)
    if not isinstance(compiled, pl.Expr):
        raise ValueError("Expression must resolve to a boolean Polars predicate.")
    return compiled


def split_max_holding_clause(expr_str: str) -> tuple[str | None, int | None]:
    """Split a ``holding_bars`` time-stop from an exit predicate.

    ``holding_bars`` cannot be a vectorised panel column: it only exists inside
    the sequential position-state machine. The compiler therefore supports it
    solely as an OR-ed maximum-holding cap (``... OR holding_bars >= N``) and
    extracts that bound as an exact integer. Every other use fails closed.

    Returns ``(remaining_expression, max_holding_bars)``; ``remaining_expression``
    is ``None`` when the cap was the only clause.
    """
    normalized = re.sub(r"\b(AND|OR|NOT)\b", lambda m: m.group(1).lower(), expr_str)
    tree = ast.parse(normalized, mode="eval")

    def _mentions(node: ast.AST) -> bool:
        return any(
            isinstance(child, ast.Name) and child.id == "holding_bars" for child in ast.walk(node)
        )

    if not _mentions(tree):
        return expr_str, None

    body = tree.body
    if isinstance(body, ast.BoolOp):
        if not isinstance(body.op, ast.Or):
            raise ValueError(
                "holding_bars is only supported as an OR-ed maximum-holding cap "
                "(e.g. 'feature >= x OR holding_bars >= N')."
            )
        terms: list[ast.expr] = list(body.values)
    else:
        terms = [body]

    remaining: list[ast.expr] = []
    bound: int | None = None
    for term in terms:
        if not _mentions(term):
            remaining.append(term)
            continue
        if bound is not None:
            raise ValueError("holding_bars may appear in at most one OR clause.")
        if (
            not isinstance(term, ast.Compare)
            or len(term.ops) != 1
            or not isinstance(term.ops[0], (ast.GtE, ast.Gt))
            or not isinstance(term.left, ast.Name)
            or term.left.id != "holding_bars"
            or not isinstance(term.comparators[0], ast.Constant)
            or isinstance(term.comparators[0].value, bool)
            or not isinstance(term.comparators[0].value, int)
        ):
            raise ValueError("holding_bars must appear as 'holding_bars >= <int>' in an OR clause.")
        value = int(term.comparators[0].value)
        bound = value if isinstance(term.ops[0], ast.GtE) else value + 1
        if bound < 1:
            raise ValueError("holding_bars bound must be >= 1.")

    if bound is None:  # pragma: no cover - guarded by _mentions
        raise ValueError("holding_bars clause could not be parsed.")
    if not remaining:
        return None, bound
    rebuilt: ast.expr = (
        remaining[0] if len(remaining) == 1 else ast.BoolOp(op=ast.Or(), values=remaining)
    )
    ast.fix_missing_locations(rebuilt)
    return ast.unparse(rebuilt), bound


# ============================================================================
# 3. Ports
# ============================================================================
class LakehouseSourcePort(Protocol):
    def resolve_rolling_universe(
        self, as_of_utc: datetime, spec: UniverseFilterSpec
    ) -> list[str]: ...

    def load_point_in_time_panel(
        self,
        symbols: list[str],
        cadence: str,
        start_utc: datetime,
        end_utc: datetime,
        decision_offset_ms: int,
        universe_filter: UniverseFilterSpec | None = None,
    ) -> pl.LazyFrame: ...


class ManifestSourcePort(Protocol):
    async def load_campaign_manifest_yaml(
        self, campaign_id: str
    ) -> tuple[str, datetime, datetime]: ...

    async def save_compiled_panel_cache(self, campaign_id: str, lf: pl.LazyFrame) -> str: ...


# ============================================================================
# 4. Stage 06
# ============================================================================
class Stage06DeclarativeCompiler:
    """Compiles causal feature DAGs, validates parity and computes target weights."""

    BASE_SCHEMA_COLUMNS: frozenset[str] = frozenset(
        {
            "timestamp_us",
            "decision_time_us",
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
            "index_price",
            "index_high",
            "index_low",
            "best_bid",
            "best_ask",
            "depth_10bps_usdt",
            "last_funding_rate",
            "is_funding_cut",
            "open_interest_usdt",
            "liquidation_buy_usdt",
            "liquidation_sell_usdt",
        }
    )

    def __init__(
        self,
        lakehouse: LakehouseSourcePort | None = None,
        manifest_store: ManifestSourcePort | None = None,
    ) -> None:
        self._lakehouse = lakehouse
        self._manifest_store = manifest_store

    @property
    def stage_name(self) -> str:
        return "stage_06_declarative_compiler"

    async def execute(self, ctx: CampaignContext) -> StageOutcome:
        if self._lakehouse is None or self._manifest_store is None:
            raise RuntimeError("Stage 06 requires a lakehouse and a manifest store.")

        raw_yaml, start_utc, end_utc = await self._manifest_store.load_campaign_manifest_yaml(
            str(ctx.campaign_id)
        )
        spec = CompiledManifestSpec.from_manifest(yaml.safe_load(raw_yaml))

        # Rolling universe: re-resolve eligibility at each rebalance date in
        # the window and load the union.  Symbols listed mid-window therefore
        # appear in the panel from their listing on; symbols dropped
        # mid-window simply stop contributing bars (Stage 07 forward-fills
        # price gaps instead of fabricating zero marks).
        resolution_dates: list[datetime] = []
        cursor = start_utc
        while cursor <= end_utc and len(resolution_dates) < 366:
            resolution_dates.append(cursor)
            cursor = cursor + timedelta(days=spec.universe_rebalance_days)
        symbols: list[str] = []
        seen: set[str] = set()
        for as_of in resolution_dates:
            for symbol in self._lakehouse.resolve_rolling_universe(as_of, spec.universe_filter):
                if symbol not in seen:
                    seen.add(symbol)
                    symbols.append(symbol)
        if not symbols:
            return StageOutcome(
                next_state=CampaignState.REJECTED_DATA_INADMISSIBLE,
                failure_taxonomy=FailureTaxonomy.PIT_DATA_UNAVAILABLE,
                evidence_payload={"reason": "No asset passed the PiT liquidity filters."},
            )

        pit_lf = self._lakehouse.load_point_in_time_panel(
            symbols=symbols,
            cadence=spec.base_cadence,
            start_utc=start_utc,
            end_utc=end_utc,
            decision_offset_ms=spec.decision_offset_ms,
            universe_filter=spec.universe_filter,
        )
        compiled_lf = self.compile_lazyframe(pit_lf, spec)

        parity_errors = self._verify_golden_vectors(compiled_lf, spec.parity_verification)
        if parity_errors:
            return StageOutcome(
                next_state=CampaignState.REJECTED_DATA_INADMISSIBLE,
                failure_taxonomy=FailureTaxonomy.PARITY_VERIFICATION_FAILED,
                evidence_payload={"parity_errors": parity_errors},
            )

        cache_uri = await self._manifest_store.save_compiled_panel_cache(
            str(ctx.campaign_id), compiled_lf
        )
        return StageOutcome(
            next_state=CampaignState.COMPILED_DAG,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "universe_count": len(symbols),
                "symbols": symbols,
                "universe_resolution_count": len(resolution_dates),
                "universe_rebalance_days": spec.universe_rebalance_days,
                "dag_node_count": len(spec.feature_dag.nodes),
                "compiled_panel_uri": cache_uri,
            },
        )

    @staticmethod
    def topological_order(nodes: list[DagNodeSpec]) -> list[DagNodeSpec]:
        if len({n.id for n in nodes}) != len(nodes):
            raise ValueError("Duplicate DAG node ids.")
        node_map = {n.id: n for n in nodes}
        graph = {n.id: [inp for inp in n.inputs if inp in node_map] for n in nodes}
        try:
            order = list(TopologicalSorter(graph).static_order())
        except CycleError as exc:
            raise ValueError(f"Cycle detected in feature_dag: {exc}") from exc
        return [node_map[nid] for nid in order]

    def compile_lazyframe(self, base_lf: pl.LazyFrame, spec: CompiledManifestSpec) -> pl.LazyFrame:
        """Build the causal Polars plan: features, position state and target weight."""
        node_map = {n.id: n for n in spec.feature_dag.nodes}
        graph: dict[str, set[str]] = {}
        for node in spec.feature_dag.nodes:
            if node.id in self.BASE_SCHEMA_COLUMNS:
                raise ValueError(f"Node id conflicts with a base column: '{node.id}'")
            graph[node.id] = set(node.inputs)
        try:
            ordered_ids = list(TopologicalSorter(graph).static_order())
        except CycleError as exc:
            raise ValueError(f"Cycle detected in feature_dag: {exc}") from exc

        lf = base_lf.sort(["symbol", "timestamp_us"])
        available_cols = set(self.BASE_SCHEMA_COLUMNS)

        for nid in ordered_ids:
            if nid in self.BASE_SCHEMA_COLUMNS:
                continue
            if nid not in node_map:
                raise ValueError(f"Missing DAG dependency: '{nid}'")
            node = node_map[nid]
            lf = lf.with_columns(self._build_node_expr(node).over("symbol").alias(node.id))
            available_cols.add(node.id)

        sig = spec.signal_and_sizing
        long_entry = compile_boolean_expr_to_polars(sig.entry_long_expr, available_cols)
        short_entry = compile_boolean_expr_to_polars(sig.entry_short_expr, available_cols)
        long_exit_src, max_hold_long = split_max_holding_clause(sig.exit_long_expr)
        short_exit_src, max_hold_short = split_max_holding_clause(sig.exit_short_expr)
        long_exit = (
            compile_boolean_expr_to_polars(long_exit_src, available_cols)
            if long_exit_src is not None
            else pl.lit(False)
        )
        short_exit = (
            compile_boolean_expr_to_polars(short_exit_src, available_cols)
            if short_exit_src is not None
            else pl.lit(False)
        )

        lf = lf.with_columns(
            (pl.int_range(0, pl.len()).over("symbol") >= spec.feature_dag.warmup_bars).alias(
                "_is_warmed_up"
            )
        )
        lf = lf.with_columns(
            pl.when(pl.col("_is_warmed_up") & long_entry & ~short_entry)
            .then(1)
            .when(pl.col("_is_warmed_up") & short_entry & ~long_entry)
            .then(-1)
            .otherwise(0)
            .alias("_raw_entry"),
            pl.when(long_exit).then(True).otherwise(False).alias("_exit_long"),
            pl.when(short_exit).then(True).otherwise(False).alias("_exit_short"),
        )
        lf = lf.with_columns(
            pl.struct(["_raw_entry", "_exit_long", "_exit_short"])
            .map_batches(
                partial(
                    self._resolve_position_state,
                    max_hold_long=max_hold_long,
                    max_hold_short=max_hold_short,
                ),
                return_dtype=pl.Int8,
            )
            .over("symbol")
            .alias("position_side")
        )

        # Per-bar rolling-universe mask: when the lakehouse supplies
        # universe_eligible (DuckDB panel with a UniverseFilterSpec), entries
        # on ineligible bars are flattened to FLAT before sizing.
        if "universe_eligible" in lf.collect_schema().names():
            lf = lf.with_columns(
                pl.when(pl.col("universe_eligible"))
                .then(pl.col("position_side"))
                .otherwise(0)
                .alias("position_side")
            )

        sz = sig.sizing
        if sz.method == "INVERSE_VOLATILITY_TARGET":
            if sz.vol_input_node is None or sz.vol_input_node not in available_cols:
                raise ValueError(f"Missing volatility node: '{sz.vol_input_node}'")
            raw_weight = pl.col("position_side").cast(pl.Float64) * (
                sz.target_annual_vol / pl.col(sz.vol_input_node).clip(lower_bound=0.05)
            )
        else:
            raw_weight = pl.col("position_side").cast(pl.Float64)

        raw_weight = raw_weight.clip(
            lower_bound=-sz.max_weight_per_asset, upper_bound=sz.max_weight_per_asset
        )
        lf = (
            lf.with_columns(raw_weight.fill_null(0.0).alias("_unscaled_weight"))
            .with_columns(
                pl.col("_unscaled_weight").abs().sum().over("timestamp_us").alias("_gross_sum")
            )
            .with_columns(
                pl.when(pl.col("_gross_sum") > sz.max_gross_leverage)
                .then(pl.col("_unscaled_weight") * (sz.max_gross_leverage / pl.col("_gross_sum")))
                .otherwise(pl.col("_unscaled_weight"))
                .alias("target_weight"),
                pl.col("last_funding_rate").alias("funding_rate"),
                ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
                .rolling_std(window_size=24, min_samples=2)
                .over("symbol")
                .fill_null(0.002)
                .alias("realized_vol_bar"),
                pl.lit(0.75 if spec.maker_offset_bps > 0 else 0.0).alias("maker_fill_prob"),
            )
        )
        return lf

    def _build_node_expr(self, node: DagNodeSpec) -> pl.Expr:
        target_dtype = pl.Float32 if node.dtype == "float32" else pl.Float64
        col0 = pl.col(node.inputs[0])

        def _int_param(key: str, default: int | None = None) -> int:
            if key not in node.params:
                if default is None:
                    raise ValueError(f"DAG node '{node.id}' ({node.op}) missing param '{key}'.")
                return default
            val = node.params[key]
            if isinstance(val, bool) or float(val) != int(float(val)):
                raise ValueError(f"DAG node '{node.id}' param '{key}' must be an integer.")
            return int(float(val))

        if node.op == "LOG_RETURN":
            lag = _int_param("lag", 1)
            expr = (col0 / col0.shift(lag)).log()
        elif node.op == "PCT_CHANGE":
            lag = _int_param("lag", 1)
            expr = (col0 / col0.shift(lag)) - 1.0
        elif node.op == "ROLLING_STD":
            win = _int_param("window")
            min_p = _int_param("min_periods", win)
            ann = float(node.params.get("annualize_factor", 1.0))
            expr = col0.rolling_std(window_size=win, min_samples=min_p) * np.sqrt(ann)
        elif node.op == "ROLLING_ZSCORE":
            win = _int_param("window")
            min_p = _int_param("min_periods", win)
            mean_e = col0.rolling_mean(window_size=win, min_samples=min_p)
            std_e = col0.rolling_std(window_size=win, min_samples=min_p)
            expr = (col0 - mean_e) / std_e.clip(lower_bound=1e-12)
        elif node.op == "EMA":
            span = _int_param("window")
            expr = col0.ewm_mean(span=span, adjust=False)
        elif node.op == "BOOK_SPREAD_BPS":
            bid = pl.col(node.inputs[0])
            ask = pl.col(node.inputs[1])
            mid = (bid + ask) * 0.5
            expr = ((ask - bid) / mid.clip(lower_bound=1e-12)) * 10_000.0
        else:  # pragma: no cover - guarded by Literal
            raise ValueError(f"Unsupported operator: {node.op}")
        return expr.cast(target_dtype)

    @staticmethod
    def _resolve_position_state(
        struct_series: pl.Series,
        max_hold_long: int | None = None,
        max_hold_short: int | None = None,
    ) -> pl.Series:
        """Deterministic position state machine per asset (LONG=1, SHORT=-1, FLAT=0)."""
        entries = struct_series.struct.field("_raw_entry").to_numpy()
        exit_l = struct_series.struct.field("_exit_long").to_numpy()
        exit_s = struct_series.struct.field("_exit_short").to_numpy()

        n = len(entries)
        out = np.zeros(n, dtype=np.int8)
        state = 0
        age = 0
        for i in range(n):
            if state != 0:
                age += 1
                if state == 1:
                    time_stop = max_hold_long is not None and age >= max_hold_long
                    feature_stop = bool(exit_l[i])
                else:
                    time_stop = max_hold_short is not None and age >= max_hold_short
                    feature_stop = bool(exit_s[i])
                if feature_stop or time_stop:
                    state = 0
                    age = 0
            if state == 0 and entries[i] != 0:
                state = int(entries[i])
                age = 0
            out[i] = state
        return pl.Series(out, dtype=pl.Int8)

    @staticmethod
    def compute_weights(
        signals: pl.Series,
        volatilities: pl.Series,
        sizing: SizingSpec,
    ) -> pl.Series:
        """Compute target weights for INVERSE_VOLATILITY_TARGET or EQUAL_WEIGHT."""
        active = signals.abs() > 0
        n_active = int(active.sum())
        if n_active == 0:
            return pl.Series("weight", [0.0] * len(signals), dtype=pl.Float64)

        if sizing.method == "EQUAL_WEIGHT":
            raw = signals.cast(pl.Float64) / float(n_active)
        else:
            safe_vol = volatilities.clip(lower_bound=1e-6)
            raw = (signals.cast(pl.Float64) * (sizing.target_annual_vol / safe_vol)) / float(
                n_active
            )

        clipped = raw.clip(-sizing.max_weight_per_asset, sizing.max_weight_per_asset)
        gross = float(clipped.abs().sum())
        if gross > sizing.max_gross_leverage and gross > 0.0:
            clipped = clipped * (sizing.max_gross_leverage / gross)
        return clipped

    def _verify_golden_vectors(
        self,
        compiled_lf: pl.LazyFrame,
        parity_spec: ParityVerificationSpec,
    ) -> list[str]:
        """Audit exact numeric parity against the manifest's reference cases.

        Fail-closed: an artifact with no golden cases cannot prove parity
        (docs/02 §7 requires at least one reference case), and the expected
        signal is compared alongside nodes and weights.
        """
        if not parity_spec.test_cases:
            return ["parity_verification.test_cases is empty: no golden vectors to audit"]

        errors: list[str] = []
        for tc in parity_spec.test_cases:
            ts_us = int(tc.timestamp_utc.timestamp() * 1_000_000)
            row_df = compiled_lf.filter(
                (pl.col("timestamp_us") == ts_us) & (pl.col("symbol") == tc.symbol)
            ).collect()
            if row_df.is_empty():
                errors.append(f"Timestamp {tc.timestamp_utc} / {tc.symbol} missing from panel.")
                continue

            row = row_df.row(0, named=True)
            for node_name, expected_val in tc.expected_nodes.items():
                actual_val = float(row[node_name])
                if not np.isclose(
                    actual_val, expected_val, atol=parity_spec.tolerance_atol, rtol=0.0
                ):
                    errors.append(
                        f"Divergence in {node_name} ({tc.symbol} @ {tc.timestamp_utc}): "
                        f"expected={expected_val}, got={actual_val}"
                    )
            side = int(row["position_side"])
            actual_signal = "LONG" if side > 0 else "SHORT" if side < 0 else "FLAT"
            if actual_signal != tc.expected_signal:
                errors.append(
                    f"Divergence in signal ({tc.symbol} @ {tc.timestamp_utc}): "
                    f"expected={tc.expected_signal}, got={actual_signal}"
                )
            actual_weight = float(row["target_weight"])
            if not np.isclose(
                actual_weight,
                tc.expected_target_weight,
                atol=parity_spec.tolerance_atol,
                rtol=0.0,
            ):
                errors.append(
                    f"Divergence in target_weight ({tc.symbol}): "
                    f"expected={tc.expected_target_weight}, got={actual_weight}"
                )
        return errors
