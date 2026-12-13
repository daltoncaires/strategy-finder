"""Stage 06 declarative compiler: DAG, safe AST and golden-vector parity."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from strategy_finder.adapters.duckdb_parquet_store import UniverseFilterSpec
from strategy_finder.stages.s06_declarative_compiler import (
    CompiledManifestSpec,
    DagNodeSpec,
    FeatureDagSpec,
    GoldenTestCase,
    ParityVerificationSpec,
    Stage06DeclarativeCompiler,
    compile_boolean_expr_to_polars,
)


def _panel(n: int = 300) -> pl.LazyFrame:
    rng = np.random.default_rng(7)
    ts = np.arange(n, dtype=np.int64) * 300_000_000 + 1_700_000_000_000_000
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    half = close * 0.00005
    return pl.DataFrame(
        {
            "timestamp_us": ts,
            "decision_time_us": ts + 150_000,
            "available_at_us": ts + 50_000,
            "symbol": ["BTCUSDT"] * n,
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": np.full(n, 10.0),
            "quote_volume": np.full(n, 1000.0),
            "mark_price": close,
            "mark_high": close * 1.001,
            "mark_low": close * 0.999,
            "best_bid": close - half,
            "best_ask": close + half,
            "depth_10bps_usdt": np.full(n, 250_000.0),
            "last_funding_rate": rng.normal(0.0, 0.0001, n),
            "is_funding_cut": np.zeros(n, dtype=bool),
            "open_interest_usdt": np.full(n, 1e9),
        }
    ).lazy()


def _spec(parity: ParityVerificationSpec | None = None) -> CompiledManifestSpec:
    return CompiledManifestSpec.model_validate(
        {
            "schema_version": "strategy_manifest.v1",
            "base_cadence": "5m",
            "decision_offset_ms": 150,
            "universe_filter": UniverseFilterSpec(1e8, 2.0, 1e5, 180, 10).__dict__,
            "feature_dag": {
                "warmup_bars": 20,
                "nodes": [
                    {
                        "id": "ret_1b",
                        "op": "LOG_RETURN",
                        "inputs": ["close"],
                        "params": {"lag": 1},
                    },
                    {
                        "id": "vol_24",
                        "op": "ROLLING_STD",
                        "inputs": ["ret_1b"],
                        "params": {"window": 10, "min_periods": 10, "annualize_factor": 105120},
                    },
                ],
            },
            "signal_and_sizing": {
                "entry_long_expr": "ret_1b > 0.001",
                "entry_short_expr": "ret_1b < -0.001",
                "exit_long_expr": "ret_1b <= 0.0",
                "exit_short_expr": "ret_1b >= 0.0",
                "sizing": {
                    "method": "INVERSE_VOLATILITY_TARGET",
                    "target_annual_vol": 0.12,
                    "vol_input_node": "vol_24",
                    "max_weight_per_asset": 0.5,
                    "max_gross_leverage": 2.0,
                },
            },
            "parity_verification": parity.model_dump() if parity else {"test_cases": []},
        }
    )


def test_compiled_panel_has_required_stage07_columns() -> None:
    compiler = Stage06DeclarativeCompiler()
    compiled = compiler.compile_lazyframe(_panel(), _spec()).collect()
    for col in (
        "target_weight",
        "position_side",
        "funding_rate",
        "realized_vol_bar",
        "maker_fill_prob",
        "mark_high",
        "mark_low",
    ):
        assert col in compiled.columns
    assert compiled["target_weight"].abs().max() <= 0.5 + 1e-9
    assert compiled["maker_fill_prob"].unique().to_list() == [0.75]


def test_negative_lag_is_rejected_by_schema() -> None:
    with pytest.raises(ValidationError):
        DagNodeSpec(id="bad", op="LOG_RETURN", inputs=["close"], params={"lag": 0})


def test_safe_ast_rejects_undeclared_column() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        compile_boolean_expr_to_polars("unknown_col < 1.0", {"close"})


def test_golden_vector_divergence_is_detected() -> None:
    compiler = Stage06DeclarativeCompiler()
    compiled = compiler.compile_lazyframe(_panel(), _spec())
    row = (
        compiled.filter(pl.col("timestamp_us") == pl.col("timestamp_us").max())
        .collect()
        .row(0, named=True)
    )
    good = ParityVerificationSpec(
        test_cases=[
            GoldenTestCase(
                timestamp_utc=datetime.fromtimestamp(row["timestamp_us"] / 1e6, tz=UTC),
                symbol="BTCUSDT",
                expected_nodes={"ret_1b": float(row["ret_1b"])},
                expected_signal="FLAT",
                expected_target_weight=float(row["target_weight"]),
            )
        ]
    )
    assert compiler._verify_golden_vectors(compiled, good) == []

    bad = ParityVerificationSpec(
        test_cases=[
            GoldenTestCase(
                timestamp_utc=good.test_cases[0].timestamp_utc,
                symbol="BTCUSDT",
                expected_nodes={"ret_1b": float(row["ret_1b"]) + 1.0},
                expected_signal="FLAT",
                expected_target_weight=float(row["target_weight"]) + 1.0,
            )
        ]
    )
    errors = compiler._verify_golden_vectors(compiled, bad)
    assert len(errors) == 2


# ---------------------------------------------------------------------------
# Compiler internals: node operators, ordering, sizing and execute()
# ---------------------------------------------------------------------------


def _spec_with_nodes(
    nodes: list[dict],
    *,
    sizing: dict | None = None,
    parity: dict | None = None,
    warmup: int = 5,
    entry_long_expr: str = "ret_1b > 0.0",
) -> CompiledManifestSpec:
    return CompiledManifestSpec.model_validate(
        {
            "schema_version": "strategy_manifest.v1",
            "base_cadence": "5m",
            "universe_filter": UniverseFilterSpec(1e8, 2.0, 1e5, 180, 10).__dict__,
            "feature_dag": {"warmup_bars": warmup, "nodes": nodes},
            "signal_and_sizing": {
                "entry_long_expr": entry_long_expr,
                "entry_short_expr": "ret_1b < 0.0",
                "exit_long_expr": "ret_1b <= 0.0",
                "exit_short_expr": "ret_1b >= 0.0",
                "sizing": sizing
                or {
                    "method": "EQUAL_WEIGHT",
                    "max_weight_per_asset": 0.5,
                    "max_gross_leverage": 2.0,
                },
            },
            "parity_verification": parity or {"test_cases": []},
        }
    )


def test_every_node_operator_compiles() -> None:
    spec = _spec_with_nodes(
        [
            {"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}},
            {"id": "pct_2", "op": "PCT_CHANGE", "inputs": ["close"], "params": {"lag": 2}},
            {
                "id": "z_fund",
                "op": "ROLLING_ZSCORE",
                "inputs": ["last_funding_rate"],
                "params": {"window": 5, "min_periods": 5},
                "dtype": "float64",
            },
            {"id": "ema_5", "op": "EMA", "inputs": ["close"], "params": {"window": 5}},
            {
                "id": "spread",
                "op": "BOOK_SPREAD_BPS",
                "inputs": ["best_bid", "best_ask"],
            },
        ],
        parity={
            "test_cases": [
                {
                    "timestamp_utc": "2024-01-01T00:00:00Z",
                    "symbol": "BTCUSDT",
                    "expected_nodes": {
                        "pct_2": 0.0,
                        "z_fund": 0.0,
                        "ema_5": 0.0,
                        "spread": 0.0,
                    },
                    "expected_signal": "FLAT",
                    "expected_target_weight": 0.0,
                }
            ]
        },
    )

    compiled = Stage06DeclarativeCompiler().compile_lazyframe(_panel(), spec).collect()

    for col in ("ret_1b", "pct_2", "z_fund", "ema_5", "spread"):
        assert col in compiled.columns
    assert compiled["z_fund"].dtype == pl.Float64
    assert compiled["spread"].drop_nulls().ge(0.0).all()


def test_topological_order_places_dependencies_first() -> None:
    nodes = [
        DagNodeSpec(id="b", op="EMA", inputs=["a"], params={"window": 5}),
        DagNodeSpec(id="a", op="LOG_RETURN", inputs=["close"], params={"lag": 1}),
    ]

    ordered = Stage06DeclarativeCompiler.topological_order(nodes)

    assert [node.id for node in ordered] == ["a", "b"]


def test_topological_order_rejects_cycles() -> None:
    nodes = [
        DagNodeSpec(id="a", op="EMA", inputs=["b"], params={"window": 5}),
        DagNodeSpec(id="b", op="EMA", inputs=["a"], params={"window": 5}),
    ]

    with pytest.raises(ValueError, match="Cycle detected"):
        Stage06DeclarativeCompiler.topological_order(nodes)


def test_compile_rejects_cycle_missing_dependency_and_base_column_conflict() -> None:
    compiler = Stage06DeclarativeCompiler()

    with pytest.raises(ValueError, match="Cycle detected"):
        compiler.compile_lazyframe(
            _panel(),
            _spec_with_nodes(
                [
                    {"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}},
                    {"id": "a", "op": "EMA", "inputs": ["b"], "params": {"window": 5}},
                    {"id": "b", "op": "EMA", "inputs": ["a"], "params": {"window": 5}},
                ],
                entry_long_expr="ret_1b > 0.0 OR a > 0.0",
            ),
        )

    with pytest.raises(ValueError, match="Missing DAG dependency"):
        compiler.compile_lazyframe(
            _panel(),
            _spec_with_nodes(
                [{"id": "a", "op": "EMA", "inputs": ["ghost"], "params": {"window": 5}}],
                entry_long_expr="a > 0.0",
            ),
        )

    with pytest.raises(ValueError, match="conflicts with a base column"):
        compiler.compile_lazyframe(
            _panel(),
            _spec_with_nodes(
                [{"id": "close", "op": "EMA", "inputs": ["close"], "params": {"window": 5}}],
                entry_long_expr="close > 0.0",
            ),
        )


def test_inverse_volatility_sizing_requires_declared_vol_node() -> None:
    with pytest.raises(ValidationError, match="vol_input_node"):
        _spec_with_nodes(
            [{"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}}],
            sizing={
                "method": "INVERSE_VOLATILITY_TARGET",
                "target_annual_vol": 0.12,
                "vol_input_node": "missing_vol",
            },
        )


def test_position_state_machine_transitions() -> None:
    struct = pl.Series(
        [
            {"_raw_entry": 1, "_exit_long": False, "_exit_short": False},
            {"_raw_entry": 0, "_exit_long": True, "_exit_short": False},
            {"_raw_entry": 0, "_exit_long": False, "_exit_short": False},
            {"_raw_entry": -1, "_exit_long": False, "_exit_short": False},
            {"_raw_entry": 0, "_exit_long": False, "_exit_short": True},
        ]
    )

    states = Stage06DeclarativeCompiler._resolve_position_state(struct)

    assert states.to_list() == [1, 0, 0, -1, 0]


def test_position_state_machine_enforces_max_holding() -> None:
    # LONG opened once at bar 0 and never closed by features: the cap closes it
    # after 3 bars of holding (age 1, 2, 3), leaving bars 3+ flat.
    entries = [1, 0, 0, 0, 0, 0]
    struct = pl.Series(
        [{"_raw_entry": e, "_exit_long": False, "_exit_short": False} for e in entries]
    )
    states = Stage06DeclarativeCompiler._resolve_position_state(struct, max_hold_long=3)
    assert states.to_list() == [1, 1, 1, 0, 0, 0]

    # Re-entering after the time stop restarts the clock.
    entries_reentry = [1, 0, 0, 1, 0]
    struct_reentry = pl.Series(
        [{"_raw_entry": e, "_exit_long": False, "_exit_short": False} for e in entries_reentry]
    )
    states_reentry = Stage06DeclarativeCompiler._resolve_position_state(
        struct_reentry, max_hold_long=2
    )
    assert states_reentry.to_list() == [1, 1, 0, 1, 1]


def test_split_max_holding_clause_extracts_or_ed_cap() -> None:
    from strategy_finder.stages.s06_declarative_compiler import split_max_holding_clause

    remaining, bound = split_max_holding_clause("funding_zscore >= -0.3 OR holding_bars >= 36")
    assert remaining == "funding_zscore >= -0.3"
    assert bound == 36

    remaining, bound = split_max_holding_clause("holding_bars >= 36")
    assert remaining is None
    assert bound == 36

    # ``> N`` on an integer counter is exactly ``>= N + 1``.
    remaining, bound = split_max_holding_clause("close > 1 OR holding_bars > 36")
    assert remaining == "close > 1"
    assert bound == 37

    # No mention leaves the expression untouched.
    assert split_max_holding_clause("close > 1") == ("close > 1", None)


def test_split_max_holding_clause_rejects_unsupported_forms() -> None:
    from strategy_finder.stages.s06_declarative_compiler import split_max_holding_clause

    for expr in (
        "holding_bars < 36",
        "holding_bars >= 0",
        "close > 1 AND holding_bars >= 36",
        "holding_bars >= 10 OR holding_bars >= 36",
        "holding_bars >= close",
        "holding_bars >= 36 OR close > 1 OR holding_bars >= 5",
    ):
        with pytest.raises(ValueError):
            split_max_holding_clause(expr)


def test_compile_accepts_holding_bars_time_stop() -> None:
    # The canonical manifest (docs/02) uses ``OR holding_bars >= N`` in its exit
    # expressions; the compiler must accept it instead of rejecting an undeclared
    # column. Exact cap semantics are covered by the state-machine test above.
    raw = _spec().model_dump()
    raw["signal_and_sizing"]["exit_long_expr"] = "ret_1b <= 0.0 OR holding_bars >= 5"
    raw["signal_and_sizing"]["exit_short_expr"] = "ret_1b >= 0.0 OR holding_bars >= 5"
    spec = CompiledManifestSpec.model_validate(raw)

    compiled = Stage06DeclarativeCompiler().compile_lazyframe(_panel(), spec).collect()
    positions = compiled["position_side"]

    assert set(positions.unique().to_list()) <= {-1, 0, 1}
    assert (positions != 0).any()


def test_compute_weights_handles_flat_inverse_vol_and_gross_clamp() -> None:
    from strategy_finder.stages.s06_declarative_compiler import SizingSpec

    equal = SizingSpec(method="EQUAL_WEIGHT", max_weight_per_asset=0.5, max_gross_leverage=2.0)
    flat = Stage06DeclarativeCompiler.compute_weights(
        pl.Series([0, 0]), pl.Series([0.1, 0.1]), equal
    )
    assert flat.to_list() == [0.0, 0.0]

    weights = Stage06DeclarativeCompiler.compute_weights(
        pl.Series([1, 1, 0]), pl.Series([0.1, 0.1, 0.1]), equal
    )
    assert weights.to_list() == pytest.approx([0.5, 0.5, 0.0])

    inv = SizingSpec(
        method="INVERSE_VOLATILITY_TARGET",
        target_annual_vol=0.2,
        max_weight_per_asset=1.0,
        max_gross_leverage=0.5,
    )
    clamped = Stage06DeclarativeCompiler.compute_weights(
        pl.Series([1, 1]), pl.Series([0.1, 0.1]), inv
    )
    assert clamped.to_list() == pytest.approx([0.25, 0.25])


class _FakeLakehouse:
    def __init__(self, symbols: list[str]) -> None:
        self.symbols = symbols
        self.panel_calls = 0

    def resolve_rolling_universe(self, as_of_utc, spec):  # noqa: ANN001
        return self.symbols

    def load_point_in_time_panel(
        self, symbols, cadence, start_utc, end_utc, decision_offset_ms, universe_filter=None
    ):
        self.panel_calls += 1
        return _panel()


class _FakeManifestStore:
    def __init__(self, raw_yaml: str) -> None:
        self.raw_yaml = raw_yaml
        self.saved = 0

    async def load_campaign_manifest_yaml(self, campaign_id: str):
        return self.raw_yaml, datetime(2023, 11, 14, tzinfo=UTC), datetime(2023, 11, 15, tzinfo=UTC)

    async def save_compiled_panel_cache(self, campaign_id: str, lf):
        self.saved += 1
        return f"cache/{campaign_id}_compiled.parquet"


def _ctx():
    from uuid import uuid4

    from strategy_finder.domain.state_machine import CampaignContext, CampaignState

    return CampaignContext(
        campaign_id=uuid4(),
        hypothesis_id=uuid4(),
        current_state=CampaignState.PIT_DATA_LOCKED,
        last_evidence_hash="0" * 64,
        initial_capital_brl=5000.0,
        allocated_compute_budget_sec=10.0,
        consumed_compute_sec=0.0,
    )


def _yaml_for(spec: CompiledManifestSpec) -> str:
    import yaml

    return yaml.safe_dump(spec.model_dump(mode="json"))


def test_execute_requires_ports() -> None:
    import asyncio

    with pytest.raises(RuntimeError, match="requires a lakehouse"):
        asyncio.run(Stage06DeclarativeCompiler().execute(_ctx()))


def test_execute_rejects_empty_universe() -> None:
    import asyncio

    compiler = Stage06DeclarativeCompiler(
        lakehouse=_FakeLakehouse([]),
        manifest_store=_FakeManifestStore(
            _yaml_for(_spec_with_nodes([{"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"]}]))
        ),
    )

    outcome = asyncio.run(compiler.execute(_ctx()))

    assert outcome.next_state.value == "REJECTED_DATA_INADMISSIBLE"
    assert "No asset passed" in outcome.evidence_payload["reason"]


def test_execute_compiles_and_caches_the_panel() -> None:
    import asyncio

    base_spec = _spec_with_nodes([{"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"]}])
    compiled = Stage06DeclarativeCompiler().compile_lazyframe(_panel(), base_spec).collect()
    last = compiled.row(compiled.height - 1, named=True)
    side = int(last["position_side"])
    parity = {
        "test_cases": [
            {
                "timestamp_utc": datetime.fromtimestamp(
                    last["timestamp_us"] / 1e6, tz=UTC
                ).isoformat(),
                "symbol": "BTCUSDT",
                "expected_nodes": {"ret_1b": float(last["ret_1b"])},
                "expected_signal": "LONG" if side > 0 else "SHORT" if side < 0 else "FLAT",
                "expected_target_weight": float(last["target_weight"]),
            }
        ]
    }
    store = _FakeManifestStore(
        _yaml_for(
            _spec_with_nodes(
                [{"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"]}],
                parity=parity,
            )
        )
    )
    compiler = Stage06DeclarativeCompiler(
        lakehouse=_FakeLakehouse(["BTCUSDT"]), manifest_store=store
    )

    outcome = asyncio.run(compiler.execute(_ctx()))

    assert outcome.next_state.value == "06_COMPILED_DAG"
    assert outcome.evidence_payload["universe_count"] == 1
    assert outcome.evidence_payload["dag_node_count"] == 1
    assert store.saved == 1


def test_execute_rejects_parity_divergence() -> None:
    import asyncio

    panel = _panel().collect()
    last = panel.row(panel.height - 1, named=True)
    parity = {
        "test_cases": [
            {
                "timestamp_utc": datetime.fromtimestamp(
                    last["timestamp_us"] / 1e6, tz=UTC
                ).isoformat(),
                "symbol": "BTCUSDT",
                "expected_nodes": {"ret_1b": 123.0},
                "expected_signal": "FLAT",
                "expected_target_weight": 0.0,
            }
        ]
    }
    compiler = Stage06DeclarativeCompiler(
        lakehouse=_FakeLakehouse(["BTCUSDT"]),
        manifest_store=_FakeManifestStore(
            _yaml_for(
                _spec_with_nodes(
                    [{"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"]}],
                    parity=parity,
                )
            )
        ),
    )

    outcome = asyncio.run(compiler.execute(_ctx()))

    assert outcome.next_state.value == "REJECTED_DATA_INADMISSIBLE"
    assert outcome.evidence_payload["parity_errors"]


def test_golden_vector_missing_timestamp_is_reported() -> None:
    compiler = Stage06DeclarativeCompiler()
    compiled = compiler.compile_lazyframe(_panel(), _spec())
    parity = ParityVerificationSpec(
        test_cases=[
            GoldenTestCase(
                timestamp_utc=datetime(1999, 1, 1, tzinfo=UTC),
                symbol="BTCUSDT",
                expected_nodes={"ret_1b": 0.0},
                expected_signal="FLAT",
                expected_target_weight=0.0,
            )
        ]
    )

    errors = compiler._verify_golden_vectors(compiled, parity)

    assert errors and "missing from panel" in errors[0]


def test_safe_ast_rejects_forbidden_syntax_and_operators() -> None:
    with pytest.raises(ValueError, match="Chained comparisons"):
        compile_boolean_expr_to_polars("close > 1 > 0", {"close"})
    with pytest.raises(ValueError, match="Unsupported comparator"):
        compile_boolean_expr_to_polars("close in [1]", {"close"})
    with pytest.raises(ValueError, match="Unary operator not allowed"):
        compile_boolean_expr_to_polars("-close < 0", {"close"})
    with pytest.raises(ValueError, match="Boolean operands"):
        compile_boolean_expr_to_polars("1 and 2", {"close"})
    with pytest.raises(ValueError, match="must resolve to a boolean"):
        compile_boolean_expr_to_polars("1", {"close"})
    with pytest.raises(ValueError, match="Syntax forbidden"):
        compile_boolean_expr_to_polars("abs(close) > 0", {"close"})


def test_safe_ast_supports_not_and_negative_constants() -> None:
    expr = compile_boolean_expr_to_polars("NOT close > 1 and -1 < close", {"close"})
    result = pl.DataFrame({"close": [0.5, 2.0]}).select(expr.alias("ok"))

    assert result["ok"].to_list() == [True, False]


def test_small_window_is_rejected_by_schema() -> None:
    with pytest.raises(ValidationError, match="window"):
        DagNodeSpec(id="bad", op="EMA", inputs=["close"], params={"window": 1})


def test_boolean_mixing_expression_and_scalar_is_rejected() -> None:
    with pytest.raises(ValueError, match="Boolean operands"):
        compile_boolean_expr_to_polars("close > 0 and 1", {"close"})


def test_stage_name_is_stable() -> None:
    assert Stage06DeclarativeCompiler().stage_name == "stage_06_declarative_compiler"


def test_from_manifest_maps_the_full_strategy_manifest_v1() -> None:
    from pathlib import Path

    import yaml

    document = yaml.safe_load(Path("examples/production_manifest.example.yaml").read_text("utf-8"))
    spec = CompiledManifestSpec.from_manifest(document)

    assert spec.base_cadence == "5m"
    assert spec.decision_offset_ms == 150
    assert spec.universe_filter.max_assets == 25
    assert spec.universe_filter.min_adv_30d_usdt == 150_000_000
    assert spec.signal_and_sizing.entry_long_expr.startswith("funding_zscore < -2.2")
    assert spec.signal_and_sizing.exit_long_expr.endswith("holding_bars >= 36")
    assert spec.maker_offset_bps == 0.5
    assert len(spec.parity_verification.test_cases) == 1


def test_from_manifest_accepts_the_flattened_spec() -> None:
    compiled = _spec()
    assert CompiledManifestSpec.from_manifest(compiled.model_dump()) == compiled


@pytest.mark.parametrize(
    "params",
    [
        {"bogus": 1},
        {"lag": 1.5},
        {"window": 1},
        {"min_periods": 0},
        {"window": 5, "min_periods": 9},
        {"annualize_factor": 0},
        {"annualize_factor": -3.0},
    ],
)
def test_dag_node_params_are_validated(params: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DagNodeSpec(id="bad", op="LOG_RETURN", inputs=["close"], params=params)  # type: ignore[arg-type]


def test_dag_node_arity_is_validated() -> None:
    with pytest.raises(ValidationError, match="BOOK_SPREAD_BPS requires exactly 2"):
        DagNodeSpec(id="spread", op="BOOK_SPREAD_BPS", inputs=["best_bid"])
    with pytest.raises(ValidationError, match="requires exactly 1"):
        DagNodeSpec(id="ret", op="LOG_RETURN", inputs=["close", "open"], params={"lag": 1})


def test_topological_order_rejects_duplicate_ids() -> None:
    node = DagNodeSpec(id="a", op="LOG_RETURN", inputs=["close"], params={"lag": 1})
    with pytest.raises(ValueError, match="Duplicate DAG node ids"):
        Stage06DeclarativeCompiler.topological_order([node, node])


def test_inverse_vol_target_requires_cadence_annualized_vol_node() -> None:
    document = _spec().model_dump()
    for node in document["feature_dag"]["nodes"]:
        if node["id"] == "vol_24":
            node["params"]["annualize_factor"] = 252
    with pytest.raises(ValidationError, match="annualised"):
        CompiledManifestSpec.model_validate(document)


def test_orphan_dag_nodes_are_rejected() -> None:
    document = _spec().model_dump()
    document["feature_dag"]["nodes"].append(
        {
            "id": "orphan_1",
            "op": "LOG_RETURN",
            "inputs": ["close"],
            "params": {"lag": 1},
            "dtype": "float32",
        }
    )
    with pytest.raises(ValidationError, match="not consumed"):
        CompiledManifestSpec.model_validate(document)


def test_from_manifest_flattened_maker_offset_maps_to_execution_policy() -> None:
    document = _spec().model_dump()
    document.pop("execution_policy")
    document["maker_offset_bps"] = 2.5
    spec = CompiledManifestSpec.from_manifest(document)
    assert spec.execution_policy.maker_offset_bps == 2.5


def test_rolling_node_without_window_param_fails_compile() -> None:
    spec = _spec_with_nodes(
        [
            {"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}},
            {
                "id": "vol_24",
                "op": "ROLLING_STD",
                "inputs": ["ret_1b"],
                "params": {"min_periods": 2},
            },
        ],
        entry_long_expr="vol_24 > 0.0",
    )
    with pytest.raises(ValueError, match="missing param 'window'"):
        Stage06DeclarativeCompiler().compile_lazyframe(_panel(), spec).collect()


def test_compile_rejects_sizing_vol_node_absent_from_dag() -> None:
    # Defense-in-depth: the CompiledManifestSpec validator normally guarantees
    # the vol node exists; bypass it (model_construct) to pin the compile-time
    # guard for specs assembled without validation.
    spec = _spec()
    ret_node = spec.feature_dag.nodes[0]
    spec.feature_dag = FeatureDagSpec.model_construct(warmup_bars=5, nodes=[ret_node])
    with pytest.raises(ValueError, match="Missing volatility node"):
        Stage06DeclarativeCompiler().compile_lazyframe(_panel(), spec).collect()


def test_compile_rejects_non_integer_window_param() -> None:
    # DagNodeSpec validation coerces integral params (and bools to 1), so the
    # _int_param guard is reachable only for specs built without validation.
    for bad_window in (2.5, True):
        spec = _spec_with_nodes(
            [
                {"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}},
                {
                    "id": "vol_24",
                    "op": "ROLLING_STD",
                    "inputs": ["ret_1b"],
                    "params": {"window": 5, "min_periods": 2},
                },
            ],
            entry_long_expr="vol_24 > 0.0",
        )
        spec.feature_dag.nodes[1] = DagNodeSpec.model_construct(
            id="vol_24",
            op="ROLLING_STD",
            inputs=["ret_1b"],
            params={"window": bad_window, "min_periods": 2},
            dtype="float32",
        )
        with pytest.raises(ValueError, match="must be an integer"):
            Stage06DeclarativeCompiler().compile_lazyframe(_panel(), spec).collect()
