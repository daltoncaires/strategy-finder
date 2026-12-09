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
