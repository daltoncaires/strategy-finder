"""Unit tests for Stages 02, 03, 06, 07, 09 and the BRL benchmark ETL."""

import asyncio
import dataclasses
import json
import math
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from strategy_finder.domain.state_machine import CampaignContext, CampaignState
from strategy_finder.etl.brl_macro_etl import compute_tesouro_selic_net_return
from strategy_finder.stages.s02_hypothesis_factory import Stage02HypothesisFactory
from strategy_finder.stages.s03_feasibility import (
    ExchangeContractSpec,
    FeasibilityInput,
    Stage03EconomicFeasibility,
    evaluate_per_contract,
)
from strategy_finder.stages.s07_research_engine import (
    MicrostructureConfig,
    SimulationArtifactResult,
    Stage07UniversalResearchEngine,
)
from strategy_finder.stages.s09_economic_qualification import (
    BRLAccountingInputs,
    Stage09EconomicQualification,
    compute_brl_returns,
)


def test_stage02_empty_blueprints_fails_closed() -> None:
    factory = Stage02HypothesisFactory()
    outcome = factory.execute([], {}, [])
    assert outcome.next_state == CampaignState.REJECTED_FEASIBILITY


def test_stage03_rejects_below_annual_hurdle() -> None:
    gate = Stage03EconomicFeasibility()
    inp = FeasibilityInput(
        initial_capital_brl=50_000.0,
        usd_brl_rate=5.5,
        annual_hurdle_brl=0.1804,
        expected_annual_gross_return_brl=0.12,
        max_gross_leverage=2.0,
        target_concurrent_positions=5,
        maker_ratio=0.5,
        median_spread_bps=1.5,
        bar_volatility_pct=0.005,
        avg_holding_bars=12.0,
        min_notional_usdt=10.0,
        adv_30d_usdt=150_000_000.0,
    )
    outcome = gate.execute(inp)
    assert outcome.next_state == CampaignState.REJECTED_FEASIBILITY
    assert outcome.failure_taxonomy == "BELOW_SELIC_HURDLE"


def _feasible_input() -> FeasibilityInput:
    return FeasibilityInput(
        initial_capital_brl=50_000.0,
        usd_brl_rate=5.5,
        annual_hurdle_brl=0.1804,
        expected_annual_gross_return_brl=0.25,
        max_gross_leverage=2.0,
        target_concurrent_positions=5,
        maker_ratio=0.5,
        median_spread_bps=1.5,
        bar_volatility_pct=0.005,
        avg_holding_bars=12.0,
        min_notional_usdt=10.0,
        adv_30d_usdt=150_000_000.0,
    )


@pytest.mark.parametrize(
    "field",
    [
        "initial_capital_brl",
        "usd_brl_rate",
        "annual_hurdle_brl",
        "expected_annual_gross_return_brl",
        "max_gross_leverage",
        "maker_ratio",
        "median_spread_bps",
        "bar_volatility_pct",
        "avg_holding_bars",
        "min_notional_usdt",
        "adv_30d_usdt",
    ],
)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_stage03_rejects_non_finite_inputs(field: str, bad: float) -> None:
    inp = dataclasses.replace(_feasible_input(), **{field: bad})
    with pytest.raises(ValueError):
        Stage03EconomicFeasibility().execute(inp)


def test_stage03_per_contract_rejects_non_finite_inputs() -> None:
    spec = ExchangeContractSpec(
        symbol="BTCUSDT",
        min_notional_usdt=5.0,
        step_size=0.001,
        tick_size=0.1,
        mark_price_usdt=100.0,
        median_spread_bps=1.0,
        bar_volatility_pct=0.004,
        adv_30d_usdt=250_000_000.0,
    )
    scalars = {
        "initial_capital_brl": 50_000.0,
        "usd_brl_rate": 5.5,
        "max_gross_leverage": 2.0,
        "target_concurrent_positions": 1,
        "maker_ratio": 0.5,
        "avg_holding_bars": 12.0,
    }
    with pytest.raises(ValueError, match="Invalid contract spec"):
        evaluate_per_contract(
            [dataclasses.replace(spec, mark_price_usdt=math.nan)], **scalars
        )
    with pytest.raises(ValueError, match="must be finite"):
        evaluate_per_contract([spec], **{**scalars, "initial_capital_brl": math.nan})


@pytest.mark.parametrize(
    "override",
    [
        {"maker_ratio": 1.2},
        {"usd_brl_rate": 0.0},
        {"initial_capital_brl": -1.0},
        {"target_concurrent_positions": 0},
        {"max_gross_leverage": 0.0},
        {"adv_30d_usdt": 0.0},
        {"min_notional_usdt": -1.0},
        {"median_spread_bps": -0.1},
        {"avg_holding_bars": 0.0},
    ],
)
def test_stage03_execute_rejects_invalid_scalars(override: dict[str, object]) -> None:
    inp = dataclasses.replace(_feasible_input(), **override)
    with pytest.raises(ValueError):
        Stage03EconomicFeasibility().execute(inp)


@pytest.mark.parametrize(
    "override",
    [
        {"maker_ratio": 2.0},
        {"usd_brl_rate": -1.0},
        {"initial_capital_brl": 0.0},
        {"target_concurrent_positions": 0},
        {"max_gross_leverage": 0.0},
        {"avg_holding_bars": 0.0},
    ],
)
def test_stage03_per_contract_rejects_invalid_scalars(override: dict[str, object]) -> None:
    spec = ExchangeContractSpec(
        symbol="BTCUSDT",
        min_notional_usdt=5.0,
        step_size=0.001,
        tick_size=0.1,
        mark_price_usdt=100.0,
        median_spread_bps=1.0,
        bar_volatility_pct=0.004,
        adv_30d_usdt=250_000_000.0,
    )
    scalars: dict[str, object] = {
        "initial_capital_brl": 50_000.0,
        "usd_brl_rate": 5.5,
        "max_gross_leverage": 2.0,
        "target_concurrent_positions": 1,
        "maker_ratio": 0.5,
        "avg_holding_bars": 12.0,
    }
    with pytest.raises(ValueError):
        evaluate_per_contract([spec], **{**scalars, **override})


def test_stage03_execute_rejects_insufficient_capacity() -> None:
    inp = dataclasses.replace(_feasible_input(), initial_capital_brl=10.0)
    outcome = Stage03EconomicFeasibility().execute(inp)
    assert outcome.next_state == CampaignState.REJECTED_FEASIBILITY
    assert outcome.failure_taxonomy == "INSUFFICIENT_CAPACITY"


def test_stage03_execute_rejects_cost_friction() -> None:
    inp = dataclasses.replace(_feasible_input(), bar_volatility_pct=1e-7)
    outcome = Stage03EconomicFeasibility().execute(inp)
    assert outcome.next_state == CampaignState.REJECTED_FEASIBILITY
    assert outcome.failure_taxonomy == "COST_FRICTION_EXCEEDED"


def _brl_inputs(**overrides: object) -> BRLAccountingInputs:
    base: dict[str, object] = {
        "initial_capital_brl": 50_000.0,
        "strategy_return_usdt": 0.25,
        "usd_brl_entry_ask": 5.5,
        "usd_brl_exit_bid": 5.5,
        "tesouro_selic_net_brl_return": 0.1134,
        "selic_effective_return": 0.11,
        "sofr_return": 0.045,
        "horizon_years": 1.0,
        "max_drawdown_oos": 0.06,
    }
    base.update(overrides)
    return BRLAccountingInputs(**base)  # type: ignore[arg-type]


def test_stage09_non_finite_inputs_reject_with_clean_evidence() -> None:
    outcome = Stage09EconomicQualification().evaluate(
        _brl_inputs(strategy_return_usdt=math.nan)
    )
    assert outcome.next_state == CampaignState.REJECTED_ECONOMIC_HURDLE
    assert outcome.failure_taxonomy == "BELOW_SELIC_HURDLE"
    assert outcome.evidence_payload == {"reason": "non_finite_inputs"}
    assert "NaN" not in json.dumps(outcome.evidence_payload)


def test_stage09_invalid_inputs_reject() -> None:
    outcome = Stage09EconomicQualification().evaluate(_brl_inputs(initial_capital_brl=-100.0))
    assert outcome.next_state == CampaignState.REJECTED_ECONOMIC_HURDLE
    assert outcome.evidence_payload == {"reason": "invalid_inputs"}


def test_stage09_non_finite_computed_returns_reject() -> None:
    outcome = Stage09EconomicQualification().evaluate(
        _brl_inputs(
            initial_capital_brl=1e308,
            usd_brl_entry_ask=1.0,
            usd_brl_exit_bid=1.0,
            strategy_return_usdt=1e308,
        )
    )
    assert outcome.next_state == CampaignState.REJECTED_ECONOMIC_HURDLE
    assert outcome.evidence_payload == {"reason": "non_finite_computed_returns"}


def test_stage09_legacy_execute_rejects_non_finite() -> None:
    outcome = Stage09EconomicQualification().execute(math.inf, 0.1, 0.11, 0.05)
    assert outcome.next_state == CampaignState.REJECTED_ECONOMIC_HURDLE
    assert outcome.evidence_payload == {"reason": "non_finite_or_invalid_inputs"}


def test_stage03_per_contract_rejects_when_friction_eats_the_move() -> None:
    spec = ExchangeContractSpec(
        symbol="BTCUSDT",
        min_notional_usdt=5.0,
        step_size=0.001,
        tick_size=0.1,
        mark_price_usdt=100.0,
        median_spread_bps=1.0,
        bar_volatility_pct=1e-7,
        adv_30d_usdt=250_000_000.0,
    )
    outcome = evaluate_per_contract(
        [spec],
        initial_capital_brl=50_000.0,
        usd_brl_rate=5.5,
        max_gross_leverage=2.0,
        target_concurrent_positions=1,
        maker_ratio=0.5,
        avg_holding_bars=12.0,
    )
    assert outcome.next_state == CampaignState.REJECTED_FEASIBILITY
    assert outcome.failure_taxonomy == "COST_FRICTION_EXCEEDED"
    assert outcome.evidence_payload["viable_after_friction_count"] == 0
    assert outcome.evidence_payload["sample_diagnostics"]


def test_stage09_drawdown_breach_rejects_despite_excess_return() -> None:
    outcome = Stage09EconomicQualification().evaluate(_brl_inputs(max_drawdown_oos=0.5))
    assert outcome.next_state == CampaignState.REJECTED_ECONOMIC_HURDLE
    assert outcome.failure_taxonomy == "DRAWDOWN_LIMIT_BREACHED"


def test_stage09_below_hurdle_rejects() -> None:
    outcome = Stage09EconomicQualification().evaluate(_brl_inputs(strategy_return_usdt=-0.5))
    assert outcome.next_state == CampaignState.REJECTED_ECONOMIC_HURDLE
    assert outcome.failure_taxonomy == "BELOW_SELIC_HURDLE"
    assert outcome.evidence_payload["reason"] == "BELOW_SELIC_HURDLE"


def test_stage09_legacy_execute_gates_drawdown_and_hurdle() -> None:
    gate = Stage09EconomicQualification()
    assert gate.stage_name == "stage_09_economic_qualification"

    drawdown = gate.execute(0.9, 0.9, 0.11, 0.5)
    assert drawdown.next_state == CampaignState.REJECTED_ECONOMIC_HURDLE
    assert drawdown.failure_taxonomy == "DRAWDOWN_LIMIT_BREACHED"

    below = gate.execute(-0.5, -0.4, 0.11, 0.05)
    assert below.next_state == CampaignState.REJECTED_ECONOMIC_HURDLE
    assert below.failure_taxonomy == "BELOW_SELIC_HURDLE"

    qualified = gate.execute(0.9, 0.8, 0.11, 0.05)
    assert qualified.next_state == CampaignState.ECONOMICALLY_QUALIFIED


def test_stage07_requires_microstructure_config() -> None:
    with pytest.raises(ValueError, match="MicrostructureConfig is required"):
        Stage07UniversalResearchEngine()
    with pytest.raises(ValueError, match="usd_brl_initial_rate must be > 0"):
        Stage07UniversalResearchEngine(MicrostructureConfig(usd_brl_initial_rate=0.0))


def test_stage07_execute_requires_pit_loader() -> None:
    import asyncio

    engine = Stage07UniversalResearchEngine(MicrostructureConfig(usd_brl_initial_rate=5.5))
    ctx = CampaignContext(
        campaign_id=uuid4(),
        hypothesis_id=uuid4(),
        current_state=CampaignState.COMPILED_DAG,
        last_evidence_hash="0" * 64,
        initial_capital_brl=50_000.0,
        allocated_compute_budget_sec=3600.0,
        consumed_compute_sec=0.0,
    )
    with pytest.raises(RuntimeError, match="PiT market data loader"):
        asyncio.run(engine.execute(ctx))


def test_stage06_equal_weight_sizing() -> None:
    pl = pytest.importorskip("polars")
    from strategy_finder.stages.s06_declarative_compiler import (
        SizingSpec,
        Stage06DeclarativeCompiler,
    )

    signals = pl.Series("sig", [1, -1, 0, 1])
    vols = pl.Series("vol", [0.2, 0.3, 0.1, 0.4])
    sizing = SizingSpec(method="EQUAL_WEIGHT", max_weight_per_asset=0.5, max_gross_leverage=2.0)
    weights = Stage06DeclarativeCompiler.compute_weights(signals, vols, sizing)
    assert abs(weights[0] - 1.0 / 3.0) < 1e-6
    assert abs(weights[1] + 1.0 / 3.0) < 1e-6
    assert weights[2] == 0.0


def test_stage07_simulation_runs_without_liquidation() -> None:
    cfg = MicrostructureConfig(usd_brl_initial_rate=5.5)
    engine = Stage07UniversalResearchEngine(cfg)
    prices = np.full((50, 2), 100.0)
    weights = np.full((50, 2), 0.25)
    funding = np.zeros((50, 2))
    cuts = np.zeros(50, dtype=bool)
    outcome = engine.evaluate_variants(10_000.0, prices, [weights], funding, cuts)
    assert outcome.next_state == CampaignState.SIMULATION_COMPLETED


def test_stage09_economic_qualification_passes_above_hurdle() -> None:
    gate = Stage09EconomicQualification()
    outcome = gate.execute(
        artifact_return_brl_hedged=0.22,
        artifact_return_brl_unhedged=0.25,
        tesouro_selic_net_brl=0.1134,
        max_drawdown_oos=0.06,
        horizon_days=252,
    )
    assert outcome.next_state == CampaignState.ECONOMICALLY_QUALIFIED


def test_brl_tesouro_selic_net_return() -> None:
    net = compute_tesouro_selic_net_return(1000.0, 1120.0, 365)
    assert 0.08 < net < 0.12


def test_stage09_dual_ledger_decomposition_and_gate() -> None:
    inp = BRLAccountingInputs(
        initial_capital_brl=50_000.0,
        strategy_return_usdt=0.25,
        usd_brl_entry_ask=5.5,
        usd_brl_exit_bid=5.5,
        tesouro_selic_net_brl_return=0.1134,
        selic_effective_return=0.11,
        sofr_return=0.045,
        horizon_years=1.0,
        max_drawdown_oos=0.06,
    )
    metrics = compute_brl_returns(inp)
    assert metrics["artifact_brl_hedged_return"] > 0.0
    assert metrics["delta_r_brl_hedged"] > 0.067
    outcome = Stage09EconomicQualification().evaluate(inp)
    assert outcome.next_state == CampaignState.ECONOMICALLY_QUALIFIED


def test_stage07_records_best_variant_position_for_stage08(tmp_path) -> None:
    engine = Stage07UniversalResearchEngine(
        MicrostructureConfig(usd_brl_initial_rate=5.5),
        variant_indices=[0, 5],
        output_dir=tmp_path,
    )
    engine._loader = SimpleNamespace(load_aligned_panel=lambda campaign_id, idx: None)
    results = {
        0: SimulationArtifactResult(0, 1, 10.0, 1.0, 0.0, 9.0, False, 0.1, 0.5, "a"),
        5: SimulationArtifactResult(5, 1, 10.0, 1.0, 0.0, 9.0, False, 0.1, 2.5, "b"),
    }
    engine._simulate_single_variant = lambda ctx, idx, lf: results[idx]

    outcome = asyncio.run(engine.execute(SimpleNamespace(campaign_id="c")))

    assert outcome.next_state == CampaignState.SIMULATION_COMPLETED
    assert engine.last_best_variant_position == 1
    winner = (tmp_path / "c_winner.json").read_text(encoding="utf-8")
    assert '"best_variant_position": 1' in winner
    assert '"best_variant_index": 5' in winner


def test_stage07_clears_winner_when_every_variant_liquidates(tmp_path) -> None:
    engine = Stage07UniversalResearchEngine(
        MicrostructureConfig(usd_brl_initial_rate=5.5),
        variant_indices=[0],
        output_dir=tmp_path,
    )
    engine._loader = SimpleNamespace(load_aligned_panel=lambda campaign_id, idx: None)
    engine._simulate_single_variant = lambda ctx, idx, lf: SimulationArtifactResult(
        0, 1, -10.0, 1.0, 0.0, -11.0, True, 1.0, 0.0, "a"
    )

    outcome = asyncio.run(engine.execute(SimpleNamespace(campaign_id="c")))

    assert outcome.next_state == CampaignState.REJECTED_INSOLVENCY
    assert engine.last_best_variant_position is None
