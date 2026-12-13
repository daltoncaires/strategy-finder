"""Unit tests for Stages 02, 03, 06, 07, 09 and the BRL benchmark ETL."""

import asyncio
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from strategy_finder.domain.state_machine import CampaignState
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
