"""Tests for the stage registry wiring in ``orchestration/pipeline.py``."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import pytest

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.orchestration.pipeline import PipelineDependencies, build_stage_registry
from strategy_finder.stages.s01_economic_intelligence import (
    IntelligenceBrief,
    JsonLiteratureCatalog,
)
from strategy_finder.stages.s03_feasibility import ExchangeContractSpec, FeasibilityInput
from strategy_finder.stages.s08_scientific_validation import Stage08ScientificValidation
from strategy_finder.stages.s09_economic_qualification import BRLAccountingInputs

_CTX = SimpleNamespace(campaign_id=UUID(int=1))


def _feasibility() -> FeasibilityInput:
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


def _econ() -> BRLAccountingInputs:
    return BRLAccountingInputs(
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


def _deps(**overrides: object) -> PipelineDependencies:
    base: dict[str, object] = {
        "feasibility_input": _feasibility(),
        "planned_bars": 3_000,
        "calibration_hash": "c" * 64,
        "calibration_passed": True,
        "compiler": SimpleNamespace(stage_name="compiler"),
        "engine": SimpleNamespace(stage_name="engine"),
        "stage08_validator": Stage08ScientificValidation(),
        "econ_inputs": _econ(),
        "stage10": SimpleNamespace(stage_name="stage10"),
        "intelligence_brief": IntelligenceBrief(
            mechanism_family="FUNDING_IMBALANCE",
            market_friction=(
                "Perpetual funding payments every eight hours force crowded leveraged "
                "carry positions to converge toward the underlying index over time."
            ),
            literature_ref="TEST_REF",
            falsification_criterion=(
                "Funding extremes must not predict positive net returns after fees."
            ),
        ),
    }
    base.update(overrides)
    return PipelineDependencies(**base)  # type: ignore[arg-type]


def test_registry_maps_every_active_state() -> None:
    deps = _deps()
    registry = build_stage_registry(deps)
    assert set(registry) == {
        CampaignState.INTELLIGENCE_DRAFT,
        CampaignState.HYPOTHESIS_FORMULATED,
        CampaignState.FEASIBILITY_PASSED,
        CampaignState.CAMPAIGN_DESIGNED,
        CampaignState.PIT_DATA_LOCKED,
        CampaignState.COMPILED_DAG,
        CampaignState.SIMULATION_COMPLETED,
        CampaignState.STATISTICALLY_VALIDATED,
        CampaignState.ECONOMICALLY_QUALIFIED,
    }
    assert registry[CampaignState.PIT_DATA_LOCKED] is deps.compiler
    assert registry[CampaignState.COMPILED_DAG] is deps.engine
    # Stage 10 is wrapped so measured gate evidence can be injected as
    # validation_proofs before signing.
    assert registry[CampaignState.ECONOMICALLY_QUALIFIED].stage_name == (  # type: ignore[attr-defined]
        "stage_10_decision_knowledge"
    )
    assert all(executor.stage_name for executor in registry.values())


def test_stage01_uses_configured_brief() -> None:
    registry = build_stage_registry(_deps())
    outcome = registry[CampaignState.INTELLIGENCE_DRAFT].execute(_CTX)
    assert outcome.next_state == CampaignState.HYPOTHESIS_FORMULATED
    assert outcome.evidence_payload["mechanism_family"] == "FUNDING_IMBALANCE"


def test_stage01_discovers_from_literature_catalog(tmp_path: Path) -> None:
    catalog_path = tmp_path / "literature.json"
    catalog_path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "mechanism_family": "LIQUIDATION_CASCADE",
                        "market_friction": (
                            "Forced liquidations of over-leveraged perpetual positions create "
                            "transient, one-sided order-flow imbalance that exhausts itself "
                            "once margin calls clear."
                        ),
                        "falsification_criterion": (
                            "Liquidation bursts must not predict mean reversion "
                            "beyond round-trip costs."
                        ),
                        "literature_ref": "TEST_LIQ",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    deps = _deps(
        intelligence_brief=None,
        literature_source=JsonLiteratureCatalog(catalog_path),
    )
    outcome = build_stage_registry(deps)[CampaignState.INTELLIGENCE_DRAFT].execute(_CTX)
    assert outcome.next_state == CampaignState.HYPOTHESIS_FORMULATED
    assert outcome.evidence_payload["mechanism_family"] == "LIQUIDATION_CASCADE"


def test_stage03_and_stage04_lambdas() -> None:
    registry = build_stage_registry(_deps())
    feasibility = registry[CampaignState.HYPOTHESIS_FORMULATED].execute(_CTX)
    assert feasibility.next_state == CampaignState.FEASIBILITY_PASSED

    power_deficit = build_stage_registry(_deps(planned_bars=100))
    outcome = power_deficit[CampaignState.FEASIBILITY_PASSED].execute(_CTX)
    assert outcome.next_state == CampaignState.INCONCLUSIVE_POWER_DEFICIT
    assert outcome.failure_taxonomy == "COMPUTE_BUDGET_EXCEEDED"


def test_stage05_lambda_seals_merkle_root(tmp_path: Path) -> None:
    files = [tmp_path / "klines.parquet", tmp_path / "funding.parquet"]
    for index, path in enumerate(files):
        path.write_bytes(f"partition-{index}".encode())
    deps = _deps(dataset_paths=files, dataset_merkle_root=None)
    outcome = build_stage_registry(deps)[CampaignState.CAMPAIGN_DESIGNED].execute(_CTX)
    assert outcome.next_state == CampaignState.PIT_DATA_LOCKED
    assert len(outcome.evidence_payload["dataset_merkle_root"]) == 64


def test_stage08_accepts_matrix_or_provider() -> None:
    rng = np.random.default_rng(42)
    matrix = rng.normal(0.003, 0.01, size=(400, 1))

    direct = build_stage_registry(_deps(stage08_variant_returns=matrix))
    direct_outcome = direct[CampaignState.SIMULATION_COMPLETED].execute(_CTX)
    assert direct_outcome.next_state in {
        CampaignState.STATISTICALLY_VALIDATED,
        CampaignState.REJECTED_STATISTICAL,
    }
    assert "dsr" in direct_outcome.evidence_payload

    provided = build_stage_registry(_deps(stage08_returns_provider=lambda _ctx: matrix))
    provided_outcome = provided[CampaignState.SIMULATION_COMPLETED].execute(_CTX)
    assert provided_outcome.next_state == direct_outcome.next_state


def test_stage08_without_returns_fails_closed() -> None:
    registry = build_stage_registry(_deps())
    with pytest.raises(RuntimeError, match="requires a returns matrix"):
        registry[CampaignState.SIMULATION_COMPLETED].execute(_CTX)


def test_stage09_lambda_qualifies_economically() -> None:
    # Static placeholder path requires the explicit opt-out; the default
    # derive-from-simulation path refuses to qualify without campaign returns.
    registry = build_stage_registry(_deps(derive_econ_from_sim=False))
    outcome = registry[CampaignState.STATISTICALLY_VALIDATED].execute(_CTX)
    assert outcome.next_state == CampaignState.ECONOMICALLY_QUALIFIED


class _FakeCatalog:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    async def fetch_all_priors(self) -> dict[str, object]:
        return {}

    async def fetch_existing_signatures(self) -> list[dict[str, object]]:
        return []

    async def register_ranked_hypotheses(self, records: list[dict[str, object]]) -> int:
        self.records = records
        return len(records)


async def test_stage01_runs_stage02_when_catalog_is_wired(tmp_path: Path) -> None:
    catalog_path = tmp_path / "literature.json"
    catalog_path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "mechanism_family": "LIQUIDATION_CASCADE",
                        "market_friction": (
                            "Forced liquidations of over-leveraged perpetual positions create "
                            "transient, one-sided order-flow imbalance that exhausts itself "
                            "once margin calls clear."
                        ),
                        "falsification_criterion": (
                            "Liquidation bursts must not predict mean reversion "
                            "beyond round-trip costs."
                        ),
                        "literature_ref": "TEST_LIQ",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    catalog = _FakeCatalog()
    deps = _deps(
        intelligence_brief=None,
        literature_source=JsonLiteratureCatalog(catalog_path),
        hypothesis_catalog=catalog,
    )
    outcome = await build_stage_registry(deps)[CampaignState.INTELLIGENCE_DRAFT].execute(_CTX)
    assert outcome.next_state == CampaignState.HYPOTHESIS_FORMULATED
    assert outcome.evidence_payload["hypotheses_persisted"] == 1
    assert catalog.records[0]["code"] == "LIQUIDATION_CASCADE_1M"
    assert catalog.records[0]["mechanism_family"] == "LIQUIDATION_CASCADE"


async def test_stage05_fails_closed_when_calibration_not_registered() -> None:
    async def _lookup(_hash: str) -> bool:
        return False

    deps = _deps(dataset_merkle_root="a" * 64, calibration_lookup=_lookup)
    outcome = await build_stage_registry(deps)[CampaignState.CAMPAIGN_DESIGNED].execute(_CTX)
    assert outcome.next_state == CampaignState.REJECTED_DATA_INADMISSIBLE
    assert outcome.failure_taxonomy == "PIT_DATA_UNAVAILABLE"


async def test_stage08_bundle_selects_best_variant_and_stage09_derives_returns() -> None:
    import dataclasses

    from strategy_finder.orchestration.pipeline import ReturnsBundle

    matrix = np.full((400, 2), 0.001)
    matrix[:, 0] = -0.001
    bundle = ReturnsBundle(matrix=matrix, best_variant_idx=1)
    econ = dataclasses.replace(_econ(), strategy_return_usdt=-0.9, max_drawdown_oos=0.5)
    deps = _deps(
        stage08_returns_provider=lambda _ctx: bundle,
        econ_inputs=econ,
    )
    registry = build_stage_registry(deps)

    registry[CampaignState.SIMULATION_COMPLETED].execute(_CTX)
    assert deps.stage08_last_bundle is bundle

    outcome = registry[CampaignState.STATISTICALLY_VALIDATED].execute(_CTX)
    assert outcome.next_state == CampaignState.ECONOMICALLY_QUALIFIED
    assert outcome.evidence_payload["max_drawdown_oos"] == pytest.approx(0.0)


def test_stage08_uses_stage07_winner_position() -> None:
    captured: dict[str, object] = {}

    class _CapturingValidator:
        def evaluate(self, matrix: object, **kwargs: object) -> StageOutcome:
            captured["matrix"] = matrix
            captured.update(kwargs)
            return StageOutcome(next_state=CampaignState.STATISTICALLY_VALIDATED)

    matrix = np.zeros((20, 3))
    deps = _deps(
        stage08_validator=_CapturingValidator(),
        stage08_variant_returns=matrix,
        stage08_best_variant_idx=0,
        engine=SimpleNamespace(stage_name="engine", last_best_variant_position=2),
    )

    registry = build_stage_registry(deps)
    registry[CampaignState.SIMULATION_COMPLETED].execute(_CTX)

    assert captured["best_variant_idx"] == 2
    assert captured["matrix"].shape == (20, 3)


def test_stage08_ignores_out_of_range_stage07_position() -> None:
    captured: dict[str, object] = {}

    class _CapturingValidator:
        def evaluate(self, matrix: object, **kwargs: object) -> StageOutcome:
            captured["matrix"] = matrix
            captured.update(kwargs)
            return StageOutcome(next_state=CampaignState.STATISTICALLY_VALIDATED)

    deps = _deps(
        stage08_validator=_CapturingValidator(),
        stage08_variant_returns=np.zeros((20, 2)),
        stage08_best_variant_idx=1,
        engine=SimpleNamespace(stage_name="engine", last_best_variant_position=9),
    )

    build_stage_registry(deps)[CampaignState.SIMULATION_COMPLETED].execute(_CTX)

    assert captured["best_variant_idx"] == 1


def test_stage10_receives_validation_proofs_snapshot() -> None:
    class _Stage10:
        stage_name = "stage10"

        def __init__(self) -> None:
            self.provider = None

        def set_validation_proofs_provider(self, provider: object) -> None:
            self.provider = provider

        def execute(self, _ctx: object) -> StageOutcome:
            return StageOutcome(next_state=CampaignState.ADMITTED_SHADOW)

    stage10 = _Stage10()
    deps = _deps(
        stage10=stage10,
        last_gate_evidence={
            "dsr": 0.99,
            "pbo": 0.01,
            "oos_sharpe": None,
            "dataset_merkle_root": "sha256:abc",
            "unrelated_key": 1,
        },
    )

    registry = build_stage_registry(deps)
    registry[CampaignState.ECONOMICALLY_QUALIFIED].execute(_CTX)

    assert stage10.provider is not None
    assert stage10.provider(_CTX) == {
        "deflated_sharpe_ratio": 0.99,
        "pbo_probability": 0.01,
        "dataset_merkle_root": "sha256:abc",
    }


def test_stage01_empty_catalog_fails_closed() -> None:
    empty_source = SimpleNamespace(fetch_records=lambda: [])
    deps = _deps(intelligence_brief=None, literature_source=empty_source)
    registry = build_stage_registry(deps)

    with pytest.raises(RuntimeError, match="no candidate"):
        registry[CampaignState.INTELLIGENCE_DRAFT].execute(_CTX)


def test_stage01_blueprint_rejects_short_falsification() -> None:
    brief = IntelligenceBrief(
        mechanism_family="FUNDING_IMBALANCE",
        market_friction=(
            "Perpetual funding payments every eight hours force crowded leveraged "
            "carry positions to converge toward the index over time."
        ),
        literature_ref="TEST_REF",
        falsification_criterion="short",
    )
    deps = _deps(intelligence_brief=brief, hypothesis_catalog=object())
    registry = build_stage_registry(deps)

    with pytest.raises(ValueError, match="falsification_criterion"):
        registry[CampaignState.INTELLIGENCE_DRAFT].execute(_CTX)


def _contract_specs(count: int) -> list[ExchangeContractSpec]:
    return [
        ExchangeContractSpec(
            symbol=f"SYM{index}USDT",
            min_notional_usdt=5.0,
            step_size=0.001,
            tick_size=0.1,
            mark_price_usdt=100.0,
            median_spread_bps=1.0,
            bar_volatility_pct=0.005,
            adv_30d_usdt=150_000_000.0,
        )
        for index in range(count)
    ]


def test_stage03_registry_applies_universe_profile_from_brief() -> None:
    brief = IntelligenceBrief(
        mechanism_family="FUNDING_IMBALANCE",
        market_friction=(
            "Perpetual funding payments every eight hours force crowded leveraged "
            "carry positions to converge toward the index over time."
        ),
        literature_ref="TEST_REF",
        falsification_criterion=(
            "Funding extremes must not predict positive net returns after fees."
        ),
        universe_profile="SWING_SYSTEMATIC",
    )
    deps = _deps(intelligence_brief=brief, feasibility_contracts=_contract_specs(5))
    registry = build_stage_registry(deps)

    outcome = registry[CampaignState.HYPOTHESIS_FORMULATED].execute(_CTX)

    assert outcome.next_state == CampaignState.REJECTED_FEASIBILITY
    assert outcome.evidence_payload["reason"] == "below_universe_profile_minimum"
    assert outcome.evidence_payload["min_universe_size"] == 20


def test_stage03_registry_per_contract_passes_without_profile() -> None:
    deps = _deps(feasibility_contracts=_contract_specs(5))
    registry = build_stage_registry(deps)

    outcome = registry[CampaignState.HYPOTHESIS_FORMULATED].execute(_CTX)

    assert outcome.next_state == CampaignState.FEASIBILITY_PASSED


def test_stage08_signal_bootstrap_override_reaches_validator() -> None:
    captured: dict[str, object] = {}
    calls: list[tuple[object, float, object]] = []

    class _CapturingValidator:
        config = SimpleNamespace(annualization_factor=252.0, bootstrap_iterations=100)

        def evaluate(self, matrix: object, **kwargs: object) -> StageOutcome:
            captured.update(kwargs)
            return StageOutcome(next_state=CampaignState.STATISTICALLY_VALIDATED)

    def _signal_bootstrap(
        _ctx: object, variant_index: object, ann: float, iterations: object = None
    ) -> float:
        calls.append((variant_index, ann, iterations))
        return 0.00125

    deps = _deps(
        stage08_validator=_CapturingValidator(),
        stage08_variant_returns=np.zeros((20, 2)),
        stage08_signal_bootstrap=True,
        engine=SimpleNamespace(
            stage_name="engine", signal_bootstrap_pvalue=_signal_bootstrap
        ),
    )

    registry = build_stage_registry(deps)
    registry[CampaignState.SIMULATION_COMPLETED].execute(_CTX)

    assert captured["bootstrap_pvalue_override"] == 0.00125
    assert calls[0][0] == 0


def test_stage08_async_historical_trials_provider() -> None:
    captured: dict[str, object] = {}

    class _CapturingValidator:
        def evaluate(self, matrix: object, **kwargs: object) -> StageOutcome:
            captured.update(kwargs)
            return StageOutcome(next_state=CampaignState.STATISTICALLY_VALIDATED)

    async def _provider(_ctx: object) -> int:
        return 7

    deps = _deps(
        stage08_validator=_CapturingValidator(),
        stage08_variant_returns=np.zeros((20, 2)),
        stage08_historical_trials_provider=_provider,
    )

    registry = build_stage_registry(deps)
    outcome = registry[CampaignState.SIMULATION_COMPLETED].execute(_CTX)
    asyncio.run(outcome)

    assert captured["historical_independent_trials"] == 7


def test_stage09_derive_without_returns_fails_closed() -> None:
    deps = _deps()
    registry = build_stage_registry(deps)

    with pytest.raises(RuntimeError, match="refusing static placeholder"):
        registry[CampaignState.STATISTICALLY_VALIDATED].execute(_CTX)


def test_stage09_rejects_cross_campaign_bundle() -> None:
    from strategy_finder.orchestration.pipeline import ReturnsBundle

    deps = _deps(
        stage08_last_bundle=ReturnsBundle(
            np.zeros((10, 2)), 0, campaign_id="another-campaign"
        )
    )
    registry = build_stage_registry(deps)

    with pytest.raises(RuntimeError, match="bound to campaign"):
        registry[CampaignState.STATISTICALLY_VALIDATED].execute(_CTX)


def test_stage09_resume_reloads_stage07_returns() -> None:
    from strategy_finder.orchestration.pipeline import ReturnsBundle

    bundle = ReturnsBundle(
        np.full((50, 2), 0.01),
        best_variant_idx=1,
        campaign_id=str(_CTX.campaign_id),
    )
    deps = _deps(stage08_returns_provider=lambda _ctx: bundle)
    registry = build_stage_registry(deps)

    outcome = registry[CampaignState.STATISTICALLY_VALIDATED].execute(_CTX)

    assert outcome.next_state == CampaignState.ECONOMICALLY_QUALIFIED
    assert deps.stage08_last_bundle is bundle


def test_stage09_macro_override_wins_over_empty_series() -> None:
    from strategy_finder.orchestration.pipeline import ReturnsBundle

    bundle = ReturnsBundle(
        np.empty((0, 2)), best_variant_idx=0, campaign_id=str(_CTX.campaign_id)
    )
    deps = _deps(
        stage08_returns_provider=lambda _ctx: bundle,
        macro_overrides={"strategy_return_usdt": 0.5},
    )
    registry = build_stage_registry(deps)

    outcome = registry[CampaignState.STATISTICALLY_VALIDATED].execute(_CTX)

    assert outcome.next_state == CampaignState.ECONOMICALLY_QUALIFIED


def test_stage08_sync_historical_trials_provider() -> None:
    captured: dict[str, object] = {}

    class _CapturingValidator:
        def evaluate(self, matrix: object, **kwargs: object) -> StageOutcome:
            captured.update(kwargs)
            return StageOutcome(next_state=CampaignState.STATISTICALLY_VALIDATED)

    deps = _deps(
        stage08_validator=_CapturingValidator(),
        stage08_variant_returns=np.zeros((20, 2)),
        stage08_historical_trials_provider=lambda _ctx: 5,
    )

    registry = build_stage_registry(deps)
    outcome = registry[CampaignState.SIMULATION_COMPLETED].execute(_CTX)

    assert outcome.next_state == CampaignState.STATISTICALLY_VALIDATED
    assert captured["historical_independent_trials"] == 5


def test_stage09_resume_wraps_raw_matrix_from_provider() -> None:
    deps = _deps(
        stage08_returns_provider=lambda _ctx: np.full((50, 2), 0.01),
        stage08_best_variant_idx=1,
    )
    registry = build_stage_registry(deps)

    outcome = registry[CampaignState.STATISTICALLY_VALIDATED].execute(_CTX)

    assert outcome.next_state == CampaignState.ECONOMICALLY_QUALIFIED
    assert deps.stage08_last_bundle is not None
    assert deps.stage08_last_bundle.campaign_id == str(_CTX.campaign_id)
    assert deps.stage08_last_bundle.best_variant_idx == 1


def test_stage08_perturbed_sharpe_replayed_from_engine() -> None:
    captured: dict[str, object] = {}
    calls: list[tuple[object, float]] = []

    class _CapturingValidator:
        config = SimpleNamespace(annualization_factor=252.0, bootstrap_iterations=100)

        def evaluate(self, matrix: object, **kwargs: object) -> StageOutcome:
            captured.update(kwargs)
            return StageOutcome(next_state=CampaignState.STATISTICALLY_VALIDATED)

    def _replay(_ctx: object, variant_index: object, ann: float) -> float:
        calls.append((variant_index, ann))
        return 0.77

    engine = SimpleNamespace(
        stage_name="engine",
        _variants=[10, 11],
        perturbed_winner_sharpe=_replay,
    )
    deps = _deps(
        stage08_validator=_CapturingValidator(),
        stage08_variant_returns=np.zeros((20, 2)),
        stage08_best_variant_idx=1,
        engine=engine,
    )

    registry = build_stage_registry(deps)
    registry[CampaignState.SIMULATION_COMPLETED].execute(_CTX)

    assert calls == [(11, 252.0)]
    assert captured["perturbed_oos_sharpe"] == 0.77


def test_stage08_embargo_override_rebuilds_validator(monkeypatch: pytest.MonkeyPatch) -> None:
    import strategy_finder.orchestration.pipeline as pipeline_mod

    captured: dict[str, object] = {}

    class _FakeValidator:
        def __init__(self, config: object) -> None:
            captured["config"] = config

        def evaluate(self, matrix: object, **kwargs: object) -> StageOutcome:
            return StageOutcome(next_state=CampaignState.STATISTICALLY_VALIDATED)

    monkeypatch.setattr(pipeline_mod, "Stage08ScientificValidation", _FakeValidator)
    deps = _deps(
        stage08_variant_returns=np.zeros((20, 2)),
        stage08_embargo_bars=7,
    )

    registry = build_stage_registry(deps)
    registry[CampaignState.SIMULATION_COMPLETED].execute(_CTX)

    config = captured["config"]
    assert config.embargo_bars == 7
    assert config.annualization_factor == deps.stage08_validator.config.annualization_factor
