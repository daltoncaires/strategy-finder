"""Wiring of the ten scientific stages into a deterministic runner registry."""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)
from strategy_finder.domain.taxonomy import MechanismFamily
from strategy_finder.stages.s01_economic_intelligence import (
    UNIVERSE_PROFILES,
    IntelligenceBrief,
    LiteratureSource,
    Stage01EconomicIntelligence,
)
from strategy_finder.stages.s02_hypothesis_factory import (
    CandidateHypothesisBlueprint,
    Stage02HypothesisFactory,
)
from strategy_finder.stages.s03_feasibility import (
    ExchangeContractSpec,
    FeasibilityInput,
    Stage03EconomicFeasibility,
)
from strategy_finder.stages.s04_campaign_designer import Stage04CampaignDesigner
from strategy_finder.stages.s05_pit_data import Stage05PitDataLock
from strategy_finder.stages.s06_declarative_compiler import Stage06DeclarativeCompiler
from strategy_finder.stages.s07_research_engine import Stage07UniversalResearchEngine
from strategy_finder.stages.s08_scientific_validation import (
    Stage08Config,
    Stage08ScientificValidation,
    annualization_factor_for,
)
from strategy_finder.stages.s09_economic_qualification import (
    BRLAccountingInputs,
    Stage09EconomicQualification,
)
from strategy_finder.stages.s10_decision_knowledge import Stage10DecisionKnowledge


@dataclass(frozen=True)
class ReturnsBundle:
    """Stage 07 variant returns plus the winning variant chosen from the audit log."""

    matrix: np.ndarray
    best_variant_idx: int
    #: Campaign the matrix was loaded for; Stage 09 refuses a bundle bound to
    #: a different campaign (guards against stale cross-campaign reuse).
    campaign_id: str | None = None


@dataclass(frozen=True)
class _CallableStage:
    """Adapter that turns a ``(ctx) -> StageOutcome`` callable into a stage executor."""

    name: str
    fn: Callable[[CampaignContext], StageOutcome | Awaitable[StageOutcome]]

    @property
    def stage_name(self) -> str:
        return self.name

    def execute(self, ctx: CampaignContext) -> StageOutcome | Awaitable[StageOutcome]:
        return self.fn(ctx)


@dataclass
class PipelineDependencies:
    """Concrete inputs and adapters required to execute a campaign end to end."""

    feasibility_input: FeasibilityInput
    planned_bars: int
    calibration_hash: str
    calibration_passed: bool
    compiler: Stage06DeclarativeCompiler
    engine: Stage07UniversalResearchEngine
    stage08_validator: Stage08ScientificValidation
    econ_inputs: BRLAccountingInputs
    stage10: Stage10DecisionKnowledge
    intelligence_brief: IntelligenceBrief | None = None
    literature_source: LiteratureSource | None = None
    hypothesis_catalog: Any | None = None
    discovery_limit: int = 3
    calibration_lookup: Callable[[str], Awaitable[bool]] | None = None
    dataset_merkle_root: str | None = None
    dataset_paths: list[Path] | None = None
    min_required_bars: int | None = None
    allocated_compute_budget_sec: float = 3600.0
    stage08_variant_returns: np.ndarray | None = None
    stage08_best_variant_idx: int = 0
    stage08_historical_trials: int = 0
    #: Optional DB-backed historical-trial count (docs/04 §A): called with the
    #: campaign id, must exclude that campaign itself.  Used only when the
    #: static ``stage08_historical_trials`` override is 0.
    stage08_historical_trials_provider: Callable[[CampaignContext], int] | None = None
    stage08_perturbed_oos_sharpe: float | None = None
    #: Opt-in Gate 8.3 signal-level bootstrap via Stage 07 replay (docs/04 §4).
    #: Expensive (one simulation per iteration); default is the returns-level
    #: stationary bootstrap inside Stage 08.
    stage08_signal_bootstrap: bool = False
    stage08_embargo_bars: int | None = None
    target_cadence: str | None = None
    stage08_returns_provider: Callable[[CampaignContext], np.ndarray | ReturnsBundle] | None = None
    stage08_last_bundle: ReturnsBundle | None = None
    derive_econ_from_sim: bool = True
    macro_overrides: dict[str, float] | None = None
    #: Measured gate evidence (Stages 05/08/09) injected into the signed
    #: manifest's validation_proofs by Stage 10.  Mutated by the registry
    #: wrappers below as each gate completes within this process.
    last_gate_evidence: dict[str, object] = field(default_factory=dict)
    #: When supplied, Stage 03 runs the docs/12 per-contract gate instead of
    #: the scalar approximation (capital comes from the campaign context).
    feasibility_contracts: list[ExchangeContractSpec] | None = None


def _brief_to_blueprint(brief: IntelligenceBrief) -> CandidateHypothesisBlueprint:
    """Translate a Stage 01 intelligence brief into a Stage 02 blueprint."""
    family = brief.mechanism_family
    rationale = brief.market_friction.strip()
    if len(rationale) < 80:
        raise ValueError(
            "Stage 01 brief market_friction must be >= 80 chars to form a Stage 02 "
            f"blueprint (got {len(rationale)}); refusing to fabricate rationale text"
        )
    criterion = brief.falsification_criterion.strip()
    if len(criterion) < 30:
        raise ValueError(
            "Stage 01 brief falsification_criterion must be >= 30 chars to form a "
            f"Stage 02 blueprint (got {len(criterion)}); refusing to fabricate text"
        )
    return CandidateHypothesisBlueprint(
        code=f"{family}_{brief.target_cadence}".upper(),
        mechanism_family=MechanismFamily(family),
        economic_rationale=rationale,
        falsification_criterion=criterion,
        target_cadence=cast(Literal["1m", "5m", "15m", "1h", "4h"], brief.target_cadence),
        expected_holding_bars_min=brief.expected_holding_bars[0],
        expected_holding_bars_max=brief.expected_holding_bars[1],
        planned_variant_count_m=brief.planned_variant_count_m,
        required_features=list(brief.required_features) or ["close"],
    )


def _best_variant_from_bundle(bundle: ReturnsBundle) -> np.ndarray:
    return bundle.matrix[:, bundle.best_variant_idx]


def _proofs_snapshot(evidence: dict[str, object]) -> dict[str, object]:
    """Map captured gate evidence onto StrategyManifest validation_proofs keys."""
    proofs: dict[str, object] = {}
    mapping = {
        "oos_sharpe": "oos_sharpe",
        "dsr": "deflated_sharpe_ratio",
        "pbo": "pbo_probability",
        "delta_r_brl_annualized": "delta_r_brl_annualized",
        "max_drawdown_oos": "max_drawdown_oos",
        "dataset_merkle_root": "dataset_merkle_root",
    }
    for src, dst in mapping.items():
        if src in evidence and evidence[src] is not None:
            proofs[dst] = evidence[src]
    return proofs


def build_stage_registry(deps: PipelineDependencies) -> dict[CampaignState, object]:
    """Assemble the state -> executor registry for :class:`ScientificPipelineRunner`."""
    s01 = Stage01EconomicIntelligence()
    s03 = Stage03EconomicFeasibility()
    s04 = Stage04CampaignDesigner()
    s05 = Stage05PitDataLock()
    s09 = Stage09EconomicQualification()

    def _run_stage01(_ctx: CampaignContext) -> StageOutcome | Awaitable[StageOutcome]:
        if deps.intelligence_brief is not None:
            briefs = [deps.intelligence_brief]
        else:
            briefs = s01.discover(deps.literature_source, limit=deps.discovery_limit)
        if not briefs:
            raise RuntimeError("Stage 01 literature catalog returned no candidate.")
        if deps.hypothesis_catalog is not None:
            blueprints = [_brief_to_blueprint(brief) for brief in briefs]
            factory = Stage02HypothesisFactory(catalog=deps.hypothesis_catalog)
            return factory.run_and_persist(blueprints)
        return s01.execute(briefs[0])

    def _stage05_outcome(calibration_passed: bool) -> StageOutcome:
        return s05.execute(
            dataset_merkle_root=deps.dataset_merkle_root,
            dataset_paths=deps.dataset_paths,
            calibration_hash=deps.calibration_hash,
            calibration_passed=calibration_passed,
        )

    def _record_stage05(outcome: StageOutcome) -> StageOutcome:
        root = outcome.evidence_payload.get("dataset_merkle_root")
        if root:
            deps.last_gate_evidence["dataset_merkle_root"] = f"sha256:{root}"
        return outcome

    def _run_stage03(ctx: CampaignContext) -> StageOutcome:
        if deps.feasibility_contracts:
            ctx_capital = float(getattr(ctx, "initial_capital_brl", 0.0) or 0.0)
            profile = getattr(deps.intelligence_brief, "universe_profile", None)
            min_universe = UNIVERSE_PROFILES[profile][0] if profile in UNIVERSE_PROFILES else None
            return s03.execute_per_contract(
                deps.feasibility_contracts,
                deps.feasibility_input,
                initial_capital_brl=ctx_capital or None,
                min_universe_size=min_universe,
            )
        return s03.execute(deps.feasibility_input)

    def _run_stage05(_ctx: CampaignContext) -> StageOutcome | Awaitable[StageOutcome]:
        if deps.calibration_lookup is None:
            return _record_stage05(_stage05_outcome(deps.calibration_passed))

        async def _checked() -> StageOutcome:
            passed = await deps.calibration_lookup(deps.calibration_hash)  # type: ignore[misc]
            return _record_stage05(_stage05_outcome(passed))

        return _checked()

    def _run_stage08(ctx: CampaignContext) -> StageOutcome | Awaitable[StageOutcome]:
        if deps.stage08_returns_provider is not None:
            result = deps.stage08_returns_provider(ctx)
        elif deps.stage08_variant_returns is not None:
            result = deps.stage08_variant_returns
        else:
            raise RuntimeError("Stage 08 requires a returns matrix provider.")

        if isinstance(result, ReturnsBundle):
            deps.stage08_last_bundle = result
            matrix, best_idx = result.matrix, result.best_variant_idx
        else:
            matrix, best_idx = result, deps.stage08_best_variant_idx

        # Prefer the winner recorded by Stage 07 so Stage 08 validates the same
        # variant the simulation selected, instead of re-deriving it.
        evidence_pos = getattr(deps.engine, "last_best_variant_position", None)
        if evidence_pos is not None and 0 <= evidence_pos < matrix.shape[1]:
            best_idx = evidence_pos

        perturbed = deps.stage08_perturbed_oos_sharpe
        if perturbed is None:
            # Gate 8.4 evidence is produced by replaying the winner in
            # Stage 07 (+1-bar delay, 1.5x costs); never default to a pass.
            replay = getattr(deps.engine, "perturbed_winner_sharpe", None)
            if replay is not None:
                variants = getattr(deps.engine, "_variants", None)
                variant_index = (
                    variants[best_idx]
                    if variants is not None and 0 <= best_idx < len(variants)
                    else best_idx
                )
                perturbed = replay(
                    ctx,
                    variant_index,
                    deps.stage08_validator.config.annualization_factor,
                )

        validator = deps.stage08_validator
        if deps.stage08_embargo_bars is not None:
            validator = Stage08ScientificValidation(
                Stage08Config(
                    **{**validator.config.__dict__, "embargo_bars": deps.stage08_embargo_bars}
                )
            )

        bootstrap_override: float | None = None
        if deps.stage08_signal_bootstrap:
            signal_bootstrap = getattr(deps.engine, "signal_bootstrap_pvalue", None)
            if signal_bootstrap is not None:
                variants_sb = getattr(deps.engine, "_variants", None)
                variant_index_sb = (
                    variants_sb[best_idx]
                    if variants_sb is not None and 0 <= best_idx < len(variants_sb)
                    else best_idx
                )
                bootstrap_override = signal_bootstrap(
                    ctx,
                    variant_index_sb,
                    validator.config.annualization_factor,
                    iterations=validator.config.bootstrap_iterations,
                )

        def _finish(historical: int) -> StageOutcome:
            outcome = validator.evaluate(
                matrix,
                best_variant_idx=best_idx,
                historical_independent_trials=historical,
                perturbed_oos_sharpe=perturbed,
                bootstrap_pvalue_override=bootstrap_override,
            )
            for key in ("dsr", "pbo", "median_oos_sharpe"):
                if key in outcome.evidence_payload:
                    deps.last_gate_evidence[key] = outcome.evidence_payload[key]
            deps.last_gate_evidence["oos_sharpe"] = outcome.evidence_payload.get(
                "median_oos_sharpe"
            )
            return outcome

        historical = deps.stage08_historical_trials
        if historical == 0 and deps.stage08_historical_trials_provider is not None:
            import inspect as _inspect

            provided = deps.stage08_historical_trials_provider(ctx)
            if _inspect.isawaitable(provided):

                async def _later() -> StageOutcome:
                    return _finish(int(await provided))

                return _later()
            historical = int(provided)
        return _finish(historical)

    def _run_stage10(ctx: CampaignContext) -> StageOutcome | Awaitable[StageOutcome]:
        setter = getattr(deps.stage10, "set_validation_proofs_provider", None)
        if callable(setter):
            setter(lambda _ctx: _proofs_snapshot(deps.last_gate_evidence))
        return deps.stage10.execute(ctx)

    def _run_stage09(ctx: CampaignContext) -> StageOutcome:
        inputs = deps.econ_inputs
        bundle = deps.stage08_last_bundle
        if (
            deps.derive_econ_from_sim
            and bundle is None
            and deps.stage08_returns_provider is not None
        ):
            # Resume directly at 08_STATISTICALLY_VALIDATED in a fresh process:
            # reload this campaign's own Stage 07 returns instead of falling
            # back to the static YAML placeholder returns.
            result = deps.stage08_returns_provider(ctx)
            if isinstance(result, ReturnsBundle):
                bundle = result
                deps.stage08_last_bundle = result
            else:
                bundle = ReturnsBundle(
                    matrix=result,
                    best_variant_idx=deps.stage08_best_variant_idx,
                    campaign_id=str(ctx.campaign_id),
                )
                deps.stage08_last_bundle = bundle
        if deps.derive_econ_from_sim and bundle is None:
            raise RuntimeError(
                "Stage 09 derive_econ_from_sim requires this campaign's Stage 07 "
                "returns (run Stage 08 first or set derive_econ_from_sim=false "
                "explicitly); refusing static placeholder returns."
            )
        if bundle is not None and bundle.campaign_id not in (None, str(ctx.campaign_id)):
            raise RuntimeError(
                f"Stage 09 returns bundle is bound to campaign {bundle.campaign_id}, "
                f"not {ctx.campaign_id}; refusing cross-campaign reuse."
            )
        if deps.derive_econ_from_sim and bundle is not None:
            series = _best_variant_from_bundle(bundle)
            equity = np.cumprod(1.0 + series)
            peak = np.maximum.accumulate(equity)
            full_drawdown = (
                float(np.max(1.0 - equity / np.maximum(peak, 1e-12))) if equity.size else 0.0
            )
            # Gate 09 gates on OOS drawdown (docs/03): use the final 40%
            # holdout segment, never the in-sample full-series curve.
            total_return = float(equity[-1] - 1.0) if equity.size else 0.0
            cut = int(0.6 * len(series))
            oos_equity = equity[cut:] if equity.size > 10 else equity
            if oos_equity.size:
                oos_peak = np.maximum.accumulate(oos_equity)
                drawdown = float(np.max(1.0 - oos_equity / np.maximum(oos_peak, 1e-12)))
            else:
                drawdown = full_drawdown
            overrides: dict[str, float] = {
                "strategy_return_usdt": total_return,
                "max_drawdown_oos": drawdown,
            }
            if deps.macro_overrides:
                overrides.update(deps.macro_overrides)
            inputs = dataclasses.replace(inputs, **overrides)
        outcome = s09.evaluate(inputs)
        ev = outcome.evidence_payload
        if "max_drawdown_oos" in ev:
            deps.last_gate_evidence["max_drawdown_oos"] = ev["max_drawdown_oos"]
        delta = ev.get("delta_r_brl_hedged")
        horizon = float(getattr(inputs, "horizon_years", 0.0) or 0.0)
        if isinstance(delta, (int, float)) and horizon > 0:
            deps.last_gate_evidence["delta_r_brl_annualized"] = round(
                float((1.0 + float(delta)) ** (1.0 / horizon) - 1.0), 6
            )
        return outcome

    return {
        CampaignState.INTELLIGENCE_DRAFT: _CallableStage(
            "stage_01_economic_intelligence",
            _run_stage01,
        ),
        CampaignState.HYPOTHESIS_FORMULATED: _CallableStage(
            "stage_03_economic_feasibility", _run_stage03
        ),
        CampaignState.FEASIBILITY_PASSED: _CallableStage(
            "stage_04_campaign_designer",
            lambda ctx: s04.execute(
                planned_bars=deps.planned_bars,
                min_required_bars=deps.min_required_bars,
                allocated_compute_budget_sec=(
                    getattr(ctx, "allocated_compute_budget_sec", 0.0)
                    or deps.allocated_compute_budget_sec
                ),
                annualization_factor=(
                    annualization_factor_for(deps.target_cadence)
                    if deps.target_cadence is not None
                    else 252.0
                ),
            ),
        ),
        CampaignState.CAMPAIGN_DESIGNED: _CallableStage(
            "stage_05_pit_data_lock",
            _run_stage05,
        ),
        CampaignState.PIT_DATA_LOCKED: deps.compiler,
        CampaignState.COMPILED_DAG: deps.engine,
        CampaignState.SIMULATION_COMPLETED: _CallableStage(
            "stage_08_scientific_validation", _run_stage08
        ),
        CampaignState.STATISTICALLY_VALIDATED: _CallableStage(
            "stage_09_economic_qualification",
            _run_stage09,
        ),
        CampaignState.ECONOMICALLY_QUALIFIED: _CallableStage(
            "stage_10_decision_knowledge", _run_stage10
        ),
    }
