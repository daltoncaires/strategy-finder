"""Wiring of the ten scientific stages into a deterministic runner registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)
from strategy_finder.stages.s01_economic_intelligence import (
    IntelligenceBrief,
    LiteratureSource,
    Stage01EconomicIntelligence,
)
from strategy_finder.stages.s03_feasibility import (
    FeasibilityInput,
    Stage03EconomicFeasibility,
)
from strategy_finder.stages.s04_campaign_designer import Stage04CampaignDesigner
from strategy_finder.stages.s05_pit_data import Stage05PitDataLock
from strategy_finder.stages.s06_declarative_compiler import Stage06DeclarativeCompiler
from strategy_finder.stages.s07_research_engine import Stage07UniversalResearchEngine
from strategy_finder.stages.s08_scientific_validation import Stage08ScientificValidation
from strategy_finder.stages.s09_economic_qualification import (
    BRLAccountingInputs,
    Stage09EconomicQualification,
)
from strategy_finder.stages.s10_decision_knowledge import Stage10DecisionKnowledge


@dataclass(frozen=True)
class _CallableStage:
    """Adapter that turns a ``(ctx) -> StageOutcome`` callable into a stage executor."""

    name: str
    fn: Callable[[CampaignContext], StageOutcome]

    @property
    def stage_name(self) -> str:
        return self.name

    def execute(self, ctx: CampaignContext) -> StageOutcome:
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
    dataset_merkle_root: str | None = None
    dataset_paths: list[Path] | None = None
    min_required_bars: int | None = None
    allocated_compute_budget_sec: float = 3600.0
    stage08_variant_returns: np.ndarray | None = None
    stage08_best_variant_idx: int = 0
    stage08_historical_trials: int = 0
    stage08_perturbed_oos_sharpe: float | None = None
    stage08_returns_provider: Callable[[CampaignContext], np.ndarray] | None = field(
        default=None
    )


def build_stage_registry(deps: PipelineDependencies) -> dict[CampaignState, object]:
    """Assemble the state -> executor registry for :class:`ScientificPipelineRunner`."""
    s01 = Stage01EconomicIntelligence()
    s03 = Stage03EconomicFeasibility()
    s04 = Stage04CampaignDesigner()
    s05 = Stage05PitDataLock()
    s09 = Stage09EconomicQualification()

    def _run_stage01(_ctx: CampaignContext) -> StageOutcome:
        brief = deps.intelligence_brief
        if brief is None:
            discovered = s01.discover(deps.literature_source, limit=1)
            if not discovered:
                raise RuntimeError("Stage 01 literature catalog returned no candidate.")
            brief = discovered[0]
        return s01.execute(brief)

    def _run_stage08(ctx: CampaignContext) -> StageOutcome:
        if deps.stage08_returns_provider is not None:
            returns = deps.stage08_returns_provider(ctx)
        elif deps.stage08_variant_returns is not None:
            returns = deps.stage08_variant_returns
        else:
            raise RuntimeError("Stage 08 requires a returns matrix provider.")
        return deps.stage08_validator.evaluate(
            returns,
            best_variant_idx=deps.stage08_best_variant_idx,
            historical_independent_trials=deps.stage08_historical_trials,
            perturbed_oos_sharpe=deps.stage08_perturbed_oos_sharpe,
        )

    return {
        CampaignState.INTELLIGENCE_DRAFT: _CallableStage(
            "stage_01_economic_intelligence",
            _run_stage01,
        ),
        CampaignState.HYPOTHESIS_FORMULATED: _CallableStage(
            "stage_03_economic_feasibility",
            lambda ctx: s03.execute(deps.feasibility_input),
        ),
        CampaignState.FEASIBILITY_PASSED: _CallableStage(
            "stage_04_campaign_designer",
            lambda ctx: s04.execute(
                planned_bars=deps.planned_bars,
                min_required_bars=deps.min_required_bars,
                allocated_compute_budget_sec=deps.allocated_compute_budget_sec,
            ),
        ),
        CampaignState.CAMPAIGN_DESIGNED: _CallableStage(
            "stage_05_pit_data_lock",
            lambda ctx: s05.execute(
                dataset_merkle_root=deps.dataset_merkle_root,
                dataset_paths=deps.dataset_paths,
                calibration_hash=deps.calibration_hash,
                calibration_passed=deps.calibration_passed,
            ),
        ),
        CampaignState.PIT_DATA_LOCKED: deps.compiler,
        CampaignState.COMPILED_DAG: deps.engine,
        CampaignState.SIMULATION_COMPLETED: _CallableStage(
            "stage_08_scientific_validation", _run_stage08
        ),
        CampaignState.STATISTICALLY_VALIDATED: _CallableStage(
            "stage_09_economic_qualification",
            lambda ctx: s09.evaluate(deps.econ_inputs),
        ),
        CampaignState.ECONOMICALLY_QUALIFIED: deps.stage10,
    }
