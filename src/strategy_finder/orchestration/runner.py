"""Deterministic, fail-closed orchestrator for the 10-stage scientific pipeline."""

from __future__ import annotations

import inspect
import time
from typing import Any, Protocol
from uuid import UUID

import structlog

from strategy_finder.domain.state_machine import (
    TERMINAL_STATES,
    CampaignContext,
    CampaignState,
    IllegalStateTransitionError,
    StageOutcome,
    validate_transition,
)
from strategy_finder.domain.taxonomy import FailureTaxonomy
from strategy_finder.orchestration.metrics import RunMetrics

logger = structlog.get_logger(__name__)


class StageExecutor(Protocol):
    """Contract implemented by each of the ten scientific stages."""

    @property
    def stage_name(self) -> str: ...

    def execute(self, ctx: CampaignContext) -> StageOutcome: ...


class PipelineRepository(Protocol):
    """Transactional persistence contract used by the runner."""

    async def load_campaign(self, campaign_id: UUID) -> CampaignContext: ...

    async def commit_stage(
        self,
        campaign_id: UUID,
        from_state: CampaignState,
        outcome: StageOutcome,
        actor: str,
    ) -> CampaignContext: ...

    async def update_evoi_from_campaign(
        self,
        campaign_id: UUID,
        terminal_state: CampaignState,
        failure_taxonomy: str,
    ) -> None: ...


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class ScientificPipelineRunner:
    """Executes campaigns stage by stage, enforcing budget and auditability.

    Guarantees:
    - No campaign advances without a persisted evidence hash.
    - The compute budget is a hard ceiling (``INCONCLUSIVE_POWER_DEFICIT``).
    - Autonomy stops at ``10_ADMITTED_SHADOW`` awaiting human ratification.
    - Terminal states are absorbing.
    """

    def __init__(
        self,
        repo: PipelineRepository,
        stage_registry: dict[CampaignState, StageExecutor],
        metrics: RunMetrics | None = None,
    ) -> None:
        self._repo = repo
        self._stages = stage_registry
        self.metrics = metrics or RunMetrics()

    async def run_campaign_until_stop(self, campaign_id: UUID) -> CampaignContext:
        ctx = await self._repo.load_campaign(campaign_id)
        self.metrics.campaigns += 1
        log = logger.bind(campaign_id=str(campaign_id), hypothesis_id=str(ctx.hypothesis_id))

        while True:
            if ctx.current_state in TERMINAL_STATES:
                self.metrics.record_terminal(ctx.current_state.value)
                log.info("campaign_reached_terminal_state", state=ctx.current_state.value)
                return ctx

            if ctx.current_state == CampaignState.ADMITTED_SHADOW:
                self.metrics.record_terminal(ctx.current_state.value)
                log.info(
                    "campaign_awaiting_human_ratification",
                    state=ctx.current_state.value,
                    evidence_hash=ctx.last_evidence_hash,
                )
                return ctx

            if ctx.consumed_compute_sec >= ctx.allocated_compute_budget_sec:
                self.metrics.record_budget_exhaustion()
                log.warning(
                    "compute_budget_exhausted",
                    consumed=ctx.consumed_compute_sec,
                    allocated=ctx.allocated_compute_budget_sec,
                )
                outcome = StageOutcome(
                    next_state=CampaignState.INCONCLUSIVE_POWER_DEFICIT,
                    failure_taxonomy=FailureTaxonomy.COMPUTE_BUDGET_EXCEEDED,
                    evidence_payload={"reason": "COMPUTE_BUDGET_EXCEEDED"},
                )
                ctx = await self._apply_safe_transition(ctx, outcome, actor="budget_guard")
                self.metrics.record_terminal(ctx.current_state.value)
                await self._repo.update_evoi_from_campaign(
                    ctx.campaign_id, ctx.current_state, outcome.failure_taxonomy
                )
                return ctx

            executor = self._stages.get(ctx.current_state)
            if executor is None:
                raise IllegalStateTransitionError(
                    f"No executor registered for state '{ctx.current_state.value}'."
                )

            self.metrics.record_attempt(executor.stage_name)
            t0 = time.perf_counter()
            try:
                raw = await _maybe_await(executor.execute(ctx))
                elapsed = time.perf_counter() - t0
                if not isinstance(raw, StageOutcome):
                    raise TypeError(
                        f"Stage '{executor.stage_name}' returned {type(raw)!r}, not StageOutcome."
                    )
                outcome = StageOutcome(
                    next_state=raw.next_state,
                    failure_taxonomy=raw.failure_taxonomy,
                    evidence_payload=raw.evidence_payload,
                    elapsed_compute_sec=elapsed,
                )
            except Exception as exc:  # noqa: BLE001 - fail closed on any stage fault
                self.metrics.record_failure(executor.stage_name)
                log.exception("stage_execution_failed_closed", stage=executor.stage_name)
                raise RuntimeError(
                    f"Critical fail-closed fault in stage {executor.stage_name}: {exc}"
                ) from exc

            self.metrics.record_success(executor.stage_name, elapsed)
            ctx = await self._apply_safe_transition(ctx, outcome, actor=executor.stage_name)
            log.info(
                "stage_transition_committed",
                stage=executor.stage_name,
                new_state=ctx.current_state.value,
                evidence_hash=ctx.last_evidence_hash,
                elapsed_sec=round(outcome.elapsed_compute_sec, 4),
            )

            if ctx.current_state in TERMINAL_STATES or ctx.current_state == (
                CampaignState.ADMITTED_SHADOW
            ):
                await self._repo.update_evoi_from_campaign(
                    ctx.campaign_id, ctx.current_state, outcome.failure_taxonomy
                )

    async def _apply_safe_transition(
        self,
        ctx: CampaignContext,
        outcome: StageOutcome,
        actor: str,
    ) -> CampaignContext:
        validate_transition(ctx.current_state, outcome.next_state)
        return await self._repo.commit_stage(
            campaign_id=ctx.campaign_id,
            from_state=ctx.current_state,
            outcome=outcome,
            actor=actor,
        )
