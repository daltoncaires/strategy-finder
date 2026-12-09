"""Deterministic runner: budget ceiling, terminal states and the human boundary."""

from __future__ import annotations

from dataclasses import replace
from uuid import UUID, uuid4

import pytest

from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    IllegalStateTransitionError,
    StageOutcome,
    validate_transition,
)
from strategy_finder.orchestration.runner import ScientificPipelineRunner


class FakeRepo:
    def __init__(self, ctx: CampaignContext) -> None:
        self.ctx = ctx
        self.log: list[tuple[str, str]] = []
        self.evoi_updates: list[tuple[CampaignState, str]] = []

    async def load_campaign(self, campaign_id: UUID) -> CampaignContext:
        return self.ctx

    async def commit_stage(
        self,
        campaign_id: UUID,
        from_state: CampaignState,
        outcome: StageOutcome,
        actor: str,
    ) -> CampaignContext:
        validate_transition(from_state, outcome.next_state)
        self.log.append((from_state.value, outcome.next_state.value))
        self.ctx = replace(
            self.ctx,
            current_state=outcome.next_state,
            last_evidence_hash=outcome.evidence_hash,
            consumed_compute_sec=self.ctx.consumed_compute_sec + outcome.elapsed_compute_sec,
        )
        return self.ctx

    async def update_evoi_from_campaign(
        self,
        campaign_id: UUID,
        terminal_state: CampaignState,
        failure_taxonomy: str,
    ) -> None:
        self.evoi_updates.append((terminal_state, failure_taxonomy))


class FakeStage:
    def __init__(self, name: str, outcome: StageOutcome) -> None:
        self._name = name
        self._outcome = outcome
        self.calls = 0

    @property
    def stage_name(self) -> str:
        return self._name

    def execute(self, ctx: CampaignContext) -> StageOutcome:
        self.calls += 1
        return self._outcome


def _ctx(state: CampaignState, budget: int = 100, consumed: float = 0.0) -> CampaignContext:
    return CampaignContext(
        campaign_id=uuid4(),
        hypothesis_id=uuid4(),
        current_state=state,
        last_evidence_hash="0" * 64,
        initial_capital_brl=50_000.0,
        allocated_compute_budget_sec=budget,
        consumed_compute_sec=consumed,
    )


@pytest.mark.asyncio
async def test_runner_stops_at_admitted_shadow_without_promotion() -> None:
    ctx = _ctx(CampaignState.ECONOMICALLY_QUALIFIED)
    repo = FakeRepo(ctx)
    stage = FakeStage(
        "stage_10", StageOutcome(next_state=CampaignState.ADMITTED_SHADOW, failure_taxonomy="NONE")
    )
    runner = ScientificPipelineRunner(repo, {CampaignState.ECONOMICALLY_QUALIFIED: stage})

    final = await runner.run_campaign_until_stop(ctx.campaign_id)

    assert final.current_state == CampaignState.ADMITTED_SHADOW
    assert stage.calls == 1
    assert repo.log == [
        ("09_ECONOMICALLY_QUALIFIED", "10_ADMITTED_SHADOW"),
    ]
    assert repo.evoi_updates and repo.evoi_updates[0][0] == CampaignState.ADMITTED_SHADOW


@pytest.mark.asyncio
async def test_runner_enforces_compute_budget_ceiling() -> None:
    ctx = _ctx(CampaignState.INTELLIGENCE_DRAFT, budget=10, consumed=10.0)
    repo = FakeRepo(ctx)
    stage = FakeStage(
        "never", StageOutcome(next_state=CampaignState.HYPOTHESIS_FORMULATED)
    )
    runner = ScientificPipelineRunner(repo, {CampaignState.INTELLIGENCE_DRAFT: stage})

    final = await runner.run_campaign_until_stop(ctx.campaign_id)

    assert final.current_state == CampaignState.INCONCLUSIVE_POWER_DEFICIT
    assert stage.calls == 0
    assert repo.evoi_updates[0][1] == "COMPUTE_BUDGET_EXCEEDED"


@pytest.mark.asyncio
async def test_runner_stops_immediately_on_terminal_state() -> None:
    ctx = _ctx(CampaignState.REJECTED_STATISTICAL)
    repo = FakeRepo(ctx)
    runner = ScientificPipelineRunner(repo, {})

    final = await runner.run_campaign_until_stop(ctx.campaign_id)
    assert final.current_state == CampaignState.REJECTED_STATISTICAL
    assert repo.log == []


@pytest.mark.asyncio
async def test_runner_rejects_illegal_transition() -> None:
    ctx = _ctx(CampaignState.INTELLIGENCE_DRAFT)
    repo = FakeRepo(ctx)
    stage = FakeStage(
        "jump", StageOutcome(next_state=CampaignState.ADMITTED_SHADOW)
    )
    runner = ScientificPipelineRunner(repo, {CampaignState.INTELLIGENCE_DRAFT: stage})

    with pytest.raises(IllegalStateTransitionError):
        await runner.run_campaign_until_stop(ctx.campaign_id)


@pytest.mark.asyncio
async def test_runner_records_metrics_for_successful_transition() -> None:
    ctx = _ctx(CampaignState.ECONOMICALLY_QUALIFIED)
    repo = FakeRepo(ctx)
    stage = FakeStage(
        "stage_10", StageOutcome(next_state=CampaignState.ADMITTED_SHADOW)
    )
    runner = ScientificPipelineRunner(repo, {CampaignState.ECONOMICALLY_QUALIFIED: stage})

    await runner.run_campaign_until_stop(ctx.campaign_id)

    snapshot = runner.metrics.snapshot()
    assert snapshot["campaigns"] == 1
    assert snapshot["total_attempts"] == 1
    assert snapshot["total_failures"] == 0
    assert snapshot["terminal_states"] == {"10_ADMITTED_SHADOW": 1}
    assert snapshot["stages"][0]["stage"] == "stage_10"
    assert snapshot["stages"][0]["transitions"] == 1


@pytest.mark.asyncio
async def test_runner_records_budget_exhaustion_metric() -> None:
    ctx = _ctx(CampaignState.INTELLIGENCE_DRAFT, budget=10, consumed=10.0)
    runner = ScientificPipelineRunner(FakeRepo(ctx), {})

    await runner.run_campaign_until_stop(ctx.campaign_id)

    snapshot = runner.metrics.snapshot()
    assert snapshot["budget_exhaustions"] == 1
    assert snapshot["terminal_states"] == {"INCONCLUSIVE_POWER_DEFICIT": 1}


@pytest.mark.asyncio
async def test_runner_records_failure_metric_before_failing_closed() -> None:
    class _BrokenStage(FakeStage):
        def execute(self, ctx: CampaignContext) -> StageOutcome:
            raise RuntimeError("boom")

    ctx = _ctx(CampaignState.INTELLIGENCE_DRAFT)
    runner = ScientificPipelineRunner(
        FakeRepo(ctx), {CampaignState.INTELLIGENCE_DRAFT: _BrokenStage("s01", StageOutcome(
            next_state=CampaignState.HYPOTHESIS_FORMULATED
        ))}
    )

    with pytest.raises(RuntimeError, match="fail-closed"):
        await runner.run_campaign_until_stop(ctx.campaign_id)

    snapshot = runner.metrics.snapshot()
    assert snapshot["total_failures"] == 1
    assert snapshot["stages"][0]["failures"] == 1
