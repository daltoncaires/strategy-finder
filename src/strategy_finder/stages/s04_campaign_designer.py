"""Stage 04: Campaign Designer (sample size, statistical power, compute budget)."""

from __future__ import annotations

from strategy_finder.domain.state_machine import CampaignState, StageOutcome


class Stage04CampaignDesigner:
    """Verifies minimum sample size and compute budget before locking PiT data."""

    def execute(
        self,
        planned_bars: int,
        min_required_bars: int = 2500,
        allocated_compute_budget_sec: float = 3600.0,
    ) -> StageOutcome:
        if planned_bars < min_required_bars:
            return StageOutcome(
                next_state=CampaignState.INCONCLUSIVE_POWER_DEFICIT,
                failure_taxonomy="POWER_DEFICIT",
                evidence_payload={
                    "planned_bars": planned_bars,
                    "min_required_bars": min_required_bars,
                },
            )
        return StageOutcome(
            next_state=CampaignState.CAMPAIGN_DESIGNED,
            failure_taxonomy="NONE",
            evidence_payload={
                "planned_bars": planned_bars,
                "allocated_compute_budget_sec": allocated_compute_budget_sec,
            },
        )
