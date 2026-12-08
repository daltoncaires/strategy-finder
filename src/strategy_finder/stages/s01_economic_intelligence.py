"""Stage 01: Economic Intelligence & Mechanism Discovery."""

from __future__ import annotations

from dataclasses import dataclass

from strategy_finder.domain.state_machine import CampaignState, StageOutcome


@dataclass(frozen=True)
class IntelligenceBrief:
    """Structured economic intelligence brief."""

    mechanism_family: str
    market_friction: str
    literature_ref: str


class Stage01EconomicIntelligence:
    """Validates that a candidate mechanism has a documented economic friction."""

    def execute(self, brief: IntelligenceBrief) -> StageOutcome:
        if not brief.mechanism_family or not brief.market_friction:
            raise ValueError("mechanism_family and market_friction must be non-empty")
        return StageOutcome(
            next_state=CampaignState.HYPOTHESIS_FORMULATED,
            failure_taxonomy="NONE",
            evidence_payload={
                "mechanism_family": brief.mechanism_family,
                "market_friction": brief.market_friction,
                "literature_ref": brief.literature_ref,
            },
        )
