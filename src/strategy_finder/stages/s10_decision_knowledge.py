"""Stage 10: Decision & Knowledge Admission (Shadow Incubation Gate)."""

from __future__ import annotations

from strategy_finder.domain.state_machine import CampaignState, StageOutcome


class Stage10DecisionKnowledge:
    """Admits qualified strategies into 10_ADMITTED_SHADOW awaiting human ratification."""

    def execute(self, manifest_sha256: str, compiler_signature_valid: bool) -> StageOutcome:
        if not compiler_signature_valid:
            raise PermissionError("Compiler SSH signature invalid; cannot admit to SHADOW")
        return StageOutcome(
            next_state=CampaignState.ADMITTED_SHADOW,
            failure_taxonomy="NONE",
            evidence_payload={"manifest_sha256": manifest_sha256},
        )
