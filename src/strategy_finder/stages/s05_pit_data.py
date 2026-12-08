"""Stage 05: Point-in-Time Data Lock & Calibration Gate."""

from __future__ import annotations

from strategy_finder.domain.state_machine import CampaignState, StageOutcome


class Stage05PitDataLock:
    """Locks PiT dataset snapshot only if Spike-and-Recovery calibration passed."""

    def execute(
        self,
        dataset_merkle_root: str,
        calibration_hash: str,
        calibration_passed: bool,
    ) -> StageOutcome:
        if not calibration_passed:
            return StageOutcome(
                next_state=CampaignState.REJECTED_DATA_INADMISSIBLE,
                failure_taxonomy="DATA_PIT_CONTAMINATION",
                evidence_payload={
                    "dataset_merkle_root": dataset_merkle_root,
                    "calibration_hash": calibration_hash,
                },
            )
        return StageOutcome(
            next_state=CampaignState.PIT_DATA_LOCKED,
            failure_taxonomy="NONE",
            evidence_payload={
                "dataset_merkle_root": dataset_merkle_root,
                "calibration_hash": calibration_hash,
            },
        )
