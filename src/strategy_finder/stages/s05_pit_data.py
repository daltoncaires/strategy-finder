"""Stage 05: Point-in-Time Data Lock & Calibration Gate."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import FailureTaxonomy
from strategy_finder.etl.merkle import compute_merkle_root


class Stage05PitDataLock:
    """Locks the PiT snapshot, sealing its Merkle root before any simulation."""

    def execute(
        self,
        calibration_hash: str,
        calibration_passed: bool,
        dataset_merkle_root: str | None = None,
        dataset_paths: Iterable[Path | str] | None = None,
    ) -> StageOutcome:
        paths = list(dataset_paths) if dataset_paths is not None else []
        computed_root = compute_merkle_root(paths) if paths else None

        if (
            computed_root is not None
            and dataset_merkle_root is not None
            and computed_root != dataset_merkle_root
        ):
            return StageOutcome(
                next_state=CampaignState.REJECTED_DATA_INADMISSIBLE,
                failure_taxonomy=FailureTaxonomy.PARITY_VERIFICATION_FAILED,
                evidence_payload={
                    "provided_merkle_root": dataset_merkle_root,
                    "computed_merkle_root": computed_root,
                    "dataset_files": len(paths),
                },
            )

        root = computed_root or dataset_merkle_root
        if root is None:
            raise ValueError("Stage 05 requires dataset_paths or dataset_merkle_root")

        payload = {
            "dataset_merkle_root": root,
            "calibration_hash": calibration_hash,
            "dataset_files": len(paths) or None,
        }
        if not calibration_passed:
            return StageOutcome(
                next_state=CampaignState.REJECTED_DATA_INADMISSIBLE,
                failure_taxonomy=FailureTaxonomy.PIT_DATA_UNAVAILABLE,
                evidence_payload=payload,
            )
        return StageOutcome(
            next_state=CampaignState.PIT_DATA_LOCKED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload=payload,
        )
