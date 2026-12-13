"""Stage 05: Point-in-Time Data Lock & Calibration Gate."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import FailureTaxonomy
from strategy_finder.etl.merkle import compute_merkle_root

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_sha256(value: str | None) -> bool:
    return value is not None and bool(_SHA256_RE.match(value))


class Stage05PitDataLock:
    """Locks the PiT snapshot, sealing its Merkle root before any simulation.

    Fail-closed: a lock requires a well-formed SHA-256 calibration hash that
    was registered and passed, and a well-formed Merkle root that either was
    recomputed from ``dataset_paths`` (and matches when also provided) or was
    provided in valid format.  Missing/invalid material yields
    ``REJECTED_DATA_INADMISSIBLE`` instead of raising, so the runner records
    the terminal transition in the audit log.
    """

    def _reject(self, reason: str, payload: dict[str, object]) -> StageOutcome:
        return StageOutcome(
            next_state=CampaignState.REJECTED_DATA_INADMISSIBLE,
            failure_taxonomy=FailureTaxonomy.PIT_DATA_UNAVAILABLE,
            evidence_payload={**payload, "reason": reason},
        )

    def execute(
        self,
        calibration_hash: str,
        calibration_passed: bool,
        dataset_merkle_root: str | None = None,
        dataset_paths: Iterable[Path | str] | None = None,
    ) -> StageOutcome:
        paths = list(dataset_paths) if dataset_paths is not None else []
        computed_root = compute_merkle_root(paths) if paths else None

        if not _is_sha256(calibration_hash):
            return self._reject(
                "calibration_hash_missing_or_malformed",
                {"calibration_hash": calibration_hash, "dataset_files": len(paths)},
            )
        if not calibration_passed:
            return self._reject(
                "calibration_not_passed",
                {
                    "calibration_hash": calibration_hash,
                    "dataset_merkle_root": computed_root or dataset_merkle_root,
                    "dataset_files": len(paths),
                },
            )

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
            return self._reject(
                "dataset_root_missing",
                {"calibration_hash": calibration_hash, "dataset_files": len(paths)},
            )
        if not _is_sha256(root):
            return self._reject(
                "dataset_merkle_root_malformed",
                {"calibration_hash": calibration_hash, "dataset_merkle_root": root},
            )

        return StageOutcome(
            next_state=CampaignState.PIT_DATA_LOCKED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "dataset_merkle_root": root,
                "calibration_hash": calibration_hash,
                "dataset_files": len(paths) or None,
            },
        )
