"""Deterministic 10-stage campaign state machine and fail-closed transitions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class CampaignState(StrEnum):
    """All 18 states of a Strategy Finder research campaign."""

    # Active states (11)
    INTELLIGENCE_DRAFT = "01_INTELLIGENCE_DRAFT"
    HYPOTHESIS_FORMULATED = "02_HYPOTHESIS_FORMULATED"
    FEASIBILITY_PASSED = "03_FEASIBILITY_PASSED"
    CAMPAIGN_DESIGNED = "04_CAMPAIGN_DESIGNED"
    PIT_DATA_LOCKED = "05_PIT_DATA_LOCKED"
    MANIFEST_COMPILED = "06_MANIFEST_COMPILED"
    SIMULATION_COMPLETED = "07_SIMULATION_COMPLETED"
    STAT_VALIDATION_PASSED = "08_STAT_VALIDATION_PASSED"
    ECON_QUALIFICATION_PASSED = "09_ECON_QUALIFICATION_PASSED"
    ADMITTED_SHADOW = "10_ADMITTED_SHADOW"
    ADMITTED_PRODUCTION = "10_ADMITTED_PRODUCTION"

    # Terminal states (7)
    REJECTED_FEASIBILITY = "REJECTED_FEASIBILITY"
    REJECTED_DATA_INADMISSIBLE = "REJECTED_DATA_INADMISSIBLE"
    REJECTED_INSOLVENCY = "REJECTED_INSOLVENCY"
    REJECTED_STATISTICAL_NOISE = "REJECTED_STATISTICAL_NOISE"
    REJECTED_ECON_HURDLE = "REJECTED_ECON_HURDLE"
    INCONCLUSIVE_POWER_DEFICIT = "INCONCLUSIVE_POWER_DEFICIT"
    RETIRED_DRIFT_HALTED = "RETIRED_DRIFT_HALTED"


TERMINAL_STATES: frozenset[CampaignState] = frozenset(
    {
        CampaignState.REJECTED_FEASIBILITY,
        CampaignState.REJECTED_DATA_INADMISSIBLE,
        CampaignState.REJECTED_INSOLVENCY,
        CampaignState.REJECTED_STATISTICAL_NOISE,
        CampaignState.REJECTED_ECON_HURDLE,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        CampaignState.RETIRED_DRIFT_HALTED,
    }
)


ALLOWED_TRANSITIONS: dict[CampaignState, frozenset[CampaignState]] = {
    CampaignState.INTELLIGENCE_DRAFT: frozenset({CampaignState.HYPOTHESIS_FORMULATED}),
    CampaignState.HYPOTHESIS_FORMULATED: frozenset(
        {CampaignState.FEASIBILITY_PASSED, CampaignState.REJECTED_FEASIBILITY}
    ),
    CampaignState.FEASIBILITY_PASSED: frozenset(
        {CampaignState.CAMPAIGN_DESIGNED, CampaignState.INCONCLUSIVE_POWER_DEFICIT}
    ),
    CampaignState.CAMPAIGN_DESIGNED: frozenset(
        {CampaignState.PIT_DATA_LOCKED, CampaignState.REJECTED_DATA_INADMISSIBLE}
    ),
    CampaignState.PIT_DATA_LOCKED: frozenset({CampaignState.MANIFEST_COMPILED}),
    CampaignState.MANIFEST_COMPILED: frozenset(
        {CampaignState.SIMULATION_COMPLETED, CampaignState.REJECTED_INSOLVENCY}
    ),
    CampaignState.SIMULATION_COMPLETED: frozenset(
        {
            CampaignState.STAT_VALIDATION_PASSED,
            CampaignState.REJECTED_STATISTICAL_NOISE,
            CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        }
    ),
    CampaignState.STAT_VALIDATION_PASSED: frozenset(
        {CampaignState.ECON_QUALIFICATION_PASSED, CampaignState.REJECTED_ECON_HURDLE}
    ),
    CampaignState.ECON_QUALIFICATION_PASSED: frozenset({CampaignState.ADMITTED_SHADOW}),
    CampaignState.ADMITTED_SHADOW: frozenset(
        {CampaignState.ADMITTED_PRODUCTION, CampaignState.RETIRED_DRIFT_HALTED}
    ),
    CampaignState.ADMITTED_PRODUCTION: frozenset({CampaignState.RETIRED_DRIFT_HALTED}),
}


def validate_transition(from_state: CampaignState, to_state: CampaignState) -> None:
    """Raise ValueError if the transition is not explicitly permitted."""
    if from_state in TERMINAL_STATES:
        raise ValueError(f"Cannot transition from terminal state {from_state.value}")
    allowed = ALLOWED_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        raise ValueError(f"Invalid transition: {from_state.value} -> {to_state.value}")


@dataclass(frozen=True)
class StageOutcome:
    """Immutable result of executing a single pipeline stage."""

    next_state: CampaignState
    failure_taxonomy: str = "NONE"
    evidence_payload: dict[str, Any] = field(default_factory=dict)
    elapsed_compute_sec: float = 0.0
    evidence_hash: str = field(init=False)

    def __post_init__(self) -> None:
        canonical = json.dumps(
            {
                "next_state": self.next_state.value,
                "failure_taxonomy": self.failure_taxonomy,
                "evidence_payload": self.evidence_payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        object.__setattr__(self, "evidence_hash", digest)
