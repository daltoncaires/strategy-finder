"""Deterministic 10-stage campaign state machine and fail-closed transitions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import UUID

from strategy_finder.domain.taxonomy import FailureTaxonomy


class CampaignState(StrEnum):
    """All 18 states of a Strategy Finder research campaign."""

    # Active states (11)
    INTELLIGENCE_DRAFT = "01_INTELLIGENCE_DRAFT"
    HYPOTHESIS_FORMULATED = "02_HYPOTHESIS_FORMULATED"
    FEASIBILITY_PASSED = "03_FEASIBILITY_PASSED"
    CAMPAIGN_DESIGNED = "04_CAMPAIGN_DESIGNED"
    PIT_DATA_LOCKED = "05_PIT_DATA_LOCKED"
    COMPILED_DAG = "06_COMPILED_DAG"
    SIMULATION_COMPLETED = "07_SIMULATION_COMPLETED"
    STATISTICALLY_VALIDATED = "08_STATISTICALLY_VALIDATED"
    ECONOMICALLY_QUALIFIED = "09_ECONOMICALLY_QUALIFIED"
    ADMITTED_SHADOW = "10_ADMITTED_SHADOW"
    ADMITTED_PRODUCTION = "10_ADMITTED_PRODUCTION"

    # Terminal states (7)
    REJECTED_FEASIBILITY = "REJECTED_FEASIBILITY"
    REJECTED_DATA_INADMISSIBLE = "REJECTED_DATA_INADMISSIBLE"
    REJECTED_INSOLVENCY = "REJECTED_INSOLVENCY"
    REJECTED_STATISTICAL = "REJECTED_STATISTICAL"
    REJECTED_ECONOMIC_HURDLE = "REJECTED_ECONOMIC_HURDLE"
    INCONCLUSIVE_POWER_DEFICIT = "INCONCLUSIVE_POWER_DEFICIT"
    RETIRED_DRIFT_HALTED = "RETIRED_DRIFT_HALTED"


TERMINAL_STATES: frozenset[CampaignState] = frozenset(
    {
        CampaignState.REJECTED_FEASIBILITY,
        CampaignState.REJECTED_DATA_INADMISSIBLE,
        CampaignState.REJECTED_INSOLVENCY,
        CampaignState.REJECTED_STATISTICAL,
        CampaignState.REJECTED_ECONOMIC_HURDLE,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        CampaignState.RETIRED_DRIFT_HALTED,
    }
)


ALLOWED_TRANSITIONS: dict[CampaignState, frozenset[CampaignState]] = {
    CampaignState.INTELLIGENCE_DRAFT: frozenset(
        {
            CampaignState.HYPOTHESIS_FORMULATED,
            CampaignState.REJECTED_FEASIBILITY,
            CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        }
    ),
    CampaignState.HYPOTHESIS_FORMULATED: frozenset(
        {
            CampaignState.FEASIBILITY_PASSED,
            CampaignState.REJECTED_FEASIBILITY,
            CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        }
    ),
    CampaignState.FEASIBILITY_PASSED: frozenset(
        {CampaignState.CAMPAIGN_DESIGNED, CampaignState.INCONCLUSIVE_POWER_DEFICIT}
    ),
    CampaignState.CAMPAIGN_DESIGNED: frozenset(
        {
            CampaignState.PIT_DATA_LOCKED,
            CampaignState.REJECTED_DATA_INADMISSIBLE,
            CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        }
    ),
    CampaignState.PIT_DATA_LOCKED: frozenset(
        {
            CampaignState.COMPILED_DAG,
            CampaignState.REJECTED_DATA_INADMISSIBLE,
            CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        }
    ),
    CampaignState.COMPILED_DAG: frozenset(
        {
            CampaignState.SIMULATION_COMPLETED,
            CampaignState.REJECTED_INSOLVENCY,
            CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        }
    ),
    CampaignState.SIMULATION_COMPLETED: frozenset(
        {
            CampaignState.STATISTICALLY_VALIDATED,
            CampaignState.REJECTED_STATISTICAL,
            CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        }
    ),
    CampaignState.STATISTICALLY_VALIDATED: frozenset(
        {
            CampaignState.ECONOMICALLY_QUALIFIED,
            CampaignState.REJECTED_ECONOMIC_HURDLE,
            CampaignState.INCONCLUSIVE_POWER_DEFICIT,
        }
    ),
    CampaignState.ECONOMICALLY_QUALIFIED: frozenset(
        {CampaignState.ADMITTED_SHADOW, CampaignState.INCONCLUSIVE_POWER_DEFICIT}
    ),
    CampaignState.ADMITTED_SHADOW: frozenset(
        {CampaignState.ADMITTED_PRODUCTION, CampaignState.RETIRED_DRIFT_HALTED}
    ),
    CampaignState.ADMITTED_PRODUCTION: frozenset({CampaignState.RETIRED_DRIFT_HALTED}),
}


class IllegalStateTransitionError(ValueError):
    """Violação de invariante na máquina de estados científica (fail-closed)."""


def validate_transition(from_state: CampaignState, to_state: CampaignState) -> None:
    """Raise IllegalStateTransitionError if the transition is not explicitly permitted."""
    if from_state in TERMINAL_STATES:
        raise IllegalStateTransitionError(
            f"Cannot transition from terminal state {from_state.value}"
        )
    allowed = ALLOWED_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        raise IllegalStateTransitionError(
            f"Invalid transition: {from_state.value} -> {to_state.value}"
        )


@dataclass(frozen=True)
class CampaignContext:
    """Immutable snapshot of a campaign's scientific and budget state."""

    campaign_id: UUID
    hypothesis_id: UUID
    current_state: CampaignState
    last_evidence_hash: str
    initial_capital_brl: float
    allocated_compute_budget_sec: float
    consumed_compute_sec: float


@dataclass(frozen=True)
class StageOutcome:
    """Immutable result of executing a single pipeline stage."""

    next_state: CampaignState
    failure_taxonomy: FailureTaxonomy = FailureTaxonomy.NONE
    evidence_payload: dict[str, Any] = field(default_factory=dict)
    elapsed_compute_sec: float = 0.0
    evidence_hash: str = field(init=False)

    def __post_init__(self) -> None:
        taxonomy = FailureTaxonomy(self.failure_taxonomy)
        object.__setattr__(self, "failure_taxonomy", taxonomy)
        canonical = json.dumps(
            {
                "next_state": self.next_state.value,
                "failure_taxonomy": taxonomy.value,
                "evidence_payload": self.evidence_payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        object.__setattr__(self, "evidence_hash", digest)
