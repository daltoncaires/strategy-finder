"""Unit tests for the deterministic 10-stage campaign state machine."""

import pytest

from strategy_finder.domain.state_machine import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATES,
    CampaignState,
    StageOutcome,
    validate_transition,
)


def test_terminal_states_reject_all_transitions() -> None:
    for terminal in TERMINAL_STATES:
        for target in CampaignState:
            with pytest.raises(ValueError, match="terminal state"):
                validate_transition(terminal, target)


def test_allowed_transitions_succeed() -> None:
    for src, targets in ALLOWED_TRANSITIONS.items():
        for dst in targets:
            validate_transition(src, dst)


def test_evidence_hash_is_order_invariant() -> None:
    o1 = StageOutcome(
        next_state=CampaignState.STATISTICALLY_VALIDATED,
        failure_taxonomy="NONE",
        evidence_payload={"b": 2, "a": 1},
        elapsed_compute_sec=1.0,
    )
    o2 = StageOutcome(
        next_state=CampaignState.STATISTICALLY_VALIDATED,
        failure_taxonomy="NONE",
        evidence_payload={"a": 1, "b": 2},
        elapsed_compute_sec=99.0,
    )
    assert len(o1.evidence_hash) == 64
    assert o1.evidence_hash == o2.evidence_hash
