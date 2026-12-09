"""Canonical taxonomies shared by the state machine, stages and PostgreSQL schema.

These enums are the single Python source of truth for the ``failure_taxonomy_enum``
and ``mechanism_family_enum`` PostgreSQL types defined in ``docs/05`` and used by
the audit tables.  Stage outcomes may only carry a value from
:class:`FailureTaxonomy`; mechanism hypotheses may only target a value from
:class:`MechanismFamily`.
"""

from __future__ import annotations

from enum import StrEnum


class FailureTaxonomy(StrEnum):
    """Fail-closed rejection taxonomy persisted in ``research_campaigns``."""

    NONE = "NONE"
    COST_FRICTION_EXCEEDED = "COST_FRICTION_EXCEEDED"
    INSUFFICIENT_CAPACITY = "INSUFFICIENT_CAPACITY"
    PIT_DATA_UNAVAILABLE = "PIT_DATA_UNAVAILABLE"
    MARGIN_LIQUIDATION = "MARGIN_LIQUIDATION"
    LOW_DEFLATED_SHARPE = "LOW_DEFLATED_SHARPE"
    HIGH_OVERFITTING_PBO = "HIGH_OVERFITTING_PBO"
    REGIME_INSTABILITY = "REGIME_INSTABILITY"
    BOOTSTRAP_NULL_NOT_REJECTED = "BOOTSTRAP_NULL_NOT_REJECTED"
    BELOW_SELIC_HURDLE = "BELOW_SELIC_HURDLE"
    DRAWDOWN_LIMIT_BREACHED = "DRAWDOWN_LIMIT_BREACHED"
    LIVE_SLIPPAGE_DRIFT = "LIVE_SLIPPAGE_DRIFT"
    COMPUTE_BUDGET_EXCEEDED = "COMPUTE_BUDGET_EXCEEDED"
    PARITY_VERIFICATION_FAILED = "PARITY_VERIFICATION_FAILED"
    EXECUTION_FRAGILITY = "EXECUTION_FRAGILITY"


class MechanismFamily(StrEnum):
    """Economic mechanisms the Hypothesis Factory may investigate."""

    FUNDING_IMBALANCE = "FUNDING_IMBALANCE"
    LIQUIDATION_CASCADE = "LIQUIDATION_CASCADE"
    BASIS_CONVERGENCE = "BASIS_CONVERGENCE"
    OPEN_INTEREST_DIVERGENCE = "OPEN_INTEREST_DIVERGENCE"
    VOLATILITY_REGIME_SHIFT = "VOLATILITY_REGIME_SHIFT"
    CROSS_SECTIONAL_MOMENTUM = "CROSS_SECTIONAL_MOMENTUM"
    ORDERBOOK_IMBALANCE = "ORDERBOOK_IMBALANCE"


#: Bayesian prior update ``(Δα, Δβ)`` applied per terminal outcome (docs/05 §3.B).
FAILURE_UPDATE_WEIGHTS: dict[FailureTaxonomy, tuple[float, float]] = {
    FailureTaxonomy.NONE: (1.00, 0.00),
    FailureTaxonomy.COST_FRICTION_EXCEEDED: (0.00, 0.50),
    FailureTaxonomy.INSUFFICIENT_CAPACITY: (0.00, 0.25),
    FailureTaxonomy.PIT_DATA_UNAVAILABLE: (0.00, 0.10),
    FailureTaxonomy.MARGIN_LIQUIDATION: (0.00, 0.75),
    FailureTaxonomy.LOW_DEFLATED_SHARPE: (0.00, 1.00),
    FailureTaxonomy.HIGH_OVERFITTING_PBO: (0.15, 0.35),
    FailureTaxonomy.REGIME_INSTABILITY: (0.15, 0.35),
    FailureTaxonomy.BOOTSTRAP_NULL_NOT_REJECTED: (0.00, 1.00),
    FailureTaxonomy.BELOW_SELIC_HURDLE: (0.10, 0.40),
    FailureTaxonomy.DRAWDOWN_LIMIT_BREACHED: (0.00, 0.50),
    FailureTaxonomy.LIVE_SLIPPAGE_DRIFT: (0.00, 0.50),
    FailureTaxonomy.COMPUTE_BUDGET_EXCEEDED: (0.00, 0.10),
    FailureTaxonomy.PARITY_VERIFICATION_FAILED: (0.00, 0.10),
    FailureTaxonomy.EXECUTION_FRAGILITY: (0.00, 0.50),
}
