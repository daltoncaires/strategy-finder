"""Stage 02: Hypothesis Factory & Bayesian EVOI Prioritization."""

from __future__ import annotations

import math
from typing import Any, Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import FailureTaxonomy, MechanismFamily


class HypothesisCatalogPort(Protocol):
    async def fetch_all_priors(self) -> dict[str, Any]: ...

    async def fetch_existing_signatures(self) -> list[dict[str, Any]]: ...

    async def register_ranked_hypotheses(self, records: list[dict[str, Any]]) -> int: ...


class CandidateHypothesisBlueprint(BaseModel):
    """Strict falsifiable hypothesis blueprint."""

    code: str = Field(pattern=r"^[A-Z0-9_]{4,64}$")
    mechanism_family: MechanismFamily
    economic_rationale: str = Field(min_length=80)
    falsification_criterion: str = Field(min_length=30)
    target_cadence: Literal["1m", "5m", "15m", "1h", "4h"]
    expected_holding_bars_min: int = Field(default=1, ge=1)
    expected_holding_bars_max: int = Field(ge=1)
    planned_variant_count_m: int = Field(ge=1, le=200)
    required_features: list[str] = Field(min_length=1)
    parent_hypothesis_id: UUID | None = None

    @model_validator(mode="after")
    def _check_microstructure_features(self) -> CandidateHypothesisBlueprint:
        if self.expected_holding_bars_max < self.expected_holding_bars_min:
            raise ValueError("expected_holding_bars_max must be >= expected_holding_bars_min")
        if (
            self.target_cadence == "1m"
            and self.expected_holding_bars_max <= 2
            and "best_bid" not in self.required_features
        ):
            raise ValueError("1m ultra-short-horizon hypotheses require 'best_bid' feature")
        return self


#: Cadence compute-cost multipliers (docs/11 §EVOI): intraday data costs more flops.
CADENCE_COST_MULTIPLIER: dict[str, float] = {
    "1m": 3.0,
    "5m": 1.5,
    "15m": 1.0,
    "1h": 0.6,
    "4h": 0.4,
}

#: Non-informative prior for families absent from the catalog (docs/05 defaults):
#: Beta(1, 4), E[ΔR]=0.075, mean compute 120s.  Single source for both paths.
DEFAULT_PRIOR: tuple[float, float, float, float] = (1.0, 4.0, 0.075, 120.0)


def _holding_midpoint(existing: dict[str, Any]) -> float | None:
    if "holding_midpoint" in existing:
        return float(existing["holding_midpoint"])
    lo = existing.get("expected_holding_bars_min", existing.get("holding_min"))
    hi = existing.get("expected_holding_bars_max", existing.get("holding_max"))
    if lo is None or hi is None:
        return None
    return 0.5 * (float(lo) + float(hi))


class EvoIScorer:
    """Computes Expected Value of Information (EVOI) with structural novelty penalty.

    Implements docs/11: structural similarity (family 0.35 + cadence 0.15 +
    log-decayed holding horizon 0.20 + feature Jaccard 0.30, same-code skipped,
    capped at 0.95) and a cadence-scaled compute cost ``base * mult * M/20``
    plus the multiplicity penalty, floored at 1.0, rounded to 6dp.
    """

    def __init__(self, kappa: float = 0.50, lambda_mult: float = 4.50) -> None:
        self.kappa = kappa
        self.lambda_mult = lambda_mult

    @staticmethod
    def structural_similarity(h: CandidateHypothesisBlueprint, existing: dict[str, Any]) -> float:
        if existing.get("code") == h.code:
            return 0.0
        fam_match = 1.0 if h.mechanism_family == existing.get("mechanism_family") else 0.0
        cad_match = 1.0 if h.target_cadence == existing.get("target_cadence") else 0.3
        ex_feats = set(existing.get("feature_signature", []))
        h_feats = set(h.required_features)
        union = h_feats | ex_feats
        jaccard = len(h_feats & ex_feats) / len(union) if union else 0.0
        cand_mid = 0.5 * (h.expected_holding_bars_min + h.expected_holding_bars_max)
        past_mid = _holding_midpoint(existing)
        if past_mid is None:
            horizon_sim = 0.0
        else:
            ratio = max(cand_mid, past_mid) / max(1.0, min(cand_mid, past_mid))
            horizon_sim = 1.0 / (1.0 + math.log(ratio))
        sim = 0.35 * fam_match + 0.15 * cad_match + 0.20 * horizon_sim + 0.30 * jaccard
        return min(0.95, sim)

    def score(
        self,
        h: CandidateHypothesisBlueprint,
        alpha: float,
        beta: float,
        mean_expected_delta_r: float,
        mean_compute_cost_sec: float,
        existing_signatures: list[dict[str, Any]],
    ) -> float:
        if alpha <= 0.0 or beta <= 0.0:
            raise ValueError("EVOI prior alpha/beta must be > 0")
        if mean_compute_cost_sec < 0.0 or not math.isfinite(mean_expected_delta_r):
            raise ValueError("EVOI prior cost/expected delta must be finite and cost >= 0")
        p_hat = alpha / (alpha + beta)
        sigma = math.sqrt((alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0)))
        rho_max = max(
            (self.structural_similarity(h, ex) for ex in existing_signatures),
            default=0.0,
        )
        novelty = max(0.05, 1.0 - rho_max)
        cadence_mult = CADENCE_COST_MULTIPLIER[h.target_cadence]
        est_compute = mean_compute_cost_sec * cadence_mult * (h.planned_variant_count_m / 20.0)
        denom = max(1.0, est_compute + self.lambda_mult * h.planned_variant_count_m)
        value = ((p_hat + self.kappa * sigma) * mean_expected_delta_r * novelty / denom) * 10000.0
        return round(value, 6)


class Stage02HypothesisFactory:
    """Validates and ranks candidate hypotheses; fails closed if none are admissible."""

    def __init__(
        self,
        scorer: EvoIScorer | None = None,
        catalog: HypothesisCatalogPort | None = None,
    ) -> None:
        self.scorer = scorer or EvoIScorer()
        self.catalog = catalog

    def _score_all(
        self,
        blueprints: list[CandidateHypothesisBlueprint],
        priors_by_family: dict[str, tuple[float, float, float, float]],
        existing_signatures: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        scored_records: list[dict[str, Any]] = []
        for bp in blueprints:
            alpha, beta, mean_dr, mean_cost = priors_by_family.get(
                bp.mechanism_family, DEFAULT_PRIOR
            )
            evoi = self.scorer.score(bp, alpha, beta, mean_dr, mean_cost, existing_signatures)
            scored_records.append(
                {
                    "code": bp.code,
                    "mechanism_family": bp.mechanism_family.value,
                    "economic_rationale": bp.economic_rationale,
                    "falsification_criterion": bp.falsification_criterion,
                    "target_cadence": bp.target_cadence,
                    "expected_holding_bars_min": bp.expected_holding_bars_min,
                    "expected_holding_bars_max": bp.expected_holding_bars_max,
                    "planned_variant_count_m": bp.planned_variant_count_m,
                    "required_features": list(bp.required_features),
                    "parent_hypothesis_id": (
                        str(bp.parent_hypothesis_id) if bp.parent_hypothesis_id else None
                    ),
                    "evoi_priority_score": evoi,
                }
            )
        scored_records.sort(key=lambda r: float(r["evoi_priority_score"]), reverse=True)
        return scored_records

    def execute(
        self,
        blueprints: list[CandidateHypothesisBlueprint],
        priors_by_family: dict[str, tuple[float, float, float, float]],
        existing_signatures: list[dict[str, Any]],
    ) -> StageOutcome:
        scored_records = self._score_all(blueprints, priors_by_family, existing_signatures)
        if not scored_records:
            return StageOutcome(
                next_state=CampaignState.REJECTED_FEASIBILITY,
                failure_taxonomy=FailureTaxonomy.INSUFFICIENT_CAPACITY,
                evidence_payload={"reason": "No admissible hypotheses after validation"},
            )
        return StageOutcome(
            next_state=CampaignState.HYPOTHESIS_FORMULATED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "hypotheses_persisted": len(scored_records),
                "ranked_hypotheses": scored_records,
                "top_priority_hypothesis": scored_records[0]["code"],
                "top_evoi_score": scored_records[0]["evoi_priority_score"],
            },
        )

    async def run_and_persist(
        self,
        blueprints: list[CandidateHypothesisBlueprint],
    ) -> StageOutcome:
        """Rank using catalog priors/signatures and persist the ranked hypotheses."""
        if self.catalog is None:
            raise RuntimeError("run_and_persist requires a hypothesis catalog")
        priors = await self.catalog.fetch_all_priors()
        signatures = await self.catalog.fetch_existing_signatures()
        priors_tuple = {
            family: (
                getattr(p, "alpha_successes", 1.0),
                getattr(p, "beta_failures", 4.0),
                getattr(p, "mean_expected_delta_r", DEFAULT_PRIOR[2]),
                getattr(p, "mean_compute_cost_sec", DEFAULT_PRIOR[3]),
            )
            for family, p in priors.items()
        }
        scored = self._score_all(blueprints, priors_tuple, signatures)
        persisted = await self.catalog.register_ranked_hypotheses(scored) if scored else 0
        if not scored:
            return StageOutcome(
                next_state=CampaignState.REJECTED_FEASIBILITY,
                failure_taxonomy=FailureTaxonomy.INSUFFICIENT_CAPACITY,
                evidence_payload={"reason": "No admissible hypotheses after validation"},
            )
        return StageOutcome(
            next_state=CampaignState.HYPOTHESIS_FORMULATED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "hypotheses_persisted": persisted,
                "top_priority_hypothesis": scored[0]["code"],
                "top_evoi_score": scored[0]["evoi_priority_score"],
            },
        )
