"""Stage 02: Hypothesis Factory & Bayesian EVOI Prioritization."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from strategy_finder.domain.state_machine import CampaignState, StageOutcome


class CandidateHypothesisBlueprint(BaseModel):
    """Strict falsifiable hypothesis blueprint."""

    code: str = Field(pattern=r"^[A-Z0-9_]{4,64}$")
    mechanism_family: str
    economic_rationale: str = Field(min_length=80)
    falsification_criterion: str = Field(min_length=30)
    target_cadence: Literal["1m", "5m", "15m", "1h", "4h"]
    expected_holding_bars_max: int = Field(ge=1)
    planned_variant_count_m: int = Field(ge=1, le=200)
    required_features: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_microstructure_features(self) -> CandidateHypothesisBlueprint:
        if (
            self.target_cadence == "1m"
            and self.expected_holding_bars_max <= 2
            and "best_bid" not in self.required_features
        ):
            raise ValueError("1m ultra-short-horizon hypotheses require 'best_bid' feature")
        return self


class EvoIScorer:
    """Computes Expected Value of Information (EVOI) with structural novelty penalty."""

    def __init__(self, kappa: float = 0.50, lambda_mult: float = 4.50) -> None:
        self.kappa = kappa
        self.lambda_mult = lambda_mult

    @staticmethod
    def structural_similarity(
        h: CandidateHypothesisBlueprint, existing: dict[str, Any]
    ) -> float:
        fam_match = 1.0 if h.mechanism_family == existing.get("mechanism_family") else 0.0
        cad_match = 1.0 if h.target_cadence == existing.get("target_cadence") else 0.0
        ex_feats = set(existing.get("feature_signature", []))
        h_feats = set(h.required_features)
        union = h_feats | ex_feats
        jaccard = len(h_feats & ex_feats) / len(union) if union else 0.0
        sim = 0.35 * fam_match + 0.15 * cad_match + 0.30 * jaccard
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
        p_hat = alpha / (alpha + beta)
        sigma = math.sqrt((alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0)))
        rho_max = max(
            (self.structural_similarity(h, ex) for ex in existing_signatures),
            default=0.0,
        )
        novelty = max(0.05, 1.0 - rho_max)
        denom = mean_compute_cost_sec + self.lambda_mult * h.planned_variant_count_m
        return ((p_hat + self.kappa * sigma) * mean_expected_delta_r * novelty / denom) * 10000.0


class Stage02HypothesisFactory:
    """Validates and ranks candidate hypotheses; fails closed if none are admissible."""

    def __init__(self, scorer: EvoIScorer | None = None) -> None:
        self.scorer = scorer or EvoIScorer()

    def execute(
        self,
        blueprints: list[CandidateHypothesisBlueprint],
        priors_by_family: dict[str, tuple[float, float, float, float]],
        existing_signatures: list[dict[str, Any]],
    ) -> StageOutcome:
        scored_records: list[dict[str, Any]] = []
        for bp in blueprints:
            alpha, beta, mean_dr, mean_cost = priors_by_family.get(
                bp.mechanism_family, (1.0, 4.0, 0.067, 60.0)
            )
            evoi = self.scorer.score(
                bp, alpha, beta, mean_dr, mean_cost, existing_signatures
            )
            scored_records.append({"code": bp.code, "evoi_score": evoi})

        if not scored_records:
            return StageOutcome(
                next_state=CampaignState.REJECTED_FEASIBILITY,
                failure_taxonomy="CAPITAL_INFEASIBLE",
                evidence_payload={"reason": "No admissible hypotheses after validation"},
            )

        scored_records.sort(key=lambda r: r["evoi_score"], reverse=True)
        return StageOutcome(
            next_state=CampaignState.HYPOTHESIS_FORMULATED,
            failure_taxonomy="NONE",
            evidence_payload={"ranked_hypotheses": scored_records},
        )
