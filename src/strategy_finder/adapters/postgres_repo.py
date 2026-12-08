"""Async SQLAlchemy 2.0 PostgreSQL governance repository."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from strategy_finder.domain.state_machine import CampaignState, validate_transition

_BAYESIAN_UPDATE_WEIGHTS: dict[str, tuple[float, float]] = {
    "NONE": (1.0, 0.0),
    "COST_FRICTION_EXCEEDED": (0.0, 0.50),
    "CAPITAL_INFEASIBLE": (0.0, 0.25),
    "DATA_PIT_CONTAMINATION": (0.0, 0.10),
    "INSOLVENCY_LIQUIDATION": (0.0, 0.75),
    "LOW_DEFLATED_SHARPE": (0.0, 1.00),
    "REGIME_INSTABILITY_HIGH_PBO": (0.15, 0.35),
    "BOOTSTRAP_NULL_NOT_REJECTED": (0.0, 1.00),
    "EXECUTION_FRAGILITY": (0.0, 0.50),
    "ECON_HURDLE_NOT_MET": (0.10, 0.40),
    "POWER_DEFICIT": (0.0, 0.10),
    "LIVE_DRIFT_HALTED": (0.0, 0.50),
}


class PostgresGovernanceRepository:
    """Transactional governance repository implementing GovernanceRepoPort & AlertPort."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def commit_transition(
        self,
        campaign_id: UUID,
        from_state: CampaignState,
        to_state: CampaignState,
        failure_taxonomy: str,
        evidence_hash: str,
        elapsed_compute_sec: float,
        metadata: dict[str, Any],
    ) -> None:
        validate_transition(from_state, to_state)
        async with self._session_factory() as session, session.begin():
            row = (
                await session.execute(
                    text(
                        "SELECT current_state FROM research_campaigns "
                        "WHERE campaign_id = :cid FOR UPDATE"
                    ),
                    {"cid": str(campaign_id)},
                )
            ).fetchone()
            if row is None:
                raise KeyError(f"Campaign {campaign_id} not found")
            if row[0] != from_state.value:
                raise RuntimeError(
                    f"Optimistic state mismatch: expected {from_state.value}, got {row[0]}"
                )

            await session.execute(
                text(
                    "UPDATE research_campaigns "
                    "SET current_state = :to_state, failure_taxonomy = :tax, "
                    "consumed_compute_sec = consumed_compute_sec + :elapsed, "
                    "updated_at = now() WHERE campaign_id = :cid"
                ),
                {
                    "to_state": to_state.value,
                    "tax": failure_taxonomy,
                    "elapsed": elapsed_compute_sec,
                    "cid": str(campaign_id),
                },
            )
            await session.execute(
                text(
                    "INSERT INTO state_transition_log "
                    "(campaign_id, from_state, to_state, "
                    "failure_taxonomy, evidence_hash, metadata) "
                    "VALUES (:cid, :from_s, :to_s, :tax, :ehash, CAST(:meta AS jsonb)) "
                    "ON CONFLICT (campaign_id, evidence_hash) DO NOTHING"
                ),
                {
                    "cid": str(campaign_id),
                    "from_s": from_state.value,
                    "to_s": to_state.value,
                    "tax": failure_taxonomy,
                    "ehash": evidence_hash,
                    "meta": json.dumps(metadata),
                },
            )

    async def fetch_existing_signatures(self) -> list[dict[str, Any]]:
        """Fetch existing hypothesis signatures for EVOI novelty/redundancy scoring."""
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT code, mechanism_family::text, target_cadence, feature_signature "
                        "FROM hypotheses"
                    )
                )
            ).fetchall()
            return [
                {
                    "code": r[0],
                    "mechanism_family": r[1],
                    "target_cadence": r[2],
                    "feature_signature": r[3] or [],
                }
                for r in rows
            ]

    async def update_evoi_priors(
        self,
        mechanism_family: str,
        failure_taxonomy: str,
        elapsed_compute_sec: float,
        realized_delta_r: float | None = None,
    ) -> None:
        d_alpha, d_beta = _BAYESIAN_UPDATE_WEIGHTS.get(failure_taxonomy, (0.0, 0.25))
        async with self._session_factory() as session, session.begin():
            row = (
                await session.execute(
                    text(
                        "SELECT alpha, beta, mean_compute_cost_sec, mean_expected_delta_r "
                        "FROM mechanism_knowledge_priors WHERE mechanism_family = :fam FOR UPDATE"
                    ),
                    {"fam": mechanism_family},
                )
            ).fetchone()
            if row is None:
                alpha, beta, mean_cost, mean_dr = 1.0 + d_alpha, 4.0 + d_beta, 60.0, 0.067
            else:
                alpha = float(row[0]) + d_alpha
                beta = float(row[1]) + d_beta
                mean_cost = 0.85 * float(row[2]) + 0.15 * elapsed_compute_sec
                mean_dr = float(row[3])
                if realized_delta_r is not None:
                    mean_dr = 0.80 * mean_dr + 0.20 * realized_delta_r
                    if d_alpha >= 0.9:
                        mean_dr = max(mean_dr, 0.067)

            await session.execute(
                text(
                    "INSERT INTO mechanism_knowledge_priors "
                    "(mechanism_family, alpha, beta, mean_compute_cost_sec, mean_expected_delta_r) "
                    "VALUES (:fam, :a, :b, :cost, :dr) "
                    "ON CONFLICT (mechanism_family) DO UPDATE SET "
                    "alpha = EXCLUDED.alpha, beta = EXCLUDED.beta, "
                    "mean_compute_cost_sec = EXCLUDED.mean_compute_cost_sec, "
                    "mean_expected_delta_r = EXCLUDED.mean_expected_delta_r, updated_at = now()"
                ),
                {
                    "fam": mechanism_family,
                    "a": alpha,
                    "b": beta,
                    "cost": mean_cost,
                    "dr": mean_dr,
                },
            )

    async def report_artifact_halted(
        self,
        artifact_id: str,
        reason: str,
        telemetry: dict[str, Any],
    ) -> None:
        """Record live drift halt in state_transition_log for the associated campaign."""
        async with self._session_factory() as session, session.begin():
            await session.execute(
                text(
                    "INSERT INTO state_transition_log "
                    "(campaign_id, from_state, to_state, "
                    "failure_taxonomy, evidence_hash, metadata) "
                    "VALUES (:cid, '10_ADMITTED_PRODUCTION', 'RETIRED_DRIFT_HALTED', "
                    "'LIVE_DRIFT_HALTED', :ehash, CAST(:meta AS jsonb)) "
                    "ON CONFLICT (campaign_id, evidence_hash) DO NOTHING"
                ),
                {
                    "cid": artifact_id,
                    "ehash": f"{artifact_id[:32]:0<64}",
                    "meta": json.dumps({"reason": reason, "telemetry": telemetry}),
                },
            )
