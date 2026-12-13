"""Async SQLAlchemy 2.0 PostgreSQL governance repository."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from strategy_finder.domain.state_machine import (
    TERMINAL_STATES,
    CampaignContext,
    CampaignState,
    StageOutcome,
    validate_transition,
)
from strategy_finder.domain.taxonomy import FAILURE_UPDATE_WEIGHTS, FailureTaxonomy


@dataclass(frozen=True)
class MechanismPriorRecord:
    """Beta-Binomial prior and cost estimates for one mechanism family."""

    mechanism_family: str
    alpha_successes: float
    beta_failures: float
    mean_compute_cost_sec: float
    mean_expected_delta_r: float


class PostgresGovernanceRepository:
    """Transactional governance repository (state, audit log and EVOI priors)."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def load_campaign(self, campaign_id: UUID) -> CampaignContext:
        query = text(
            """
            SELECT
                c.campaign_id,
                c.hypothesis_id,
                c.current_state,
                c.initial_capital_brl,
                c.allocated_compute_budget_sec,
                c.consumed_compute_sec,
                COALESCE(
                    (
                        SELECT l.evidence_hash
                        FROM state_transition_log l
                        WHERE l.campaign_id = c.campaign_id
                        ORDER BY l.log_id DESC
                        LIMIT 1
                    ),
                    repeat('0', 64)
                ) AS last_evidence_hash
            FROM research_campaigns c
            WHERE c.campaign_id = :cid
            """
        )
        async with self._session_factory() as session:
            row = (await session.execute(query, {"cid": campaign_id})).mappings().first()
            if row is None:
                raise KeyError(f"Campaign not found: {campaign_id}")
            return CampaignContext(
                campaign_id=row["campaign_id"],
                hypothesis_id=row["hypothesis_id"],
                current_state=CampaignState(row["current_state"]),
                last_evidence_hash=str(row["last_evidence_hash"]),
                initial_capital_brl=float(row["initial_capital_brl"]),
                allocated_compute_budget_sec=int(row["allocated_compute_budget_sec"]),
                consumed_compute_sec=float(row["consumed_compute_sec"]),
            )

    async def commit_stage(
        self,
        campaign_id: UUID,
        from_state: CampaignState,
        outcome: StageOutcome,
        actor: str,
    ) -> CampaignContext:
        """Atomically update campaign state and append to the immutable audit log."""
        validate_transition(from_state, outcome.next_state)
        async with self._session_factory() as session, session.begin():
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT campaign_id, hypothesis_id, current_state, "
                            "initial_capital_brl, "
                            "allocated_compute_budget_sec, consumed_compute_sec "
                            "FROM research_campaigns WHERE campaign_id = :cid FOR UPDATE"
                        ),
                        {"cid": campaign_id},
                    )
                )
                .mappings()
                .first()
            )
            if row is None:
                raise KeyError(f"Campaign not found: {campaign_id}")
            if row["current_state"] != from_state.value:
                raise RuntimeError(
                    f"Concurrent state mismatch: expected {from_state.value}, "
                    f"database {row['current_state']}"
                )

            new_consumed = float(row["consumed_compute_sec"]) + outcome.elapsed_compute_sec
            await session.execute(
                text(
                    "UPDATE research_campaigns SET current_state = :to_state, "
                    "failure_taxonomy = :tax, consumed_compute_sec = :consumed, "
                    "updated_at = now() WHERE campaign_id = :cid"
                ),
                {
                    "to_state": outcome.next_state.value,
                    "tax": outcome.failure_taxonomy,
                    "consumed": new_consumed,
                    "cid": campaign_id,
                },
            )
            inserted = await session.execute(
                text(
                    "INSERT INTO state_transition_log "
                    "(campaign_id, from_state, to_state, actor, failure_taxonomy, "
                    "evidence_hash, metadata) "
                    "VALUES (:cid, :from_s, :to_s, :actor, :tax, :ehash, CAST(:meta AS jsonb)) "
                    "ON CONFLICT (campaign_id, evidence_hash) DO NOTHING"
                ),
                {
                    "cid": campaign_id,
                    "from_s": from_state.value,
                    "to_s": outcome.next_state.value,
                    "actor": actor,
                    "tax": outcome.failure_taxonomy,
                    "ehash": outcome.evidence_hash,
                    "meta": json.dumps(outcome.evidence_payload, default=str),
                },
            )
            if int(cast(CursorResult[Any], inserted).rowcount or 0) == 0:
                # Same evidence_hash was already logged: replaying it must not
                # advance state without an audit row (docs/05 §2B atomicity).
                raise RuntimeError(
                    "Duplicate evidence_hash for campaign; transition rolled back "
                    f"(hash={outcome.evidence_hash})"
                )
            await self._persist_stage_artifacts(session, campaign_id, outcome)

        return CampaignContext(
            campaign_id=row["campaign_id"],
            hypothesis_id=row["hypothesis_id"],
            current_state=outcome.next_state,
            last_evidence_hash=outcome.evidence_hash,
            initial_capital_brl=float(row["initial_capital_brl"]),
            allocated_compute_budget_sec=int(row["allocated_compute_budget_sec"]),
            consumed_compute_sec=new_consumed,
        )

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
        """Compatibility wrapper for callers that pass explicit transition fields."""
        await self.commit_stage(
            campaign_id,
            from_state,
            StageOutcome(
                next_state=to_state,
                failure_taxonomy=FailureTaxonomy(failure_taxonomy),
                evidence_payload=metadata,
                elapsed_compute_sec=elapsed_compute_sec,
            ),
            actor="commit_transition",
        )

    async def _persist_stage_artifacts(
        self,
        session: AsyncSession,
        campaign_id: UUID,
        outcome: StageOutcome,
    ) -> None:
        """Persist Stage 07/08/09 evidence into their dedicated audit tables."""
        ev = outcome.evidence_payload
        state = outcome.next_state

        if state in (CampaignState.SIMULATION_COMPLETED, CampaignState.REJECTED_INSOLVENCY):
            variants = ev.get("variants") or [
                {
                    "variant_index": int(ev.get("best_variant_index", 0)),
                    "total_trades": int(ev.get("best_total_trades", 0)),
                    "gross_pnl_usdt": float(ev.get("best_gross_pnl_usdt", 0.0)),
                    "total_fees_usdt": float(ev.get("best_total_fees_usdt", 0.0)),
                    "net_funding_usdt": float(ev.get("best_net_funding_usdt", 0.0)),
                    "net_pnl_usdt": float(ev.get("best_net_pnl_usdt", 0.0)),
                    "liquidation_occurred": state == CampaignState.REJECTED_INSOLVENCY,
                    "max_margin_utilization": float(ev.get("max_margin_utilization", 0.0)),
                    "sharpe_raw_is": float(ev.get("best_sharpe_raw_is", 0.0)),
                    "returns_parquet_uri": str(ev.get("returns_parquet_uri", "")),
                }
            ]
            statement = text(
                "INSERT INTO simulation_runs (campaign_id, variant_index, total_trades, "
                "gross_pnl_usdt, total_fees_usdt, net_funding_usdt, net_pnl_usdt, "
                "liquidation_occurred, max_margin_utilization, sharpe_raw_is, "
                "returns_parquet_uri) VALUES (:cid, :v, :trades, :gross, :fees, :funding, "
                ":net, :liq, :util, :sharpe, :uri) "
                "ON CONFLICT (campaign_id, variant_index) DO UPDATE SET "
                "total_trades = EXCLUDED.total_trades, "
                "gross_pnl_usdt = EXCLUDED.gross_pnl_usdt, "
                "total_fees_usdt = EXCLUDED.total_fees_usdt, "
                "net_funding_usdt = EXCLUDED.net_funding_usdt, "
                "net_pnl_usdt = EXCLUDED.net_pnl_usdt, "
                "liquidation_occurred = EXCLUDED.liquidation_occurred, "
                "max_margin_utilization = EXCLUDED.max_margin_utilization, "
                "sharpe_raw_is = EXCLUDED.sharpe_raw_is, "
                "returns_parquet_uri = EXCLUDED.returns_parquet_uri"
            )
            for variant in variants:
                await session.execute(
                    statement,
                    {
                        "cid": campaign_id,
                        "v": int(variant.get("variant_index", 0)),
                        "trades": int(variant.get("total_trades", 0)),
                        "gross": float(variant.get("gross_pnl_usdt", 0.0)),
                        "fees": float(variant.get("total_fees_usdt", 0.0)),
                        "funding": float(variant.get("net_funding_usdt", 0.0)),
                        "net": float(variant.get("net_pnl_usdt", 0.0)),
                        "liq": bool(variant.get("liquidation_occurred", False)),
                        "util": float(variant.get("max_margin_utilization", 0.0)),
                        "sharpe": float(variant.get("sharpe_raw_is", 0.0)),
                        "uri": str(variant.get("returns_parquet_uri", "")),
                    },
                )

        if state in (
            CampaignState.STATISTICALLY_VALIDATED,
            CampaignState.REJECTED_STATISTICAL,
        ):
            await session.execute(
                text(
                    "INSERT INTO statistical_validations (campaign_id, dsr, pbo, "
                    "median_oos_sharpe, bootstrap_pvalue, passed_gate_08, "
                    "selected_variant_index, k_effective_trials, k_historical_trials, "
                    "is_oos_slope, perturbed_oos_sharpe) "
                    "VALUES (:cid, :dsr, :pbo, :med, :pval, :passed, :sel, :keff, "
                    ":khist, :slope, :pert) "
                    "ON CONFLICT (campaign_id) DO UPDATE SET dsr = EXCLUDED.dsr, "
                    "pbo = EXCLUDED.pbo, median_oos_sharpe = EXCLUDED.median_oos_sharpe, "
                    "bootstrap_pvalue = EXCLUDED.bootstrap_pvalue, "
                    "passed_gate_08 = EXCLUDED.passed_gate_08, "
                    "selected_variant_index = EXCLUDED.selected_variant_index, "
                    "k_effective_trials = EXCLUDED.k_effective_trials, "
                    "k_historical_trials = EXCLUDED.k_historical_trials, "
                    "is_oos_slope = EXCLUDED.is_oos_slope, "
                    "perturbed_oos_sharpe = EXCLUDED.perturbed_oos_sharpe"
                ),
                {
                    "cid": campaign_id,
                    # Stage 08 emits complete evidence for every verdict;
                    # missing keys stay NULL instead of fabricated 0.0/1.0.
                    "dsr": ev.get("dsr"),
                    "pbo": ev.get("pbo"),
                    "med": ev.get("median_oos_sharpe"),
                    "pval": ev.get("bootstrap_pvalue"),
                    "passed": state == CampaignState.STATISTICALLY_VALIDATED,
                    "sel": ev.get("selected_variant_index"),
                    "keff": ev.get("k_eff"),
                    "khist": ev.get("k_historical"),
                    "slope": ev.get("is_oos_slope"),
                    "pert": ev.get("perturbed_oos_sharpe"),
                },
            )

        if state in (
            CampaignState.ECONOMICALLY_QUALIFIED,
            CampaignState.REJECTED_ECONOMIC_HURDLE,
        ):
            await session.execute(
                text(
                    "INSERT INTO economic_qualifications (campaign_id, delta_r_brl_hedged, "
                    "delta_r_brl_unhedged, tesouro_selic_net_brl_return, "
                    "required_risk_premium_period, max_drawdown_oos, passed_gate_09) "
                    "VALUES (:cid, :delta, :delta_unh, :tesouro, :required, :dd, :passed) "
                    "ON CONFLICT (campaign_id) DO UPDATE SET "
                    "delta_r_brl_hedged = EXCLUDED.delta_r_brl_hedged, "
                    "delta_r_brl_unhedged = EXCLUDED.delta_r_brl_unhedged, "
                    "tesouro_selic_net_brl_return = EXCLUDED.tesouro_selic_net_brl_return, "
                    "required_risk_premium_period = EXCLUDED.required_risk_premium_period, "
                    "max_drawdown_oos = EXCLUDED.max_drawdown_oos, "
                    "passed_gate_09 = EXCLUDED.passed_gate_09"
                ),
                {
                    "cid": campaign_id,
                    "delta": float(ev.get("delta_r_brl_hedged", 0.0)),
                    "delta_unh": ev.get("delta_r_brl_unhedged"),
                    "tesouro": ev.get("tesouro_selic_net_brl"),
                    "required": float(ev.get("required_excess_period", 0.0)),
                    "dd": float(ev.get("max_drawdown_oos", 0.0)),
                    "passed": state == CampaignState.ECONOMICALLY_QUALIFIED,
                },
            )

        if state in (CampaignState.ADMITTED_SHADOW, CampaignState.ADMITTED_PRODUCTION):
            artifact_id = ev.get("artifact_id")
            manifest_yaml = ev.get("manifest_yaml")
            manifest_sha256 = ev.get("manifest_sha256")
            signature_blob = ev.get("signature_blob")
            if artifact_id and manifest_yaml and manifest_sha256 and signature_blob:
                deployment_stage = str(
                    ev.get("deployment_stage")
                    or (
                        "PRODUCTION"
                        if state == CampaignState.ADMITTED_PRODUCTION
                        else "SHADOW_INCUBATION"
                    )
                )
                await session.execute(
                    text(
                        "INSERT INTO admitted_strategies "
                        "(artifact_id, campaign_id, manifest_yaml, manifest_sha256, "
                        "ssh_signature_blob, compiler_signature_blob, "
                        "compiler_signer_identity, deployment_stage, allocated_capital_brl) "
                        "VALUES (:aid, :cid, :yaml, :sha, :sig, :sig, :ident, :stage, :capital) "
                        "ON CONFLICT (artifact_id) DO UPDATE SET "
                        "campaign_id = EXCLUDED.campaign_id, "
                        "manifest_yaml = EXCLUDED.manifest_yaml, "
                        "manifest_sha256 = EXCLUDED.manifest_sha256, "
                        "ssh_signature_blob = EXCLUDED.ssh_signature_blob, "
                        "compiler_signature_blob = EXCLUDED.compiler_signature_blob, "
                        "compiler_signer_identity = EXCLUDED.compiler_signer_identity, "
                        "deployment_stage = EXCLUDED.deployment_stage, "
                        "allocated_capital_brl = EXCLUDED.allocated_capital_brl"
                    ),
                    {
                        "aid": str(artifact_id),
                        "cid": campaign_id,
                        "yaml": str(manifest_yaml),
                        "sha": str(manifest_sha256),
                        "sig": str(signature_blob),
                        "ident": str(ev.get("signer_identity") or "strategy-finder-compiler@local"),
                        "stage": deployment_stage,
                        "capital": float(ev.get("allocated_capital_brl", 0.0)),
                    },
                )

        if state in (CampaignState.PIT_DATA_LOCKED, CampaignState.REJECTED_DATA_INADMISSIBLE):
            merkle_root = ev.get("dataset_merkle_root")
            calibration_hash = ev.get("calibration_hash")
            if merkle_root and calibration_hash:
                await session.execute(
                    text(
                        "INSERT INTO pit_dataset_snapshots "
                        "(dataset_merkle_root, calibration_hash, calibration_passed) "
                        "VALUES (:root, :calib, :passed) "
                        "ON CONFLICT (dataset_merkle_root) DO UPDATE SET "
                        "calibration_hash = EXCLUDED.calibration_hash, "
                        "calibration_passed = EXCLUDED.calibration_passed"
                    ),
                    {
                        "root": str(merkle_root),
                        "calib": str(calibration_hash),
                        "passed": state == CampaignState.PIT_DATA_LOCKED,
                    },
                )
                await session.execute(
                    text(
                        "UPDATE research_campaigns SET snapshot_id = ("
                        "SELECT snapshot_id FROM pit_dataset_snapshots "
                        "WHERE dataset_merkle_root = :root"
                        ") WHERE campaign_id = :cid"
                    ),
                    {"root": str(merkle_root), "cid": campaign_id},
                )

    async def update_evoi_from_campaign(
        self,
        campaign_id: UUID,
        terminal_state: CampaignState,
        failure_taxonomy: str,
    ) -> None:
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT h.mechanism_family::text AS family, c.consumed_compute_sec, "
                            "COALESCE(eq.delta_r_brl_hedged, 0.0) AS realized_delta_r "
                            "FROM research_campaigns c "
                            "JOIN hypotheses h ON c.hypothesis_id = h.hypothesis_id "
                            "LEFT JOIN economic_qualifications eq "
                            "ON c.campaign_id = eq.campaign_id "
                            "WHERE c.campaign_id = :cid"
                        ),
                        {"cid": campaign_id},
                    )
                )
                .mappings()
                .first()
            )
        if row is None:
            return
        await self.update_evoi_priors(
            mechanism_family=str(row["family"]),
            failure_taxonomy=failure_taxonomy,
            elapsed_compute_sec=max(1.0, float(row["consumed_compute_sec"])),
            realized_delta_r=float(row["realized_delta_r"]),
        )

    async def update_evoi_priors(
        self,
        mechanism_family: str,
        failure_taxonomy: str,
        elapsed_compute_sec: float,
        realized_delta_r: float | None = None,
    ) -> None:
        d_alpha, d_beta = FAILURE_UPDATE_WEIGHTS[FailureTaxonomy(failure_taxonomy)]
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
                alpha, beta, mean_cost, mean_dr = 1.0 + d_alpha, 4.0 + d_beta, 120.0, 0.075
            else:
                alpha = float(row[0]) + d_alpha
                beta = float(row[1]) + d_beta
                mean_cost = 0.85 * float(row[2]) + 0.15 * elapsed_compute_sec
                mean_dr = float(row[3])
                if realized_delta_r is not None:
                    mean_dr = 0.80 * mean_dr + 0.20 * realized_delta_r
                    if d_alpha >= 0.9:
                        mean_dr = max(mean_dr, 0.075)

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

    async def fetch_all_priors(self) -> dict[str, MechanismPriorRecord]:
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT mechanism_family::text, alpha, beta, mean_compute_cost_sec, "
                        "mean_expected_delta_r FROM mechanism_knowledge_priors"
                    )
                )
            ).fetchall()
        return {
            str(r[0]): MechanismPriorRecord(
                mechanism_family=str(r[0]),
                alpha_successes=float(r[1]),
                beta_failures=float(r[2]),
                mean_compute_cost_sec=float(r[3]),
                mean_expected_delta_r=float(r[4]),
            )
            for r in rows
        }

    async def fetch_existing_signatures(self) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT code, mechanism_family::text, target_cadence, feature_signature, "
                        "expected_holding_bars_min, expected_holding_bars_max "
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
                "expected_holding_bars_min": r[4],
                "expected_holding_bars_max": r[5],
                "holding_midpoint": (
                    0.5 * (int(r[4]) + int(r[5])) if r[4] is not None and r[5] is not None else None
                ),
            }
            for r in rows
        ]

    async def register_ranked_hypotheses(self, records: list[dict[str, Any]]) -> int:
        """Persist EVOI-ranked hypotheses, updating the priority score on conflict."""
        if not records:
            return 0
        stmt = text(
            "INSERT INTO hypotheses (code, mechanism_family, economic_rationale, "
            "falsification_criterion, target_cadence, expected_holding_bars_min, "
            "expected_holding_bars_max, planned_variant_count_m, evoi_priority_score, "
            "feature_signature, parent_hypothesis_id) VALUES (:code, :mechanism_family, "
            ":economic_rationale, "
            ":falsification_criterion, :target_cadence, :holding_min, :holding_max, "
            ":variant_count, :evoi_score, CAST(:features AS jsonb), CAST(:parent_id AS uuid)) "
            "ON CONFLICT (code) DO UPDATE SET "
            "evoi_priority_score = EXCLUDED.evoi_priority_score"
        )
        payload = [
            {
                "code": r["code"],
                "mechanism_family": r["mechanism_family"],
                "economic_rationale": r["economic_rationale"],
                "falsification_criterion": r["falsification_criterion"],
                "target_cadence": r["target_cadence"],
                "holding_min": int(r.get("expected_holding_bars_min", 1)),
                "holding_max": int(r.get("expected_holding_bars_max", 1)),
                "variant_count": int(r.get("planned_variant_count_m", 1)),
                "evoi_score": float(r["evoi_priority_score"]),
                "features": json.dumps(r.get("required_features", [])),
                "parent_id": r.get("parent_hypothesis_id"),
            }
            for r in records
        ]
        async with self._session_factory() as session, session.begin():
            await session.execute(stmt, payload)
        return len(payload)

    async def register_admitted_strategy(
        self,
        artifact_id: str,
        campaign_id: UUID,
        manifest_yaml: str,
        manifest_sha256: str,
        ssh_signature_blob: str,
        deployment_stage: str,
        allocated_capital_brl: float,
        compiler_signer_identity: str = "strategy-finder-compiler@local",
    ) -> None:
        """Persist or update an admitted artifact for the Trader Bot to load."""
        async with self._session_factory() as session, session.begin():
            await session.execute(
                text(
                    "INSERT INTO admitted_strategies "
                    "(artifact_id, campaign_id, manifest_yaml, manifest_sha256, "
                    "ssh_signature_blob, compiler_signature_blob, compiler_signer_identity, "
                    "deployment_stage, allocated_capital_brl) "
                    "VALUES (:aid, :cid, :yaml, :sha, :sig, :sig, :ident, :stage, :capital) "
                    "ON CONFLICT (artifact_id) DO UPDATE SET "
                    "campaign_id = EXCLUDED.campaign_id, "
                    "manifest_yaml = EXCLUDED.manifest_yaml, "
                    "manifest_sha256 = EXCLUDED.manifest_sha256, "
                    "ssh_signature_blob = EXCLUDED.ssh_signature_blob, "
                    "compiler_signature_blob = EXCLUDED.compiler_signature_blob, "
                    "compiler_signer_identity = EXCLUDED.compiler_signer_identity, "
                    "deployment_stage = EXCLUDED.deployment_stage, "
                    "allocated_capital_brl = EXCLUDED.allocated_capital_brl"
                ),
                {
                    "aid": artifact_id,
                    "cid": campaign_id,
                    "yaml": manifest_yaml,
                    "sha": manifest_sha256,
                    "sig": ssh_signature_blob,
                    "ident": compiler_signer_identity,
                    "stage": deployment_stage,
                    "capital": allocated_capital_brl,
                },
            )

    async def fetch_admitted_strategy(self, artifact_id: str) -> dict[str, Any] | None:
        """Return the admitted-strategy row (both signature envelopes) or None."""
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT artifact_id, campaign_id, manifest_yaml, manifest_sha256, "
                            "ssh_signature_blob, compiler_signature_blob, "
                            "compiler_signer_identity, human_signature_blob, "
                            "human_signer_identity, deployment_stage, allocated_capital_brl "
                            "FROM admitted_strategies WHERE artifact_id = :aid"
                        ),
                        {"aid": artifact_id},
                    )
                )
                .mappings()
                .first()
            )
        return dict(row) if row is not None else None

    async def ratify_admitted_strategy(
        self,
        artifact_id: str,
        human_signature_blob: str,
        human_signer_identity: str,
        allocated_capital_brl: float,
    ) -> None:
        """Record the human co-signature WITHOUT overwriting the compiler blob."""
        async with self._session_factory() as session, session.begin():
            await session.execute(
                text(
                    "UPDATE admitted_strategies SET deployment_stage = 'PRODUCTION', "
                    "human_signature_blob = :sig, human_signer_identity = :ident, "
                    "allocated_capital_brl = :capital, promoted_to_prod_at = now() "
                    "WHERE artifact_id = :aid"
                ),
                {
                    "aid": artifact_id,
                    "sig": human_signature_blob,
                    "ident": human_signer_identity,
                    "capital": allocated_capital_brl,
                },
            )

    async def report_artifact_halted(
        self,
        artifact_id: str,
        reason_code: str,
        diagnostics: dict[str, Any],
    ) -> None:
        """Record a live drift halt and retire the associated campaign.

        Uses the campaign's *actual* current state (never a hardcoded
        from_state), validates the transition through the state machine,
        hashes the full halt metadata (artifact, campaign, reason and
        telemetry), and guards the campaign UPDATE with the expected
        state so a stale halt cannot overwrite a newer state.  Signature
        matches the drift controller's GovernanceAlertPort kwargs.
        """
        async with self._session_factory() as session, session.begin():
            row = (
                (
                    await session.execute(
                        text(
                            "SELECT a.campaign_id, a.deployment_stage, c.current_state "
                            "FROM admitted_strategies a "
                            "JOIN research_campaigns c ON c.campaign_id = a.campaign_id "
                            "WHERE a.artifact_id = :aid"
                        ),
                        {"aid": artifact_id},
                    )
                )
                .mappings()
                .first()
            )
            if row is None:
                return
            campaign_id = row["campaign_id"]
            from_state = CampaignState(row["current_state"])
            if from_state == CampaignState.RETIRED_DRIFT_HALTED:
                return  # already retired; halt is idempotent
            validate_transition(from_state, CampaignState.RETIRED_DRIFT_HALTED)

            evidence = hashlib.sha256(
                json.dumps(
                    {
                        "artifact": artifact_id,
                        "campaign_id": str(campaign_id),
                        "from_state": from_state.value,
                        "reason": reason_code,
                        "telemetry": diagnostics,
                    },
                    sort_keys=True,
                    default=str,
                ).encode()
            ).hexdigest()

            await session.execute(
                text(
                    "UPDATE admitted_strategies SET deployment_stage = 'RETIRED', "
                    "retired_at = now(), retirement_reason = :reason "
                    "WHERE artifact_id = :aid"
                ),
                {"aid": artifact_id, "reason": reason_code},
            )
            updated = await session.execute(
                text(
                    "UPDATE research_campaigns SET current_state = 'RETIRED_DRIFT_HALTED', "
                    "failure_taxonomy = 'LIVE_SLIPPAGE_DRIFT', updated_at = now() "
                    "WHERE campaign_id = :cid AND current_state = :expected"
                ),
                {"cid": campaign_id, "expected": from_state.value},
            )
            if int(cast(CursorResult[Any], updated).rowcount or 0) == 0:
                raise RuntimeError(
                    f"Campaign {campaign_id} state changed concurrently "
                    f"(expected {from_state.value}); halt rolled back"
                )
            await session.execute(
                text(
                    "INSERT INTO state_transition_log "
                    "(campaign_id, from_state, to_state, actor, failure_taxonomy, "
                    "evidence_hash, metadata) "
                    "VALUES (:cid, :from_s, 'RETIRED_DRIFT_HALTED', "
                    "'live_guard', 'LIVE_SLIPPAGE_DRIFT', :ehash, CAST(:meta AS jsonb)) "
                    "ON CONFLICT (campaign_id, evidence_hash) DO NOTHING"
                ),
                {
                    "cid": campaign_id,
                    "from_s": from_state.value,
                    "ehash": evidence,
                    "meta": json.dumps(
                        {"reason": reason_code, "telemetry": diagnostics}, default=str
                    ),
                },
            )

    async def create_campaign(
        self,
        hypothesis_code: str,
        initial_capital_brl: float = 5000.0,
        allocated_compute_budget_sec: float = 3600.0,
    ) -> UUID:
        """Create a campaign pinned to an existing hypothesis code."""
        if initial_capital_brl < 5000.0:
            raise ValueError("initial_capital_brl must be >= 5000 (docs/05)")
        if allocated_compute_budget_sec <= 0:
            raise ValueError("allocated_compute_budget_sec must be > 0 (docs/05)")
        async with self._session_factory() as session, session.begin():
            hypothesis_id = (
                await session.execute(
                    text("SELECT hypothesis_id FROM hypotheses WHERE code = :code"),
                    {"code": hypothesis_code},
                )
            ).scalar_one_or_none()
            if hypothesis_id is None:
                raise KeyError(f"Hypothesis not found: {hypothesis_code}")
            created_id = (
                await session.execute(
                    text(
                        "INSERT INTO research_campaigns "
                        "(hypothesis_id, current_state, initial_capital_brl, "
                        "allocated_compute_budget_sec) "
                        "VALUES (:hid, '02_HYPOTHESIS_FORMULATED', :cap, :budget) "
                        "RETURNING campaign_id"
                    ),
                    {
                        "hid": hypothesis_id,
                        "cap": initial_capital_brl,
                        "budget": allocated_compute_budget_sec,
                    },
                )
            ).scalar_one()
            return UUID(str(created_id))

    async def register_calibration(
        self,
        calibration_hash: str,
        overall_passed: bool,
        report: dict[str, Any] | None = None,
    ) -> None:
        """Persist a Spike-and-Recovery calibration outcome for the Stage 05 gate."""
        async with self._session_factory() as session, session.begin():
            await session.execute(
                text(
                    "INSERT INTO calibration_registry "
                    "(calibration_hash, overall_passed, report) "
                    "VALUES (:h, :passed, CAST(:report AS jsonb)) "
                    "ON CONFLICT (calibration_hash) DO UPDATE SET "
                    "overall_passed = EXCLUDED.overall_passed, report = EXCLUDED.report"
                ),
                {
                    "h": calibration_hash,
                    "passed": overall_passed,
                    "report": json.dumps(report or {}, default=str),
                },
            )

    async def is_calibration_passed(self, calibration_hash: str) -> bool:
        """Fail closed: unknown calibration hashes are treated as not passed."""
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    text(
                        "SELECT overall_passed FROM calibration_registry "
                        "WHERE calibration_hash = :h"
                    ),
                    {"h": calibration_hash},
                )
            ).first()
        return bool(row[0]) if row is not None else False

    async def register_pit_snapshot(
        self,
        dataset_merkle_root: str,
        calibration_hash: str,
        calibration_passed: bool,
    ) -> UUID:
        """Upsert the PiT dataset lineage row and return its snapshot id."""
        async with self._session_factory() as session, session.begin():
            snapshot_id = (
                await session.execute(
                    text(
                        "INSERT INTO pit_dataset_snapshots "
                        "(dataset_merkle_root, calibration_hash, calibration_passed) "
                        "VALUES (:root, :calib, :passed) "
                        "ON CONFLICT (dataset_merkle_root) DO UPDATE SET "
                        "calibration_hash = EXCLUDED.calibration_hash, "
                        "calibration_passed = EXCLUDED.calibration_passed "
                        "RETURNING snapshot_id"
                    ),
                    {
                        "root": dataset_merkle_root,
                        "calib": calibration_hash,
                        "passed": calibration_passed,
                    },
                )
            ).scalar_one()
        return UUID(str(snapshot_id))

    async def campaign_report(
        self, campaign_id: UUID, *, include_manifest: bool = False
    ) -> dict[str, Any]:
        """Full audit report for one campaign (transitions + gate evidence)."""
        ctx = await self.load_campaign(campaign_id)
        async with self._session_factory() as session:
            transitions = (
                (
                    await session.execute(
                        text(
                            "SELECT from_state, to_state, actor, failure_taxonomy, "
                            "evidence_hash, metadata, created_at FROM state_transition_log "
                            "WHERE campaign_id = :cid ORDER BY log_id ASC"
                        ),
                        {"cid": campaign_id},
                    )
                )
                .mappings()
                .all()
            )
            validation = (
                (
                    await session.execute(
                        text("SELECT * FROM statistical_validations WHERE campaign_id = :cid"),
                        {"cid": campaign_id},
                    )
                )
                .mappings()
                .first()
            )
            qualification = (
                (
                    await session.execute(
                        text("SELECT * FROM economic_qualifications WHERE campaign_id = :cid"),
                        {"cid": campaign_id},
                    )
                )
                .mappings()
                .first()
            )
            # Boolean-selected constant column fragment; all values are bound parameters.
            admitted = (
                (
                    await session.execute(
                        text(
                            "SELECT artifact_id, manifest_sha256, deployment_stage, "
                            "allocated_capital_brl, compiler_signer_identity, "
                            "human_signer_identity, "
                            f"{'manifest_yaml, ' if include_manifest else ''}"  # nosec B608
                            "compiler_signature_blob IS NOT NULL AS has_compiler_signature, "
                            "human_signature_blob IS NOT NULL AS has_human_signature, "
                            "promoted_to_prod_at, retired_at "
                            "FROM admitted_strategies WHERE campaign_id = :cid"
                        ),
                        {"cid": campaign_id},
                    )
                )
                .mappings()
                .first()
            )
        return {
            "campaign_id": str(ctx.campaign_id),
            "hypothesis_id": str(ctx.hypothesis_id),
            "current_state": ctx.current_state.value,
            "initial_capital_brl": ctx.initial_capital_brl,
            "allocated_compute_budget_sec": ctx.allocated_compute_budget_sec,
            "consumed_compute_sec": ctx.consumed_compute_sec,
            "last_evidence_hash": ctx.last_evidence_hash,
            "transitions": [
                {
                    **{
                        k: row[k]
                        for k in (
                            "from_state",
                            "to_state",
                            "actor",
                            "failure_taxonomy",
                            "evidence_hash",
                        )
                    },
                    "metadata": row["metadata"],
                    "created_at": str(row["created_at"]),
                }
                for row in transitions
            ],
            "statistical_validation": dict(validation) if validation else None,
            "economic_qualification": dict(qualification) if qualification else None,
            "simulation_runs": await self.fetch_simulation_runs(campaign_id),
            "admitted": dict(admitted) if admitted else None,
        }

    async def sum_historical_trials(self, exclude_campaign_id: UUID) -> int:
        """Effective trials accumulated by *other* campaigns (docs/04 §A).

        Sums the CPCV-validated K_eff recorded at Gate 08 across the catalog,
        excluding the campaign being validated (its own trials are already
        counted via the current matrix's K_eff).
        """
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    text(
                        "SELECT COALESCE(SUM(k_effective_trials), 0) "
                        "FROM statistical_validations "
                        "WHERE campaign_id <> :cid AND k_effective_trials IS NOT NULL"
                    ),
                    {"cid": exclude_campaign_id},
                )
            ).scalar_one()
        return int(float(row))

    async def fetch_simulation_runs(self, campaign_id: UUID) -> list[dict[str, Any]]:
        """Return the per-variant simulation audit rows for Stage 08/09 derivation."""
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        text(
                            "SELECT variant_index, sharpe_raw_is, liquidation_occurred, "
                            "returns_parquet_uri FROM simulation_runs "
                            "WHERE campaign_id = :cid ORDER BY variant_index"
                        ),
                        {"cid": campaign_id},
                    )
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    async def list_runnable_campaigns(self, limit: int = 10) -> list[UUID]:
        """Campaigns still inside the autonomous pipeline (excluding SHADOW/terminal)."""
        excluded = [state.value for state in TERMINAL_STATES]
        # PRODUCTION is promoted only via ratify-prod and has no pipeline
        # executor; including it would crash-loop the queue worker.
        excluded.append(CampaignState.ADMITTED_SHADOW.value)
        excluded.append(CampaignState.ADMITTED_PRODUCTION.value)
        async with self._session_factory() as session:
            rows = (
                (
                    await session.execute(
                        text(
                            "SELECT campaign_id FROM research_campaigns "
                            "WHERE NOT (current_state::text = ANY(:excluded)) "
                            "ORDER BY created_at ASC LIMIT :limit"
                        ),
                        {"excluded": excluded, "limit": int(limit)},
                    )
                )
                .scalars()
                .all()
            )
        return list(rows)
