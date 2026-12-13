"""Live PostgreSQL integration test (opt-in via STRATEGY_FINDER_TEST_DB_URL).

Debian/Ubuntu setup::

    sudo apt-get install -y docker-compose   # provides `docker compose`
    sudo systemctl enable --now docker
    sudo usermod -aG docker $USER            # then re-login or `newgrp docker`
    docker compose up -d --wait postgres
    .venv/bin/python -m pytest tests/integration/test_postgres_repo_live.py

Or simply ``make test-integration`` (uses the project virtualenv and detects
``docker compose`` vs ``docker-compose``).  The database URL defaults to the
compose port::

    postgresql+asyncpg://postgres:postgres@localhost:55432/strategy_finder_test
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from strategy_finder.adapters.postgres_repo import PostgresGovernanceRepository
from strategy_finder.domain.state_machine import CampaignState, StageOutcome

DB_URL = os.environ.get("STRATEGY_FINDER_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="STRATEGY_FINDER_TEST_DB_URL is not configured")


def _upgrade_schema(url: str) -> None:
    from alembic import command
    from alembic.config import Config

    root = Path(__file__).resolve().parents[2]
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")


async def _seed_campaign(
    engine, state: CampaignState, mechanism_family: str = "FUNDING_IMBALANCE"
) -> UUID:
    code = f"TEST_{uuid4().hex[:16].upper()}"
    async with engine.begin() as conn:
        hypothesis_id = (
            await conn.execute(
                text(
                    "INSERT INTO hypotheses (code, mechanism_family, economic_rationale, "
                    "falsification_criterion, target_cadence) VALUES "
                    "(:code, :family, :rationale, :falsification, '5m') "
                    "RETURNING hypothesis_id"
                ),
                {
                    "code": code,
                    "family": mechanism_family,
                    "rationale": "Funding imbalances force leveraged carry to converge. " * 2,
                    "falsification": "Funding extremes must not predict net positive returns.",
                },
            )
        ).scalar_one()
        campaign_id = (
            await conn.execute(
                text(
                    "INSERT INTO research_campaigns (hypothesis_id, current_state) "
                    "VALUES (:hid, :state) RETURNING campaign_id"
                ),
                {"hid": hypothesis_id, "state": state.value},
            )
        ).scalar_one()
    return campaign_id


async def test_simulation_variants_and_shadow_admission_roundtrip() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine = create_async_engine(DB_URL, pool_pre_ping=True)
    repo = PostgresGovernanceRepository(async_sessionmaker(engine, expire_on_commit=False))
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.COMPILED_DAG)
        ctx = await repo.load_campaign(campaign_id)
        await repo.commit_stage(
            ctx.campaign_id,
            ctx.current_state,
            StageOutcome(
                next_state=CampaignState.SIMULATION_COMPLETED,
                evidence_payload={
                    "variants": [
                        {"variant_index": 0, "sharpe_raw_is": 0.4, "net_pnl_usdt": 10.0},
                        {"variant_index": 1, "sharpe_raw_is": 0.2, "net_pnl_usdt": 5.0},
                    ]
                },
            ),
            actor="integration-test",
        )
        async with engine.connect() as conn:
            indexes = (
                (
                    await conn.execute(
                        text(
                            "SELECT variant_index FROM simulation_runs "
                            "WHERE campaign_id = :cid ORDER BY variant_index"
                        ),
                        {"cid": campaign_id},
                    )
                )
                .scalars()
                .all()
            )
        assert indexes == [0, 1]

        campaign_id = await _seed_campaign(engine, CampaignState.ECONOMICALLY_QUALIFIED)
        ctx = await repo.load_campaign(campaign_id)
        await repo.commit_stage(
            ctx.campaign_id,
            ctx.current_state,
            StageOutcome(
                next_state=CampaignState.ADMITTED_SHADOW,
                evidence_payload={
                    "artifact_id": f"art_{uuid4().hex}",
                    "manifest_yaml": "schema_version: strategy_manifest.v1\n",
                    "manifest_sha256": uuid4().hex + uuid4().hex,
                    "signature_blob": "-----BEGIN SSH SIGNATURE-----",
                    "deployment_stage": "SHADOW_INCUBATION",
                },
            ),
            actor="integration-test",
        )
        async with engine.connect() as conn:
            stages = (
                (
                    await conn.execute(
                        text(
                            "SELECT deployment_stage FROM admitted_strategies "
                            "WHERE campaign_id = :cid"
                        ),
                        {"cid": campaign_id},
                    )
                )
                .scalars()
                .all()
            )
        assert stages == ["SHADOW_INCUBATION"]
    finally:
        await engine.dispose()


def _new_repo():
    assert DB_URL is not None
    engine = create_async_engine(DB_URL, pool_pre_ping=True)
    repo = PostgresGovernanceRepository(async_sessionmaker(engine, expire_on_commit=False))
    return engine, repo


async def _clear_prior(engine, family: str) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text("DELETE FROM mechanism_knowledge_priors WHERE mechanism_family = :f"),
            {"f": family},
        )


async def test_load_campaign_unknown_id_raises_keyerror() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        with pytest.raises(KeyError, match="Campaign not found"):
            await repo.load_campaign(uuid4())
    finally:
        await engine.dispose()


async def test_commit_stage_unknown_campaign_raises_keyerror() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        with pytest.raises(KeyError, match="Campaign not found"):
            await repo.commit_stage(
                uuid4(),
                CampaignState.INTELLIGENCE_DRAFT,
                StageOutcome(next_state=CampaignState.HYPOTHESIS_FORMULATED),
                actor="test",
            )
    finally:
        await engine.dispose()


async def test_commit_stage_concurrent_state_mismatch_raises() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.PIT_DATA_LOCKED)
        with pytest.raises(RuntimeError, match="Concurrent state mismatch"):
            await repo.commit_stage(
                campaign_id,
                CampaignState.CAMPAIGN_DESIGNED,
                StageOutcome(next_state=CampaignState.PIT_DATA_LOCKED),
                actor="test",
            )
    finally:
        await engine.dispose()


async def test_update_evoi_from_campaign_missing_campaign_is_noop() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        result = await repo.update_evoi_from_campaign(
            uuid4(), CampaignState.REJECTED_STATISTICAL, "LOW_DEFLATED_SHARPE"
        )
        assert result is None
    finally:
        await engine.dispose()


async def test_update_evoi_priors_seeds_defaults_when_absent() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    family = "VOLATILITY_REGIME_SHIFT"
    try:
        await _clear_prior(engine, family)
        await repo.update_evoi_priors(family, "NONE", 30.0)

        record = (await repo.fetch_all_priors())[family]
        assert record.alpha_successes == pytest.approx(2.0)
        assert record.beta_failures == pytest.approx(4.0)
        assert record.mean_compute_cost_sec == pytest.approx(120.0)
        assert record.mean_expected_delta_r == pytest.approx(0.075)
    finally:
        await engine.dispose()


async def test_update_evoi_priors_updates_existing_row() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    family = "VOLATILITY_REGIME_SHIFT"
    try:
        await _clear_prior(engine, family)
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO mechanism_knowledge_priors "
                    "(mechanism_family, alpha, beta, mean_compute_cost_sec, "
                    "mean_expected_delta_r) VALUES (:f, 2.0, 5.0, 100.0, 0.2)"
                ),
                {"f": family},
            )
        await repo.update_evoi_priors(family, "NONE", 50.0, realized_delta_r=0.01)

        record = (await repo.fetch_all_priors())[family]
        assert record.alpha_successes == pytest.approx(3.0)
        assert record.beta_failures == pytest.approx(5.0)
        assert record.mean_compute_cost_sec == pytest.approx(92.5)
        assert record.mean_expected_delta_r == pytest.approx(0.162)
    finally:
        await engine.dispose()


async def test_update_evoi_from_campaign_reads_hypothesis_family() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    family = "CROSS_SECTIONAL_MOMENTUM"
    try:
        await _clear_prior(engine, family)
        campaign_id = await _seed_campaign(
            engine, CampaignState.REJECTED_STATISTICAL, mechanism_family=family
        )
        await repo.update_evoi_from_campaign(
            campaign_id, CampaignState.REJECTED_STATISTICAL, "LOW_DEFLATED_SHARPE"
        )

        record = (await repo.fetch_all_priors())[family]
        assert record.alpha_successes == pytest.approx(1.0)
        assert record.beta_failures == pytest.approx(5.0)
    finally:
        await engine.dispose()


async def test_register_ranked_hypotheses_empty_returns_zero() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        assert await repo.register_ranked_hypotheses([]) == 0
    finally:
        await engine.dispose()


async def test_register_ranked_hypotheses_upserts_and_exposes_signature() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    code = f"RANK_{uuid4().hex[:12].upper()}"
    record = {
        "code": code,
        "mechanism_family": "BASIS_CONVERGENCE",
        "economic_rationale": "Perpetual basis converges into expiry. " * 2,
        "falsification_criterion": "Basis must not revert within the holding window.",
        "target_cadence": "1h",
        "expected_holding_bars_min": 2,
        "expected_holding_bars_max": 10,
        "planned_variant_count_m": 3,
        "evoi_priority_score": 1.5,
        "required_features": ["basis"],
    }
    try:
        assert await repo.register_ranked_hypotheses([record]) == 1
        signatures = await repo.fetch_existing_signatures()
        assert any(
            s["code"] == code and s["mechanism_family"] == "BASIS_CONVERGENCE" for s in signatures
        )

        record["evoi_priority_score"] = 9.0
        assert await repo.register_ranked_hypotheses([record]) == 1
        async with engine.connect() as conn:
            score = (
                await conn.execute(
                    text("SELECT evoi_priority_score FROM hypotheses WHERE code = :c"),
                    {"c": code},
                )
            ).scalar_one()
        assert float(score) == pytest.approx(9.0)
    finally:
        await engine.dispose()


async def test_commit_transition_wrapper_persists_outcome() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.INTELLIGENCE_DRAFT)
        await repo.commit_transition(
            campaign_id,
            CampaignState.INTELLIGENCE_DRAFT,
            CampaignState.HYPOTHESIS_FORMULATED,
            "NONE",
            "a" * 64,
            2.0,
            {"note": "wrapper"},
        )
        ctx = await repo.load_campaign(campaign_id)
        assert ctx.current_state == CampaignState.HYPOTHESIS_FORMULATED
        assert ctx.consumed_compute_sec == pytest.approx(2.0)
    finally:
        await engine.dispose()


async def test_commit_stage_persists_statistical_validation() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.SIMULATION_COMPLETED)
        ctx = await repo.load_campaign(campaign_id)
        await repo.commit_stage(
            ctx.campaign_id,
            ctx.current_state,
            StageOutcome(
                next_state=CampaignState.STATISTICALLY_VALIDATED,
                evidence_payload={
                    "dsr": 0.97,
                    "pbo": 0.1,
                    "median_oos_sharpe": 0.9,
                    "bootstrap_pvalue": 0.001,
                },
            ),
            actor="test",
        )
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    text(
                        "SELECT dsr, pbo, passed_gate_08 FROM statistical_validations "
                        "WHERE campaign_id = :c"
                    ),
                    {"c": campaign_id},
                )
            ).one()
        assert float(row[0]) == pytest.approx(0.97)
        assert float(row[1]) == pytest.approx(0.1)
        assert row[2] is True
    finally:
        await engine.dispose()


async def test_commit_stage_persists_economic_qualification() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.STATISTICALLY_VALIDATED)
        ctx = await repo.load_campaign(campaign_id)
        await repo.commit_stage(
            ctx.campaign_id,
            ctx.current_state,
            StageOutcome(
                next_state=CampaignState.ECONOMICALLY_QUALIFIED,
                evidence_payload={
                    "delta_r_brl_hedged": 0.2,
                    "required_excess_period": 0.1,
                    "max_drawdown_oos": 0.05,
                },
            ),
            actor="test",
        )
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    text(
                        "SELECT delta_r_brl_hedged, passed_gate_09 "
                        "FROM economic_qualifications WHERE campaign_id = :c"
                    ),
                    {"c": campaign_id},
                )
            ).one()
        assert float(row[0]) == pytest.approx(0.2)
        assert row[1] is True
    finally:
        await engine.dispose()


async def test_commit_stage_insolvency_uses_single_variant_fallback() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.COMPILED_DAG)
        ctx = await repo.load_campaign(campaign_id)
        await repo.commit_stage(
            ctx.campaign_id,
            ctx.current_state,
            StageOutcome(
                next_state=CampaignState.REJECTED_INSOLVENCY,
                evidence_payload={"max_margin_utilization": 0.99},
            ),
            actor="test",
        )
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    text(
                        "SELECT variant_index, liquidation_occurred FROM simulation_runs "
                        "WHERE campaign_id = :c"
                    ),
                    {"c": campaign_id},
                )
            ).one()
        assert row[0] == 0
        assert row[1] is True
    finally:
        await engine.dispose()


async def test_register_admitted_strategy_then_halt_retires_campaign() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    artifact_id = f"art_{uuid4().hex}"
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.ADMITTED_PRODUCTION)
        await repo.register_admitted_strategy(
            artifact_id=artifact_id,
            campaign_id=campaign_id,
            manifest_yaml="schema_version: strategy_manifest.v1\n",
            manifest_sha256=uuid4().hex + uuid4().hex,
            ssh_signature_blob="-----BEGIN SSH SIGNATURE-----",
            deployment_stage="PRODUCTION",
            allocated_capital_brl=1000.0,
        )
        await repo.report_artifact_halted(artifact_id, "slippage", {"drift_bps": 12})

        async with engine.connect() as conn:
            stage = (
                await conn.execute(
                    text("SELECT deployment_stage FROM admitted_strategies WHERE artifact_id = :a"),
                    {"a": artifact_id},
                )
            ).scalar_one()
            state, taxonomy = (
                await conn.execute(
                    text(
                        "SELECT current_state, failure_taxonomy FROM research_campaigns "
                        "WHERE campaign_id = :c"
                    ),
                    {"c": campaign_id},
                )
            ).one()
        assert stage == "RETIRED"
        assert state == "RETIRED_DRIFT_HALTED"
        assert taxonomy == "LIVE_SLIPPAGE_DRIFT"
    finally:
        await engine.dispose()


async def test_report_artifact_halted_unknown_artifact_is_noop() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        result = await repo.report_artifact_halted(f"art_missing_{uuid4().hex}", "drift", {})
        assert result is None
    finally:
        await engine.dispose()


async def test_create_campaign_requires_existing_hypothesis() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        with pytest.raises(KeyError, match="Hypothesis not found"):
            await repo.create_campaign("MISSING_HYPOTHESIS")
    finally:
        await engine.dispose()


async def test_create_campaign_pins_registered_hypothesis() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    code = f"CAMP_{uuid4().hex[:12].upper()}"
    try:
        await repo.register_ranked_hypotheses(
            [
                {
                    "code": code,
                    "mechanism_family": "FUNDING_IMBALANCE",
                    "economic_rationale": (
                        "Funding carry convergence for the campaign bootstrap test. " * 2
                    ),
                    "falsification_criterion": (
                        "Funding extremes must not predict positive net returns."
                    ),
                    "target_cadence": "1m",
                    "evoi_priority_score": 2.0,
                }
            ]
        )
        campaign_id = await repo.create_campaign(code, initial_capital_brl=7500.0)
        ctx = await repo.load_campaign(campaign_id)
        assert ctx.current_state == CampaignState.HYPOTHESIS_FORMULATED
        assert ctx.initial_capital_brl == pytest.approx(7500.0)
        async with engine.connect() as conn:
            pinned = (
                await conn.execute(
                    text(
                        "SELECT h.code FROM research_campaigns c "
                        "JOIN hypotheses h ON c.hypothesis_id = h.hypothesis_id "
                        "WHERE c.campaign_id = :cid"
                    ),
                    {"cid": campaign_id},
                )
            ).scalar_one()
        assert pinned == code
    finally:
        await engine.dispose()


async def test_calibration_registry_roundtrip() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    passed_hash = uuid4().hex + uuid4().hex
    failed_hash = uuid4().hex + uuid4().hex
    try:
        await repo.register_calibration(passed_hash, True, {"regimes": []})
        await repo.register_calibration(failed_hash, False, {"regimes": []})
        assert await repo.is_calibration_passed(passed_hash) is True
        assert await repo.is_calibration_passed(failed_hash) is False
        assert await repo.is_calibration_passed(uuid4().hex + uuid4().hex) is False
    finally:
        await engine.dispose()


async def test_pit_snapshot_persisted_when_data_locked() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    merkle_root = uuid4().hex + uuid4().hex
    calibration_hash = uuid4().hex + uuid4().hex
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.CAMPAIGN_DESIGNED)
        ctx = await repo.load_campaign(campaign_id)
        await repo.commit_stage(
            ctx.campaign_id,
            ctx.current_state,
            StageOutcome(
                next_state=CampaignState.PIT_DATA_LOCKED,
                evidence_payload={
                    "dataset_merkle_root": merkle_root,
                    "calibration_hash": calibration_hash,
                    "dataset_files": 2,
                },
            ),
            actor="test",
        )
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    text(
                        "SELECT calibration_hash, calibration_passed FROM pit_dataset_snapshots "
                        "WHERE dataset_merkle_root = :root"
                    ),
                    {"root": merkle_root},
                )
            ).one()
            linked = (
                await conn.execute(
                    text("SELECT snapshot_id FROM research_campaigns WHERE campaign_id = :cid"),
                    {"cid": campaign_id},
                )
            ).scalar_one()
        assert row[0] == calibration_hash
        assert row[1] is True
        assert linked is not None
    finally:
        await engine.dispose()


async def test_fetch_simulation_runs_and_list_runnable() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.COMPILED_DAG)
        ctx = await repo.load_campaign(campaign_id)
        await repo.commit_stage(
            ctx.campaign_id,
            ctx.current_state,
            StageOutcome(
                next_state=CampaignState.SIMULATION_COMPLETED,
                evidence_payload={
                    "variants": [
                        {"variant_index": 0, "sharpe_raw_is": 0.3, "liquidation_occurred": False},
                        {"variant_index": 1, "sharpe_raw_is": 0.1, "liquidation_occurred": True},
                    ]
                },
            ),
            actor="test",
        )
        runs = await repo.fetch_simulation_runs(campaign_id)
        assert [int(run["variant_index"]) for run in runs] == [0, 1]
        assert runs[1]["liquidation_occurred"] is True
        # The shared test database accumulates campaigns across runs; page past them.
        runnable = await repo.list_runnable_campaigns(limit=100_000)
        assert campaign_id in runnable
    finally:
        await engine.dispose()


async def test_commit_stage_rejects_duplicate_evidence_hash() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.COMPILED_DAG)
        ctx = await repo.load_campaign(campaign_id)
        outcome = StageOutcome(
            next_state=CampaignState.SIMULATION_COMPLETED,
            evidence_payload={
                "variants": [
                    {"variant_index": 0, "sharpe_raw_is": 0.3, "liquidation_occurred": False}
                ]
            },
        )
        await repo.commit_stage(ctx.campaign_id, ctx.current_state, outcome, actor="t")
        # Roll the campaign row back so the from_state matches again; the
        # audit-log insert must then conflict on (campaign_id, evidence_hash)
        # and the whole transition rolls back (docs/05 §2B atomicity).
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE research_campaigns SET current_state = '06_COMPILED_DAG' "
                    "WHERE campaign_id = :cid"
                ),
                {"cid": campaign_id},
            )
        with pytest.raises(RuntimeError, match="Duplicate evidence_hash"):
            await repo.commit_stage(ctx.campaign_id, ctx.current_state, outcome, actor="t")
        reloaded = await repo.load_campaign(campaign_id)
        assert reloaded.current_state == CampaignState.COMPILED_DAG
    finally:
        await engine.dispose()


async def test_register_fetch_and_ratify_admitted_strategy() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.ADMITTED_SHADOW)
        artifact_id = f"art_{uuid4().hex[:16]}"
        manifest_sha256 = f"{uuid4().hex}{uuid4().hex}"
        await repo.register_admitted_strategy(
            artifact_id=artifact_id,
            campaign_id=campaign_id,
            manifest_yaml="metadata:\n  artifact_id: x\n",
            manifest_sha256=manifest_sha256,
            ssh_signature_blob="compiler-blob",
            deployment_stage="SHADOW_INCUBATION",
            allocated_capital_brl=50_000.0,
        )
        row = await repo.fetch_admitted_strategy(artifact_id)
        assert row is not None
        assert row["manifest_sha256"] == manifest_sha256
        assert row["compiler_signature_blob"] == "compiler-blob"
        assert row["deployment_stage"] == "SHADOW_INCUBATION"
        assert await repo.fetch_admitted_strategy(f"art_missing_{uuid4().hex[:8]}") is None

        await repo.ratify_admitted_strategy(
            artifact_id=artifact_id,
            human_signature_blob="human-blob",
            human_signer_identity="human@example.com",
            allocated_capital_brl=50_000.0,
        )
        row = await repo.fetch_admitted_strategy(artifact_id)
        assert row is not None
        assert row["deployment_stage"] == "PRODUCTION"
        assert row["human_signature_blob"] == "human-blob"
        assert row["human_signer_identity"] == "human@example.com"
        # Ratification must not overwrite the compiler envelope.
        assert row["compiler_signature_blob"] == "compiler-blob"
    finally:
        await engine.dispose()


async def test_report_artifact_halted_retires_once() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        campaign_id = await _seed_campaign(engine, CampaignState.ADMITTED_SHADOW)
        artifact_id = f"art_{uuid4().hex[:16]}"
        await repo.register_admitted_strategy(
            artifact_id=artifact_id,
            campaign_id=campaign_id,
            manifest_yaml="metadata:\n  artifact_id: x\n",
            manifest_sha256=f"{uuid4().hex}{uuid4().hex}",
            ssh_signature_blob="compiler-blob",
            deployment_stage="SHADOW_INCUBATION",
            allocated_capital_brl=50_000.0,
        )
        await repo.report_artifact_halted(
            artifact_id=artifact_id,
            reason_code="LIVE_SLIPPAGE_DRIFT",
            diagnostics={"ewma": 4.2},
        )
        ctx = await repo.load_campaign(campaign_id)
        assert ctx.current_state == CampaignState.RETIRED_DRIFT_HALTED
        # Idempotent: a second halt report is a no-op, not an error.
        await repo.report_artifact_halted(
            artifact_id=artifact_id,
            reason_code="LIVE_SLIPPAGE_DRIFT",
            diagnostics={"ewma": 4.2},
        )
        ctx = await repo.load_campaign(campaign_id)
        assert ctx.current_state == CampaignState.RETIRED_DRIFT_HALTED
    finally:
        await engine.dispose()


async def test_create_campaign_validations_and_happy_path() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        with pytest.raises(ValueError, match=">= 5000"):
            await repo.create_campaign("ANY_CODE", initial_capital_brl=100.0)
        with pytest.raises(ValueError, match="budget"):
            await repo.create_campaign("ANY_CODE", allocated_compute_budget_sec=0.0)
        with pytest.raises(KeyError, match="not found"):
            await repo.create_campaign(f"MISSING_{uuid4().hex[:8].upper()}")

        code = f"CREATE_{uuid4().hex[:12].upper()}"
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO hypotheses (code, mechanism_family, economic_rationale, "
                    "falsification_criterion, target_cadence) VALUES "
                    "(:code, 'FUNDING_IMBALANCE', :rationale, :falsification, '5m')"
                ),
                {
                    "code": code,
                    "rationale": "Funding imbalances force leveraged carry to converge. " * 2,
                    "falsification": "Funding extremes must not predict net positive returns.",
                },
            )
        campaign_id = await repo.create_campaign(code, initial_capital_brl=10_000.0)
        ctx = await repo.load_campaign(campaign_id)
        assert ctx.current_state == CampaignState.HYPOTHESIS_FORMULATED
    finally:
        await engine.dispose()


async def test_register_pit_snapshot_upserts_by_merkle_root() -> None:
    assert DB_URL is not None
    await asyncio.to_thread(_upgrade_schema, DB_URL)
    engine, repo = _new_repo()
    try:
        root = uuid4().hex
        first = await repo.register_pit_snapshot(root, "c" * 64, False)
        second = await repo.register_pit_snapshot(root, "d" * 64, True)
        assert first == second
    finally:
        await engine.dispose()
