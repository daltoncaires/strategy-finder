"""Initial PostgreSQL 16+ governance schema.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-08
"""

from __future__ import annotations

from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


_UPGRADE_STATEMENTS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS pgcrypto",
    """
    CREATE TYPE mechanism_family_enum AS ENUM (
        'FUNDING_IMBALANCE', 'LIQUIDATION_CASCADE', 'CROSS_SECTIONAL_MOMENTUM',
        'VOLATILITY_REGIME_SHIFT', 'BASIS_CONVERGENCE', 'ORDERBOOK_IMBALANCE',
        'OPEN_INTEREST_DIVERGENCE'
    )
    """,
    """
    CREATE TYPE campaign_state_enum AS ENUM (
        '01_INTELLIGENCE_DRAFT', '02_HYPOTHESIS_FORMULATED', '03_FEASIBILITY_PASSED',
        '04_CAMPAIGN_DESIGNED', '05_PIT_DATA_LOCKED', '06_COMPILED_DAG',
        '07_SIMULATION_COMPLETED', '08_STATISTICALLY_VALIDATED', '09_ECONOMICALLY_QUALIFIED',
        '10_ADMITTED_SHADOW', '10_ADMITTED_PRODUCTION',
        'REJECTED_FEASIBILITY', 'REJECTED_DATA_INADMISSIBLE', 'REJECTED_INSOLVENCY',
        'REJECTED_STATISTICAL', 'REJECTED_ECONOMIC_HURDLE',
        'INCONCLUSIVE_POWER_DEFICIT', 'RETIRED_DRIFT_HALTED'
    )
    """,
    """
    CREATE TYPE failure_taxonomy_enum AS ENUM (
        'NONE', 'COST_FRICTION_EXCEEDED', 'INSUFFICIENT_CAPACITY', 'PIT_DATA_UNAVAILABLE',
        'MARGIN_LIQUIDATION', 'LOW_DEFLATED_SHARPE', 'HIGH_OVERFITTING_PBO',
        'REGIME_INSTABILITY', 'BOOTSTRAP_NULL_NOT_REJECTED', 'BELOW_SELIC_HURDLE',
        'DRAWDOWN_LIMIT_BREACHED', 'LIVE_SLIPPAGE_DRIFT', 'COMPUTE_BUDGET_EXCEEDED',
        'PARITY_VERIFICATION_FAILED', 'EXECUTION_FRAGILITY'
    )
    """,
    """
    CREATE TABLE hypotheses (
        hypothesis_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        code VARCHAR(64) UNIQUE NOT NULL,
        mechanism_family mechanism_family_enum NOT NULL,
        economic_rationale TEXT NOT NULL,
        falsification_criterion TEXT NOT NULL,
        target_cadence VARCHAR(8) NOT NULL,
        expected_holding_bars_min INTEGER NOT NULL DEFAULT 1,
        expected_holding_bars_max INTEGER NOT NULL DEFAULT 1,
        planned_variant_count_m INTEGER NOT NULL DEFAULT 1,
        parent_hypothesis_id UUID REFERENCES hypotheses(hypothesis_id),
        evoi_priority_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        feature_signature JSONB NOT NULL DEFAULT '[]'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE pit_dataset_snapshots (
        snapshot_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        dataset_merkle_root CHAR(64) UNIQUE NOT NULL,
        calibration_hash CHAR(64) NOT NULL,
        calibration_passed BOOLEAN NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE research_campaigns (
        campaign_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        hypothesis_id UUID NOT NULL REFERENCES hypotheses(hypothesis_id),
        snapshot_id UUID REFERENCES pit_dataset_snapshots(snapshot_id),
        current_state campaign_state_enum NOT NULL DEFAULT '02_HYPOTHESIS_FORMULATED',
        failure_taxonomy failure_taxonomy_enum NOT NULL DEFAULT 'NONE',
        initial_capital_brl NUMERIC(18, 2) NOT NULL DEFAULT 5000.00,
        allocated_compute_budget_sec DOUBLE PRECISION NOT NULL DEFAULT 3600.0,
        consumed_compute_sec DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE simulation_runs (
        sim_run_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        campaign_id UUID NOT NULL REFERENCES research_campaigns(campaign_id),
        variant_index INTEGER NOT NULL,
        variant_params JSONB NOT NULL DEFAULT '{}'::jsonb,
        total_trades INTEGER NOT NULL DEFAULT 0,
        gross_pnl_usdt DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        total_fees_usdt DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        net_funding_usdt DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        net_pnl_usdt DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        liquidation_occurred BOOLEAN NOT NULL DEFAULT FALSE,
        max_margin_utilization DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        sharpe_raw_is DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        returns_parquet_uri TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (campaign_id, variant_index)
    )
    """,
    """
    CREATE TABLE statistical_validations (
        validation_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        campaign_id UUID NOT NULL UNIQUE REFERENCES research_campaigns(campaign_id),
        dsr DOUBLE PRECISION NOT NULL,
        pbo DOUBLE PRECISION NOT NULL,
        median_oos_sharpe DOUBLE PRECISION NOT NULL,
        bootstrap_pvalue DOUBLE PRECISION NOT NULL,
        passed_gate_08 BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE economic_qualifications (
        qualification_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        campaign_id UUID NOT NULL UNIQUE REFERENCES research_campaigns(campaign_id),
        delta_r_brl_hedged DOUBLE PRECISION NOT NULL,
        required_risk_premium_period DOUBLE PRECISION NOT NULL,
        max_drawdown_oos DOUBLE PRECISION NOT NULL,
        passed_gate_09 BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE admitted_strategies (
        artifact_id VARCHAR(80) PRIMARY KEY,
        campaign_id UUID NOT NULL REFERENCES research_campaigns(campaign_id),
        manifest_yaml TEXT NOT NULL,
        manifest_sha256 CHAR(64) UNIQUE NOT NULL,
        ssh_signature_blob TEXT NOT NULL,
        deployment_stage VARCHAR(24) NOT NULL
            CHECK (deployment_stage IN ('SHADOW_INCUBATION', 'PRODUCTION', 'RETIRED')),
        allocated_capital_brl NUMERIC(18, 2) NOT NULL DEFAULT 0.0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE state_transition_log (
        log_id BIGSERIAL PRIMARY KEY,
        campaign_id UUID NOT NULL REFERENCES research_campaigns(campaign_id),
        from_state campaign_state_enum NOT NULL,
        to_state campaign_state_enum NOT NULL,
        actor VARCHAR(64) NOT NULL DEFAULT 'runner',
        failure_taxonomy failure_taxonomy_enum NOT NULL,
        evidence_hash CHAR(64) NOT NULL,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (campaign_id, evidence_hash)
    )
    """,
    """
    CREATE TABLE mechanism_knowledge_priors (
        mechanism_family mechanism_family_enum PRIMARY KEY,
        alpha DOUBLE PRECISION NOT NULL DEFAULT 1.0,
        beta DOUBLE PRECISION NOT NULL DEFAULT 4.0,
        mean_compute_cost_sec DOUBLE PRECISION NOT NULL DEFAULT 60.0,
        mean_expected_delta_r DOUBLE PRECISION NOT NULL DEFAULT 0.067,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE OR REPLACE FUNCTION forbid_audit_mutation() RETURNS trigger AS $$
    BEGIN
        RAISE EXCEPTION 'state_transition_log is append-only';
    END;
    $$ LANGUAGE plpgsql
    """,
    """
    CREATE TRIGGER trg_forbid_audit_mutation
        BEFORE UPDATE OR DELETE ON state_transition_log
        FOR EACH ROW EXECUTE FUNCTION forbid_audit_mutation()
    """,
)


_DOWNGRADE_STATEMENTS: tuple[str, ...] = (
    "DROP TRIGGER IF EXISTS trg_forbid_audit_mutation ON state_transition_log",
    "DROP FUNCTION IF EXISTS forbid_audit_mutation()",
    "DROP TABLE IF EXISTS mechanism_knowledge_priors",
    "DROP TABLE IF EXISTS state_transition_log",
    "DROP TABLE IF EXISTS admitted_strategies",
    "DROP TABLE IF EXISTS economic_qualifications",
    "DROP TABLE IF EXISTS statistical_validations",
    "DROP TABLE IF EXISTS simulation_runs",
    "DROP TABLE IF EXISTS research_campaigns",
    "DROP TABLE IF EXISTS pit_dataset_snapshots",
    "DROP TABLE IF EXISTS hypotheses",
    "DROP TYPE IF EXISTS failure_taxonomy_enum",
    "DROP TYPE IF EXISTS campaign_state_enum",
    "DROP TYPE IF EXISTS mechanism_family_enum",
)


def upgrade() -> None:
    for statement in _UPGRADE_STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE_STATEMENTS:
        op.execute(statement)
