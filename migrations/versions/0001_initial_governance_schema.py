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


def upgrade() -> None:
    op.execute(
        """
        CREATE TYPE mechanism_family_enum AS ENUM (
            'FUNDING_CARRY', 'LIQUIDATION_CASCADE', 'CROSS_SECTIONAL_MOMENTUM',
            'VOLATILITY_RISK_PREMIUM', 'BASIS_CONVERGENCE', 'ORDERFLOW_IMBALANCE',
            'REGIME_ROTATION'
        );
        CREATE TYPE campaign_state_enum AS ENUM (
            '01_INTELLIGENCE_DRAFT', '02_HYPOTHESIS_FORMULATED', '03_FEASIBILITY_PASSED',
            '04_CAMPAIGN_DESIGNED', '05_PIT_DATA_LOCKED', '06_MANIFEST_COMPILED',
            '07_SIMULATION_COMPLETED', '08_STAT_VALIDATION_PASSED', '09_ECON_QUALIFICATION_PASSED',
            '10_ADMITTED_SHADOW', '10_ADMITTED_PRODUCTION',
            'REJECTED_FEASIBILITY', 'REJECTED_DATA_INADMISSIBLE', 'REJECTED_INSOLVENCY',
            'REJECTED_STATISTICAL_NOISE', 'REJECTED_ECON_HURDLE',
            'INCONCLUSIVE_POWER_DEFICIT', 'RETIRED_DRIFT_HALTED'
        );
        CREATE TYPE failure_taxonomy_enum AS ENUM (
            'NONE', 'COST_FRICTION_EXCEEDED', 'CAPITAL_INFEASIBLE', 'DATA_PIT_CONTAMINATION',
            'INSOLVENCY_LIQUIDATION', 'LOW_DEFLATED_SHARPE', 'REGIME_INSTABILITY_HIGH_PBO',
            'BOOTSTRAP_NULL_NOT_REJECTED', 'EXECUTION_FRAGILITY', 'ECON_HURDLE_NOT_MET',
            'POWER_DEFICIT', 'LIVE_DRIFT_HALTED'
        );
        """
    )
    op.execute(
        """
        CREATE TABLE hypotheses (
            hypothesis_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            code VARCHAR(64) UNIQUE NOT NULL,
            mechanism_family mechanism_family_enum NOT NULL,
            economic_rationale TEXT NOT NULL,
            falsification_criterion TEXT NOT NULL,
            target_cadence VARCHAR(8) NOT NULL,
            evoi_priority_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            feature_signature JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE pit_dataset_snapshots (
            snapshot_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            dataset_merkle_root CHAR(64) UNIQUE NOT NULL,
            calibration_hash CHAR(64) NOT NULL,
            calibration_passed BOOLEAN NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE research_campaigns (
            campaign_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            hypothesis_id UUID NOT NULL REFERENCES hypotheses(hypothesis_id),
            snapshot_id UUID REFERENCES pit_dataset_snapshots(snapshot_id),
            current_state campaign_state_enum NOT NULL DEFAULT '01_INTELLIGENCE_DRAFT',
            failure_taxonomy failure_taxonomy_enum NOT NULL DEFAULT 'NONE',
            allocated_compute_budget_sec DOUBLE PRECISION NOT NULL DEFAULT 3600.0,
            consumed_compute_sec DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE statistical_validations (
            validation_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            campaign_id UUID NOT NULL REFERENCES research_campaigns(campaign_id),
            dsr DOUBLE PRECISION NOT NULL CHECK (dsr >= 0.95),
            pbo DOUBLE PRECISION NOT NULL CHECK (pbo <= 0.20),
            median_oos_sharpe DOUBLE PRECISION NOT NULL CHECK (median_oos_sharpe >= 0.80),
            bootstrap_pvalue DOUBLE PRECISION NOT NULL CHECK (bootstrap_pvalue < 0.01),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE economic_qualifications (
            qualification_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            campaign_id UUID NOT NULL REFERENCES research_campaigns(campaign_id),
            delta_r_brl_hedged DOUBLE PRECISION NOT NULL,
            required_risk_premium_period DOUBLE PRECISION NOT NULL,
            max_drawdown_oos DOUBLE PRECISION NOT NULL CHECK (max_drawdown_oos <= 0.10),
            CONSTRAINT chk_hurdle CHECK (delta_r_brl_hedged >= required_risk_premium_period),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE state_transition_log (
            log_id BIGSERIAL PRIMARY KEY,
            campaign_id UUID NOT NULL REFERENCES research_campaigns(campaign_id),
            from_state campaign_state_enum NOT NULL,
            to_state campaign_state_enum NOT NULL,
            failure_taxonomy failure_taxonomy_enum NOT NULL,
            evidence_hash CHAR(64) NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (campaign_id, evidence_hash)
        );

        CREATE TABLE mechanism_knowledge_priors (
            mechanism_family mechanism_family_enum PRIMARY KEY,
            alpha DOUBLE PRECISION NOT NULL DEFAULT 1.0,
            beta DOUBLE PRECISION NOT NULL DEFAULT 4.0,
            mean_compute_cost_sec DOUBLE PRECISION NOT NULL DEFAULT 60.0,
            mean_expected_delta_r DOUBLE PRECISION NOT NULL DEFAULT 0.067,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE OR REPLACE FUNCTION forbid_audit_mutation() RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION 'state_transition_log is append-only';
        END;
        $$ LANGUAGE plpgsql;

        CREATE TRIGGER trg_forbid_audit_mutation
            BEFORE UPDATE OR DELETE ON state_transition_log
            FOR EACH ROW EXECUTE FUNCTION forbid_audit_mutation();
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP TRIGGER IF EXISTS trg_forbid_audit_mutation ON state_transition_log;
        DROP FUNCTION IF EXISTS forbid_audit_mutation();
        DROP TABLE IF EXISTS mechanism_knowledge_priors;
        DROP TABLE IF EXISTS state_transition_log;
        DROP TABLE IF EXISTS economic_qualifications;
        DROP TABLE IF EXISTS statistical_validations;
        DROP TABLE IF EXISTS research_campaigns;
        DROP TABLE IF EXISTS pit_dataset_snapshots;
        DROP TABLE IF EXISTS hypotheses;
        DROP TYPE IF EXISTS failure_taxonomy_enum;
        DROP TYPE IF EXISTS campaign_state_enum;
        DROP TYPE IF EXISTS mechanism_family_enum;
        """
    )
