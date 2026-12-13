"""Gate evidence columns + integrity checks (docs/05 §§1-2 restoration).

Revision ID: 0003_gate_evidence
Revises: 0002_calibration_registry
Create Date: 2026-12-12

0001 shipped a reduced schema: the dedicated gate tables lacked the
docs/05 columns (selected variant, trial counts, unhedged leg, Tesouro
return) and none of the gate invariants were enforced in the database.
This revision adds the missing nullable evidence columns plus CHECK
constraints (NOT VALID, so pre-existing rows are grandfathered while new
rows are enforced) that only fire for rows claiming to have passed their gate,
and the campaign/hypothesis bounds from docs/05.  All statements are
additive; existing rows keep NULL evidence where Stage 08/09 did not
record it (no fabricated defaults).
"""

from __future__ import annotations

from alembic import op

revision = "0003_gate_evidence"
down_revision = "0002_calibration_registry"
branch_labels = None
depends_on = None


_UPGRADE_STATEMENTS: tuple[str, ...] = (
    # --- Stage 08 evidence (docs/05 statistical_validations) ---
    "ALTER TABLE statistical_validations ADD COLUMN selected_variant_index INTEGER",
    "ALTER TABLE statistical_validations ADD COLUMN k_effective_trials DOUBLE PRECISION",
    "ALTER TABLE statistical_validations ADD COLUMN k_historical_trials INTEGER",
    "ALTER TABLE statistical_validations ADD COLUMN is_oos_slope DOUBLE PRECISION",
    "ALTER TABLE statistical_validations ADD COLUMN perturbed_oos_sharpe DOUBLE PRECISION",
    "ALTER TABLE statistical_validations ADD COLUMN skewness DOUBLE PRECISION",
    "ALTER TABLE statistical_validations ADD COLUMN kurtosis DOUBLE PRECISION",
    """
    ALTER TABLE statistical_validations ADD CONSTRAINT chk_gate_08_invariants
    CHECK (
        NOT passed_gate_08 OR (
            dsr >= 0.95 AND pbo <= 0.20
            AND median_oos_sharpe >= 0.80 AND bootstrap_pvalue < 0.01
        )
    ) NOT VALID""",
    # --- Stage 09 evidence (docs/05 economic_qualifications) ---
    "ALTER TABLE economic_qualifications ADD COLUMN delta_r_brl_unhedged DOUBLE PRECISION",
    "ALTER TABLE economic_qualifications ADD COLUMN tesouro_selic_net_brl_return DOUBLE PRECISION",
    "ALTER TABLE economic_qualifications ADD COLUMN artifact_brl_hedged_return DOUBLE PRECISION",
    "ALTER TABLE economic_qualifications ADD COLUMN artifact_brl_unhedged_return DOUBLE PRECISION",
    """
    ALTER TABLE economic_qualifications ADD CONSTRAINT chk_gate_09_invariants
    CHECK (
        NOT passed_gate_09
        OR delta_r_brl_hedged >= required_risk_premium_period
    ) NOT VALID""",
    # --- Campaign bounds (docs/05 research_campaigns) ---
    "ALTER TABLE research_campaigns ADD COLUMN variant_count_m INTEGER",
    "ALTER TABLE research_campaigns ADD COLUMN declarative_dag_yaml TEXT",
    "ALTER TABLE research_campaigns ADD COLUMN declarative_dag_sha256 CHAR(64)",
    """
    ALTER TABLE research_campaigns ADD CONSTRAINT chk_campaign_capital
    CHECK (initial_capital_brl >= 5000) NOT VALID""",
    """
    ALTER TABLE research_campaigns ADD CONSTRAINT chk_campaign_budget
    CHECK (allocated_compute_budget_sec > 0) NOT VALID""",
    """
    ALTER TABLE research_campaigns ADD CONSTRAINT chk_dag_integrity
    CHECK (
        (declarative_dag_yaml IS NULL) = (declarative_dag_sha256 IS NULL)
    ) NOT VALID""",
    "CREATE INDEX idx_campaigns_state ON research_campaigns(current_state)",
    "CREATE INDEX IF NOT EXISTS idx_campaigns_hypothesis ON research_campaigns(hypothesis_id)",
    # --- Hypothesis bounds (docs/05 hypotheses) ---
    """
    ALTER TABLE hypotheses ADD CONSTRAINT chk_hypothesis_holding
    CHECK (
        expected_holding_bars_min >= 1
        AND expected_holding_bars_max >= expected_holding_bars_min
    ) NOT VALID""",
    "CREATE INDEX IF NOT EXISTS idx_hypotheses_family ON hypotheses(mechanism_family)",
    "CREATE INDEX IF NOT EXISTS idx_hypotheses_evoi ON hypotheses(evoi_priority_score DESC)",
    # --- PiT snapshot provenance (docs/05 pit_dataset_snapshots) ---
    "ALTER TABLE pit_dataset_snapshots ADD COLUMN exchange TEXT",
    "ALTER TABLE pit_dataset_snapshots ADD COLUMN base_cadence TEXT",
    "ALTER TABLE pit_dataset_snapshots ADD COLUMN window_start_us BIGINT",
    "ALTER TABLE pit_dataset_snapshots ADD COLUMN window_end_us BIGINT",
    "ALTER TABLE pit_dataset_snapshots ADD COLUMN universe_count INTEGER",
    "ALTER TABLE pit_dataset_snapshots ADD COLUMN selic_benchmark_hash TEXT",
    # --- Priors bookkeeping ---
    """
    ALTER TABLE mechanism_knowledge_priors
    ADD COLUMN IF NOT EXISTS total_campaigns_run INTEGER NOT NULL DEFAULT 0
    """,
    # --- One admitted artifact row per campaign ---
    """
    ALTER TABLE admitted_strategies
    ADD COLUMN IF NOT EXISTS promoted_to_prod_at TIMESTAMPTZ
    """,
    """
    ALTER TABLE admitted_strategies
    ADD COLUMN IF NOT EXISTS retired_at TIMESTAMPTZ
    """,
    "ALTER TABLE admitted_strategies ADD COLUMN IF NOT EXISTS retirement_reason TEXT",
)


def upgrade() -> None:
    for statement in _UPGRADE_STATEMENTS:
        op.execute(statement)


_DOWNGRADE_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE admitted_strategies DROP COLUMN IF EXISTS retirement_reason",
    "ALTER TABLE admitted_strategies DROP COLUMN IF EXISTS retired_at",
    "ALTER TABLE admitted_strategies DROP COLUMN IF EXISTS promoted_to_prod_at",
    "ALTER TABLE mechanism_knowledge_priors DROP COLUMN IF EXISTS total_campaigns_run",
    "ALTER TABLE pit_dataset_snapshots DROP COLUMN IF EXISTS selic_benchmark_hash",
    "ALTER TABLE pit_dataset_snapshots DROP COLUMN IF EXISTS universe_count",
    "ALTER TABLE pit_dataset_snapshots DROP COLUMN IF EXISTS window_end_us",
    "ALTER TABLE pit_dataset_snapshots DROP COLUMN IF EXISTS window_start_us",
    "ALTER TABLE pit_dataset_snapshots DROP COLUMN IF EXISTS base_cadence",
    "ALTER TABLE pit_dataset_snapshots DROP COLUMN IF EXISTS exchange",
    "DROP INDEX IF EXISTS idx_hypotheses_evoi",
    "DROP INDEX IF EXISTS idx_hypotheses_family",
    "ALTER TABLE hypotheses DROP CONSTRAINT IF EXISTS chk_hypothesis_holding",
    "DROP INDEX IF EXISTS idx_campaigns_hypothesis",
    "DROP INDEX IF EXISTS idx_campaigns_state",
    "ALTER TABLE research_campaigns DROP CONSTRAINT IF EXISTS chk_dag_integrity",
    "ALTER TABLE research_campaigns DROP CONSTRAINT IF EXISTS chk_campaign_budget",
    "ALTER TABLE research_campaigns DROP CONSTRAINT IF EXISTS chk_campaign_capital",
    "ALTER TABLE research_campaigns DROP COLUMN IF EXISTS declarative_dag_sha256",
    "ALTER TABLE research_campaigns DROP COLUMN IF EXISTS declarative_dag_yaml",
    "ALTER TABLE research_campaigns DROP COLUMN IF EXISTS variant_count_m",
    "ALTER TABLE economic_qualifications DROP CONSTRAINT IF EXISTS chk_gate_09_invariants",
    "ALTER TABLE economic_qualifications DROP COLUMN IF EXISTS artifact_brl_unhedged_return",
    "ALTER TABLE economic_qualifications DROP COLUMN IF EXISTS artifact_brl_hedged_return",
    "ALTER TABLE economic_qualifications DROP COLUMN IF EXISTS tesouro_selic_net_brl_return",
    "ALTER TABLE economic_qualifications DROP COLUMN IF EXISTS delta_r_brl_unhedged",
    "ALTER TABLE statistical_validations DROP CONSTRAINT IF EXISTS chk_gate_08_invariants",
    "ALTER TABLE statistical_validations DROP COLUMN IF EXISTS kurtosis",
    "ALTER TABLE statistical_validations DROP COLUMN IF EXISTS skewness",
    "ALTER TABLE statistical_validations DROP COLUMN IF EXISTS perturbed_oos_sharpe",
    "ALTER TABLE statistical_validations DROP COLUMN IF EXISTS is_oos_slope",
    "ALTER TABLE statistical_validations DROP COLUMN IF EXISTS k_historical_trials",
    "ALTER TABLE statistical_validations DROP COLUMN IF EXISTS k_effective_trials",
    "ALTER TABLE statistical_validations DROP COLUMN IF EXISTS selected_variant_index",
)


def downgrade() -> None:
    for statement in _DOWNGRADE_STATEMENTS:
        op.execute(statement)
