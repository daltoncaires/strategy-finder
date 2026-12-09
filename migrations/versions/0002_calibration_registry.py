"""Calibration registry for the Stage 05 gate.

Revision ID: 0002_calibration_registry
Revises: 0001_initial
Create Date: 2026-12-08
"""

from __future__ import annotations

from alembic import op

revision = "0002_calibration_registry"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


_UPGRADE_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE calibration_registry (
        calibration_hash CHAR(64) PRIMARY KEY,
        overall_passed BOOLEAN NOT NULL,
        report JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX idx_calibration_passed ON calibration_registry(overall_passed)",
)

_DOWNGRADE_STATEMENTS: tuple[str, ...] = (
    "DROP INDEX IF EXISTS idx_calibration_passed",
    "DROP TABLE IF EXISTS calibration_registry",
)


def upgrade() -> None:
    for statement in _UPGRADE_STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE_STATEMENTS:
        op.execute(statement)
