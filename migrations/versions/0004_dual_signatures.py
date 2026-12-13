"""Dual compiler/human signature storage for admitted strategies.

Revision ID: 0004_dual_signatures
Revises: 0003_gate_evidence
Create Date: 2026-12-12

PRODUCTION promotion (docs/14, docs/12) requires BOTH the compiler
signature issued at Stage 10 and the human ratification signature over
the same manifest digest.  0001 stored a single ssh_signature_blob that
ratify-prod overwrote with the human blob, destroying the compiler
proof.  This revision keeps both envelopes (and their signer identities)
side by side; ssh_signature_blob remains the compiler blob for back-compat.
"""

from __future__ import annotations

from alembic import op

revision = "0004_dual_signatures"
down_revision = "0003_gate_evidence"
branch_labels = None
depends_on = None


_UPGRADE_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE admitted_strategies ADD COLUMN IF NOT EXISTS compiler_signature_blob TEXT",
    "ALTER TABLE admitted_strategies ADD COLUMN IF NOT EXISTS compiler_signer_identity TEXT",
    "ALTER TABLE admitted_strategies ADD COLUMN IF NOT EXISTS human_signature_blob TEXT",
    "ALTER TABLE admitted_strategies ADD COLUMN IF NOT EXISTS human_signer_identity TEXT",
    """
    UPDATE admitted_strategies
    SET compiler_signature_blob = ssh_signature_blob
    WHERE compiler_signature_blob IS NULL AND deployment_stage <> 'PRODUCTION'
    """,
)


def upgrade() -> None:
    for statement in _UPGRADE_STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    for statement in (
        "ALTER TABLE admitted_strategies DROP COLUMN IF EXISTS human_signer_identity",
        "ALTER TABLE admitted_strategies DROP COLUMN IF EXISTS human_signature_blob",
        "ALTER TABLE admitted_strategies DROP COLUMN IF EXISTS compiler_signer_identity",
        "ALTER TABLE admitted_strategies DROP COLUMN IF EXISTS compiler_signature_blob",
    ):
        op.execute(statement)
