"""add preference_memories and meta_memories tables

Revision ID: 0002
Revises: 0001
Create Date: 2025-05-24
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # preference_memories
    # ------------------------------------------------------------------
    op.create_table(
        "preference_memories",
        sa.Column("id", sa.Text, primary_key=True),
        sa.Column("agent_id", sa.Text, nullable=False),
        sa.Column("subject", sa.Text, nullable=False),
        sa.Column("preference_value", sa.Text, nullable=False),
        sa.Column("valence", sa.Text, nullable=False, server_default="positive"),
        sa.Column("strength", sa.Float, nullable=False, server_default="0.5"),
        sa.Column("emotional_weight", sa.Float, nullable=False, server_default="0.5"),
        sa.Column("arousal", sa.Float, nullable=False, server_default="0.0"),
        sa.Column("source", sa.Text, nullable=False, server_default="observed"),
        sa.Column(
            "context_tags",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
        sa.Column("decay_rate", sa.Float, nullable=False, server_default="0.01"),
        sa.Column(
            "last_reinforced_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("confidence", sa.Float, nullable=False, server_default="1.0"),
        sa.Column("utility_score", sa.Float, nullable=False, server_default="0.5"),
        sa.Column("surprise_score", sa.Float, nullable=False, server_default="0.0"),
        sa.Column("emotional_salience", sa.Float, nullable=False, server_default="0.5"),
        sa.Column("source_trust", sa.Float, nullable=False, server_default="1.0"),
        sa.Column(
            "embedding",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "tags",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="{}",
        ),
        sa.Column("tier", sa.Text, nullable=False, server_default="private"),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "last_accessed_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("access_count", sa.Integer, nullable=False, server_default="0"),
    )
    op.create_index("idx_pref_agent", "preference_memories", ["agent_id"])
    op.create_index(
        "idx_pref_subject", "preference_memories", ["agent_id", "subject"]
    )
    op.create_index(
        "idx_pref_valence", "preference_memories", ["agent_id", "valence"]
    )

    # ------------------------------------------------------------------
    # meta_memories
    # ------------------------------------------------------------------
    op.create_table(
        "meta_memories",
        sa.Column("id", sa.Text, primary_key=True),
        sa.Column("agent_id", sa.Text, nullable=False),
        sa.Column("target_memory_id", sa.Text, nullable=False),
        sa.Column("target_memory_type", sa.Text, nullable=False),
        sa.Column("kind", sa.Text, nullable=False, server_default="confidence"),
        sa.Column("known_about", sa.Text, nullable=False, server_default=""),
        sa.Column("confidence_score", sa.Float, nullable=False, server_default="1.0"),
        sa.Column("reliability_score", sa.Float, nullable=False, server_default="1.0"),
        sa.Column("importance_score", sa.Float, nullable=False, server_default="0.5"),
        sa.Column("recallability_score", sa.Float, nullable=False, server_default="1.0"),
        sa.Column(
            "known_gaps",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
        sa.Column(
            "uncertainty_reasons",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
        sa.Column("last_verified_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("verification_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("confidence", sa.Float, nullable=False, server_default="1.0"),
        sa.Column("utility_score", sa.Float, nullable=False, server_default="0.5"),
        sa.Column("surprise_score", sa.Float, nullable=False, server_default="0.0"),
        sa.Column("emotional_salience", sa.Float, nullable=False, server_default="0.0"),
        sa.Column("source_trust", sa.Float, nullable=False, server_default="1.0"),
        sa.Column(
            "embedding",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "tags",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="{}",
        ),
        sa.Column("tier", sa.Text, nullable=False, server_default="private"),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "last_accessed_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("access_count", sa.Integer, nullable=False, server_default="0"),
    )
    op.create_index("idx_meta_agent", "meta_memories", ["agent_id"])
    op.create_index("idx_meta_target", "meta_memories", ["target_memory_id"])
    op.create_index("idx_meta_kind", "meta_memories", ["agent_id", "kind"])
    op.create_index("idx_meta_conf", "meta_memories", ["agent_id", "confidence_score"])


def downgrade() -> None:
    op.drop_table("meta_memories")
    op.drop_table("preference_memories")
