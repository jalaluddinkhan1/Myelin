"""Initial Myelin schema — procedural, reflective memory, and router weights.

Revision ID: 0001
Revises:
Create Date: 2025-01-01 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Enable TimescaleDB (no-op if not available — standard PG still works)
    op.execute("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE")

    # Procedural memory
    op.execute("""
        CREATE TABLE IF NOT EXISTS procedural_memories (
            id                  TEXT        PRIMARY KEY,
            agent_id            TEXT        NOT NULL,
            tier                TEXT        NOT NULL DEFAULT 'private',
            skill_name          TEXT        NOT NULL,
            description         TEXT        NOT NULL DEFAULT '',
            preconditions       JSONB       NOT NULL DEFAULT '[]',
            action_sequence     JSONB       NOT NULL DEFAULT '[]',
            parameters          JSONB       NOT NULL DEFAULT '[]',
            performance         JSONB       NOT NULL DEFAULT '{}',
            context_affinity    JSONB       NOT NULL DEFAULT '[]',
            source_episode_ids  JSONB       NOT NULL DEFAULT '[]',
            embedding           JSONB,
            tags                JSONB       NOT NULL DEFAULT '[]',
            metadata            JSONB       NOT NULL DEFAULT '{}',
            utility_score       REAL        NOT NULL DEFAULT 0.5,
            confidence          REAL        NOT NULL DEFAULT 1.0,
            source_trust        REAL        NOT NULL DEFAULT 1.0,
            emotional_salience  REAL        NOT NULL DEFAULT 0.0,
            access_count        INTEGER     NOT NULL DEFAULT 0,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            last_accessed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS proc_agent_idx ON procedural_memories (agent_id)")
    op.execute("CREATE INDEX IF NOT EXISTS proc_skill_idx ON procedural_memories (skill_name)")

    # Reflective memory
    op.execute("""
        CREATE TABLE IF NOT EXISTS reflective_memories (
            id                  TEXT        PRIMARY KEY,
            agent_id            TEXT        NOT NULL,
            tier                TEXT        NOT NULL DEFAULT 'private',
            reflection_summary  TEXT        NOT NULL,
            capabilities        JSONB       NOT NULL DEFAULT '[]',
            known_biases        JSONB       NOT NULL DEFAULT '[]',
            error_attributions  JSONB       NOT NULL DEFAULT '[]',
            reflection_score    REAL        NOT NULL DEFAULT 0.0,
            goal_deviation      REAL        NOT NULL DEFAULT 0.0,
            strategy_deltas     JSONB       NOT NULL DEFAULT '[]',
            source_episode_ids  JSONB       NOT NULL DEFAULT '[]',
            embedding           JSONB,
            tags                JSONB       NOT NULL DEFAULT '[]',
            metadata            JSONB       NOT NULL DEFAULT '{}',
            utility_score       REAL        NOT NULL DEFAULT 0.5,
            confidence          REAL        NOT NULL DEFAULT 1.0,
            source_trust        REAL        NOT NULL DEFAULT 1.0,
            emotional_salience  REAL        NOT NULL DEFAULT 0.0,
            access_count        INTEGER     NOT NULL DEFAULT 0,
            surprise_score      REAL        NOT NULL DEFAULT 0.0,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            last_accessed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS reflective_agent_idx ON reflective_memories (agent_id)")
    op.execute("CREATE INDEX IF NOT EXISTS reflective_score_idx ON reflective_memories (reflection_score DESC)")

    # Router weights persistence
    op.execute("""
        CREATE TABLE IF NOT EXISTS router_weights (
            id          SERIAL      PRIMARY KEY,
            agent_id    TEXT        NOT NULL UNIQUE,
            alpha       REAL        NOT NULL DEFAULT 0.20,
            beta        REAL        NOT NULL DEFAULT 0.25,
            gamma       REAL        NOT NULL DEFAULT 0.10,
            delta       REAL        NOT NULL DEFAULT 0.15,
            epsilon     REAL        NOT NULL DEFAULT 0.15,
            zeta        REAL        NOT NULL DEFAULT 0.20,
            eta         REAL        NOT NULL DEFAULT 0.05,
            theta       REAL        NOT NULL DEFAULT 0.05,
            updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            version     INTEGER     NOT NULL DEFAULT 1
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS rw_agent_idx ON router_weights (agent_id)")

    # Interaction traces (for analytics + replay)
    op.execute("""
        CREATE TABLE IF NOT EXISTS interaction_traces (
            trace_id            TEXT        PRIMARY KEY,
            agent_id            TEXT        NOT NULL,
            session_id          TEXT        NOT NULL,
            input_text          TEXT        NOT NULL DEFAULT '',
            output_text         TEXT        NOT NULL DEFAULT '',
            outcome             TEXT        NOT NULL DEFAULT 'unknown',
            latency_ms          REAL        NOT NULL DEFAULT 0.0,
            tokens_used         INTEGER     NOT NULL DEFAULT 0,
            model_id            TEXT        NOT NULL DEFAULT '',
            goal_progress_delta REAL        NOT NULL DEFAULT 0.0,
            surprise_score      REAL        NOT NULL DEFAULT 0.0,
            error_message       TEXT,
            timestamp           TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS trace_agent_idx ON interaction_traces (agent_id)")
    op.execute("CREATE INDEX IF NOT EXISTS trace_session_idx ON interaction_traces (session_id)")
    op.execute("CREATE INDEX IF NOT EXISTS trace_ts_idx ON interaction_traces (timestamp DESC)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS interaction_traces")
    op.execute("DROP TABLE IF EXISTS router_weights")
    op.execute("DROP TABLE IF EXISTS reflective_memories")
    op.execute("DROP TABLE IF EXISTS procedural_memories")
