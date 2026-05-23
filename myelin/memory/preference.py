"""
Preference / Emotional Memory Store — PostgreSQL.

Stores user preferences, emotional weightings, affinities, and aversions.
Powers personalization, alignment, and adaptive interaction.

Schema: preference_memories table
  - Subject + agent_id is the natural key (latest preference per subject wins)
  - Emotional weight feeds into the router's emotional_salience scoring
  - Preferences decay over time unless reinforced
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import structlog

from myelin.core.config import PostgresConfig
from myelin.core.types import (
    CQLQuery,
    MemoryType,
    PreferenceMemory,
    PreferenceSource,
    PreferenceValence,
)
from myelin.memory.base import MemoryStore

logger = structlog.get_logger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS preference_memories (
    id              TEXT PRIMARY KEY,
    agent_id        TEXT NOT NULL,
    subject         TEXT NOT NULL,
    preference_value TEXT NOT NULL,
    valence         TEXT NOT NULL DEFAULT 'positive',
    strength        FLOAT NOT NULL DEFAULT 0.5,
    emotional_weight FLOAT NOT NULL DEFAULT 0.5,
    arousal         FLOAT NOT NULL DEFAULT 0.0,
    source          TEXT NOT NULL DEFAULT 'observed',
    context_tags    JSONB NOT NULL DEFAULT '[]',
    decay_rate      FLOAT NOT NULL DEFAULT 0.01,
    last_reinforced_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    confidence      FLOAT NOT NULL DEFAULT 1.0,
    utility_score   FLOAT NOT NULL DEFAULT 0.5,
    surprise_score  FLOAT NOT NULL DEFAULT 0.0,
    emotional_salience FLOAT NOT NULL DEFAULT 0.5,
    source_trust    FLOAT NOT NULL DEFAULT 1.0,
    embedding       JSONB,
    tags            JSONB NOT NULL DEFAULT '[]',
    metadata        JSONB NOT NULL DEFAULT '{}',
    tier            TEXT NOT NULL DEFAULT 'private',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_accessed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    access_count    INT NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_pref_agent ON preference_memories(agent_id);
CREATE INDEX IF NOT EXISTS idx_pref_subject ON preference_memories(agent_id, subject);
CREATE INDEX IF NOT EXISTS idx_pref_valence ON preference_memories(agent_id, valence);
"""


class PreferenceStore(MemoryStore[PreferenceMemory]):
    """PostgreSQL-backed preference and emotional memory store."""

    def __init__(self, config: PostgresConfig) -> None:
        self._config = config
        self._pool: Any = None

    async def connect(self) -> None:
        import asyncpg
        self._pool = await asyncpg.create_pool(
            dsn=self._config.dsn,
            min_size=1,
            max_size=self._config.pool_size,
            command_timeout=30,
        )
        async with self._pool.acquire() as conn:
            await conn.execute(_DDL)
        logger.info("preference_store.connected")

    async def disconnect(self) -> None:
        if self._pool:
            await self._pool.close()
            logger.info("preference_store.disconnected")

    async def write(self, memory: PreferenceMemory) -> str:  # type: ignore[override]
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO preference_memories (
                    id, agent_id, subject, preference_value, valence, strength,
                    emotional_weight, arousal, source, context_tags, decay_rate,
                    last_reinforced_at, confidence, utility_score, surprise_score,
                    emotional_salience, source_trust, embedding, tags, metadata,
                    tier, created_at, updated_at, last_accessed_at, access_count
                ) VALUES (
                    $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,
                    $18,$19,$20,$21,$22,$23,$24,$25
                )
                ON CONFLICT (id) DO UPDATE SET
                    preference_value = EXCLUDED.preference_value,
                    valence          = EXCLUDED.valence,
                    strength         = EXCLUDED.strength,
                    emotional_weight = EXCLUDED.emotional_weight,
                    arousal          = EXCLUDED.arousal,
                    last_reinforced_at = EXCLUDED.last_reinforced_at,
                    updated_at       = EXCLUDED.updated_at,
                    access_count     = preference_memories.access_count + 1
                """,
                memory.id,
                memory.agent_id,
                memory.subject,
                memory.preference_value,
                memory.valence,
                memory.strength,
                memory.emotional_weight,
                memory.arousal,
                memory.source,
                json.dumps(memory.context_tags),
                memory.decay_rate,
                memory.last_reinforced_at,
                memory.confidence,
                memory.utility_score,
                memory.surprise_score,
                memory.emotional_salience,
                memory.source_trust,
                json.dumps(memory.embedding) if memory.embedding else None,
                json.dumps(memory.tags),
                json.dumps(memory.metadata),
                memory.tier,
                memory.created_at,
                memory.updated_at,
                memory.last_accessed_at,
                memory.access_count,
            )
        return memory.id

    async def read(self, memory_id: str) -> PreferenceMemory | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM preference_memories WHERE id = $1", memory_id
            )
        return self._row_to_model(row) if row else None

    async def update(self, memory: PreferenceMemory) -> None:  # type: ignore[override]
        await self.write(memory)

    async def delete(self, memory_id: str) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM preference_memories WHERE id = $1", memory_id
            )

    async def query(self, query: CQLQuery) -> list[PreferenceMemory]:  # type: ignore[override]
        conditions = ["agent_id = $1"]
        params: list[Any] = [query.agent_id]
        idx = 2

        if query.query_text:
            conditions.append(
                f"(subject ILIKE ${idx} OR preference_value ILIKE ${idx})"
            )
            params.append(f"%{query.query_text}%")
            idx += 1

        where = " AND ".join(conditions)
        sql = f"""
            SELECT * FROM preference_memories
            WHERE {where}
            ORDER BY strength DESC, last_reinforced_at DESC
            LIMIT ${idx}
        """
        params.append(query.limit)

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *params)

        return [m for row in rows if (m := self._row_to_model(row)) is not None]

    async def count(self, agent_id: str) -> int:
        async with self._pool.acquire() as conn:
            return await conn.fetchval(
                "SELECT COUNT(*) FROM preference_memories WHERE agent_id = $1",
                agent_id,
            )

    async def health_check(self) -> bool:
        try:
            async with self._pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception:
            return False

    async def find_by_subject(
        self, subject: str, agent_id: str
    ) -> list[PreferenceMemory]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM preference_memories
                WHERE agent_id = $1 AND subject ILIKE $2
                ORDER BY strength DESC
                """,
                agent_id,
                f"%{subject}%",
            )
        return [m for row in rows if (m := self._row_to_model(row)) is not None]

    async def get_strongest(
        self, agent_id: str, valence: str | None = None, limit: int = 10
    ) -> list[PreferenceMemory]:
        """Return the strongest preferences, optionally filtered by valence."""
        if valence:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT * FROM preference_memories
                    WHERE agent_id = $1 AND valence = $2
                    ORDER BY strength DESC, emotional_weight DESC
                    LIMIT $3
                    """,
                    agent_id, valence, limit,
                )
        else:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT * FROM preference_memories
                    WHERE agent_id = $1
                    ORDER BY strength DESC, emotional_weight DESC
                    LIMIT $2
                    """,
                    agent_id, limit,
                )
        return [m for row in rows if (m := self._row_to_model(row)) is not None]

    @staticmethod
    def _row_to_model(row: Any) -> PreferenceMemory | None:
        try:
            return PreferenceMemory(
                id=row["id"],
                agent_id=row["agent_id"],
                subject=row["subject"],
                preference_value=row["preference_value"],
                valence=PreferenceValence(row["valence"]),
                strength=row["strength"],
                emotional_weight=row["emotional_weight"],
                arousal=row["arousal"],
                source=PreferenceSource(row["source"]),
                context_tags=json.loads(row["context_tags"]),
                decay_rate=row["decay_rate"],
                last_reinforced_at=row["last_reinforced_at"],
                confidence=row["confidence"],
                utility_score=row["utility_score"],
                surprise_score=row["surprise_score"],
                emotional_salience=row["emotional_salience"],
                source_trust=row["source_trust"],
                embedding=json.loads(row["embedding"]) if row["embedding"] else None,
                tags=json.loads(row["tags"]),
                metadata=json.loads(row["metadata"]),
                tier=row["tier"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                last_accessed_at=row["last_accessed_at"],
                access_count=row["access_count"],
            )
        except Exception as e:
            logger.warning("preference_store.deserialize_failed", error=str(e))
            return None
