"""
Meta-Memory Store — PostgreSQL.

Memory ABOUT memory. The system's awareness of its own knowledge state.

Tracks per-memory:
  - Confidence: how sure the system is this memory is correct
  - Reliability: how trustworthy the source was
  - Importance: how critical this memory is to the agent's goals
  - Recallability: how easily this memory can be retrieved
  - Known gaps: what the system knows it doesn't know

This enables true meta-cognition:
  "I know X but I'm only 60% confident."
  "I remember Y but that source was unreliable."
  "I don't know Z and I know I don't know it."

Schema: meta_memories table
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
    MetaMemory,
    MetaMemoryKind,
)
from myelin.memory.base import MemoryStore

logger = structlog.get_logger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS meta_memories (
    id                  TEXT PRIMARY KEY,
    agent_id            TEXT NOT NULL,
    target_memory_id    TEXT NOT NULL,
    target_memory_type  TEXT NOT NULL,
    kind                TEXT NOT NULL DEFAULT 'confidence',
    known_about         TEXT NOT NULL DEFAULT '',
    confidence_score    FLOAT NOT NULL DEFAULT 1.0,
    reliability_score   FLOAT NOT NULL DEFAULT 1.0,
    importance_score    FLOAT NOT NULL DEFAULT 0.5,
    recallability_score FLOAT NOT NULL DEFAULT 1.0,
    known_gaps          JSONB NOT NULL DEFAULT '[]',
    uncertainty_reasons JSONB NOT NULL DEFAULT '[]',
    last_verified_at    TIMESTAMPTZ,
    verification_count  INT NOT NULL DEFAULT 0,
    confidence          FLOAT NOT NULL DEFAULT 1.0,
    utility_score       FLOAT NOT NULL DEFAULT 0.5,
    surprise_score      FLOAT NOT NULL DEFAULT 0.0,
    emotional_salience  FLOAT NOT NULL DEFAULT 0.0,
    source_trust        FLOAT NOT NULL DEFAULT 1.0,
    embedding           JSONB,
    tags                JSONB NOT NULL DEFAULT '[]',
    metadata            JSONB NOT NULL DEFAULT '{}',
    tier                TEXT NOT NULL DEFAULT 'private',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_accessed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    access_count        INT NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_meta_agent   ON meta_memories(agent_id);
CREATE INDEX IF NOT EXISTS idx_meta_target  ON meta_memories(target_memory_id);
CREATE INDEX IF NOT EXISTS idx_meta_kind    ON meta_memories(agent_id, kind);
CREATE INDEX IF NOT EXISTS idx_meta_conf    ON meta_memories(agent_id, confidence_score);
"""


class MetaMemoryStore(MemoryStore[MetaMemory]):
    """PostgreSQL-backed meta-memory store."""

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
        logger.info("meta_store.connected")

    async def disconnect(self) -> None:
        if self._pool:
            await self._pool.close()
            logger.info("meta_store.disconnected")

    async def write(self, memory: MetaMemory) -> str:  # type: ignore[override]
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO meta_memories (
                    id, agent_id, target_memory_id, target_memory_type, kind,
                    known_about, confidence_score, reliability_score,
                    importance_score, recallability_score,
                    known_gaps, uncertainty_reasons,
                    last_verified_at, verification_count,
                    confidence, utility_score, surprise_score,
                    emotional_salience, source_trust,
                    embedding, tags, metadata, tier,
                    created_at, updated_at, last_accessed_at, access_count
                ) VALUES (
                    $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,
                    $15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,$26,$27
                )
                ON CONFLICT (id) DO UPDATE SET
                    confidence_score    = EXCLUDED.confidence_score,
                    reliability_score   = EXCLUDED.reliability_score,
                    importance_score    = EXCLUDED.importance_score,
                    recallability_score = EXCLUDED.recallability_score,
                    known_gaps          = EXCLUDED.known_gaps,
                    uncertainty_reasons = EXCLUDED.uncertainty_reasons,
                    last_verified_at    = EXCLUDED.last_verified_at,
                    verification_count  = EXCLUDED.verification_count,
                    updated_at          = EXCLUDED.updated_at,
                    access_count        = meta_memories.access_count + 1
                """,
                memory.id,
                memory.agent_id,
                memory.target_memory_id,
                str(memory.target_memory_type),
                str(memory.kind),
                memory.known_about,
                memory.confidence_score,
                memory.reliability_score,
                memory.importance_score,
                memory.recallability_score,
                json.dumps(memory.known_gaps),
                json.dumps(memory.uncertainty_reasons),
                memory.last_verified_at,
                memory.verification_count,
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

    async def read(self, memory_id: str) -> MetaMemory | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM meta_memories WHERE id = $1", memory_id
            )
        return self._row_to_model(row) if row else None

    async def update(self, memory: MetaMemory) -> None:  # type: ignore[override]
        await self.write(memory)

    async def delete(self, memory_id: str) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM meta_memories WHERE id = $1", memory_id
            )

    async def query(self, query: CQLQuery) -> list[MetaMemory]:  # type: ignore[override]
        conditions = ["agent_id = $1"]
        params: list[Any] = [query.agent_id]
        idx = 2

        if query.query_text:
            conditions.append(f"known_about ILIKE ${idx}")
            params.append(f"%{query.query_text}%")
            idx += 1

        where = " AND ".join(conditions)
        sql = f"""
            SELECT * FROM meta_memories
            WHERE {where}
            ORDER BY importance_score DESC, confidence_score ASC
            LIMIT ${idx}
        """
        params.append(query.limit)

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *params)

        return [m for row in rows if (m := self._row_to_model(row)) is not None]

    async def count(self, agent_id: str) -> int:
        async with self._pool.acquire() as conn:
            return await conn.fetchval(
                "SELECT COUNT(*) FROM meta_memories WHERE agent_id = $1", agent_id
            )

    async def health_check(self) -> bool:
        try:
            async with self._pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception:
            return False

    async def get_for_memory(
        self, target_memory_id: str, agent_id: str
    ) -> MetaMemory | None:
        """Retrieve the meta-record for a specific memory ID."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT * FROM meta_memories
                WHERE agent_id = $1 AND target_memory_id = $2
                ORDER BY created_at DESC LIMIT 1
                """,
                agent_id, target_memory_id,
            )
        return self._row_to_model(row) if row else None

    async def get_low_confidence(
        self, agent_id: str, threshold: float = 0.5, limit: int = 20
    ) -> list[MetaMemory]:
        """Return memories the system is least confident about."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM meta_memories
                WHERE agent_id = $1 AND confidence_score < $2
                ORDER BY confidence_score ASC, importance_score DESC
                LIMIT $3
                """,
                agent_id, threshold, limit,
            )
        return [m for row in rows if (m := self._row_to_model(row)) is not None]

    async def get_known_gaps(self, agent_id: str) -> list[MetaMemory]:
        """Return all known-unknown gap records for an agent."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM meta_memories
                WHERE agent_id = $1 AND kind = 'gap'
                ORDER BY importance_score DESC
                """,
                agent_id,
            )
        return [m for row in rows if (m := self._row_to_model(row)) is not None]

    async def upsert_confidence(
        self,
        agent_id: str,
        target_memory_id: str,
        target_memory_type: MemoryType,
        confidence: float,
        reliability: float = 1.0,
    ) -> str:
        """Convenience method — create or update the confidence record for a memory."""
        existing = await self.get_for_memory(target_memory_id, agent_id)
        if existing:
            existing.confidence_score = confidence
            existing.reliability_score = reliability
            existing.verification_count += 1
            existing.last_verified_at = datetime.now(timezone.utc)
            await self.write(existing)
            return existing.id
        else:
            meta = MetaMemory(
                agent_id=agent_id,
                target_memory_id=target_memory_id,
                target_memory_type=target_memory_type,
                kind=MetaMemoryKind.CONFIDENCE,
                confidence_score=confidence,
                reliability_score=reliability,
                verification_count=1,
                last_verified_at=datetime.now(timezone.utc),
            )
            return await self.write(meta)

    @staticmethod
    def _row_to_model(row: Any) -> MetaMemory | None:
        try:
            return MetaMemory(
                id=row["id"],
                agent_id=row["agent_id"],
                target_memory_id=row["target_memory_id"],
                target_memory_type=MemoryType(row["target_memory_type"]),
                kind=MetaMemoryKind(row["kind"]),
                known_about=row["known_about"],
                confidence_score=row["confidence_score"],
                reliability_score=row["reliability_score"],
                importance_score=row["importance_score"],
                recallability_score=row["recallability_score"],
                known_gaps=json.loads(row["known_gaps"]),
                uncertainty_reasons=json.loads(row["uncertainty_reasons"]),
                last_verified_at=row["last_verified_at"],
                verification_count=row["verification_count"],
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
            logger.warning("meta_store.deserialize_failed", error=str(e))
            return None
