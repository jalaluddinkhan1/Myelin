"""
Procedural Memory Store — PostgreSQL.

Stores learned skills, action sequences, and their performance history.
Retrieval is state-conditioned: given current task context, return skills
whose preconditions most closely match, weighted by success rate.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from tenacity import retry, stop_after_attempt, wait_exponential

from myelin.core.config import PostgresConfig
from myelin.core.types import (
    CQLQuery,
    MemoryType,
    ProceduralMemory,
    SkillParameter,
    SkillPerformance,
)
from myelin.memory.base import MemoryStore

logger = structlog.get_logger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS procedural_memories (
    id              TEXT PRIMARY KEY,
    agent_id        TEXT NOT NULL,
    tier            TEXT NOT NULL DEFAULT 'private',
    skill_name      TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    preconditions   JSONB NOT NULL DEFAULT '[]',
    action_sequence JSONB NOT NULL DEFAULT '[]',
    parameters      JSONB NOT NULL DEFAULT '[]',
    performance     JSONB NOT NULL DEFAULT '{}',
    context_affinity JSONB NOT NULL DEFAULT '[]',
    source_episode_ids JSONB NOT NULL DEFAULT '[]',
    embedding       JSONB,
    tags            JSONB NOT NULL DEFAULT '[]',
    metadata        JSONB NOT NULL DEFAULT '{}',
    utility_score   REAL NOT NULL DEFAULT 0.5,
    confidence      REAL NOT NULL DEFAULT 1.0,
    source_trust    REAL NOT NULL DEFAULT 1.0,
    emotional_salience REAL NOT NULL DEFAULT 0.0,
    access_count    INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_accessed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS proc_agent_idx ON procedural_memories (agent_id);
CREATE INDEX IF NOT EXISTS proc_skill_idx ON procedural_memories (skill_name);
CREATE INDEX IF NOT EXISTS proc_success_idx ON procedural_memories ((performance->>'success_rate') DESC);
"""


class ProceduralStore(MemoryStore[ProceduralMemory]):
    memory_type = MemoryType.PROCEDURAL

    def __init__(self, config: PostgresConfig) -> None:
        self._config = config
        self._engine: AsyncEngine | None = None
        self._session_factory: sessionmaker | None = None  # type: ignore[type-arg]

    async def connect(self) -> None:
        self._engine = create_async_engine(
            self._config.dsn,
            pool_size=self._config.pool_size,
            max_overflow=self._config.max_overflow,
            pool_timeout=self._config.pool_timeout,
            echo=False,
        )
        self._session_factory = sessionmaker(
            self._engine, class_=AsyncSession, expire_on_commit=False
        )
        async with self._engine.begin() as conn:
            await conn.execute(text(_DDL))
        logger.info("procedural_store.connected")

    async def disconnect(self) -> None:
        if self._engine:
            await self._engine.dispose()
        logger.info("procedural_store.disconnected")

    async def health_check(self) -> bool:
        try:
            async with self._session() as session:
                await session.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, max=5))
    async def write(self, memory: ProceduralMemory) -> str:
        async with self._session() as session:
            await session.execute(
                text("""
                    INSERT INTO procedural_memories
                        (id, agent_id, tier, skill_name, description,
                         preconditions, action_sequence, parameters,
                         performance, context_affinity, source_episode_ids,
                         embedding, tags, metadata, utility_score, confidence,
                         source_trust, emotional_salience, access_count,
                         created_at, updated_at, last_accessed_at)
                    VALUES
                        (:id, :agent_id, :tier, :skill_name, :description,
                         :preconditions::jsonb, :action_sequence::jsonb, :parameters::jsonb,
                         :performance::jsonb, :context_affinity::jsonb, :source_ids::jsonb,
                         :embedding::jsonb, :tags::jsonb, :metadata::jsonb,
                         :utility_score, :confidence, :source_trust, :emotional_salience,
                         :access_count, :created_at, :updated_at, :last_accessed_at)
                    ON CONFLICT (id) DO UPDATE SET
                        skill_name = EXCLUDED.skill_name,
                        description = EXCLUDED.description,
                        preconditions = EXCLUDED.preconditions,
                        action_sequence = EXCLUDED.action_sequence,
                        parameters = EXCLUDED.parameters,
                        performance = EXCLUDED.performance,
                        context_affinity = EXCLUDED.context_affinity,
                        source_episode_ids = EXCLUDED.source_episode_ids,
                        embedding = EXCLUDED.embedding,
                        utility_score = EXCLUDED.utility_score,
                        confidence = EXCLUDED.confidence,
                        updated_at = EXCLUDED.updated_at,
                        last_accessed_at = EXCLUDED.last_accessed_at,
                        access_count = EXCLUDED.access_count
                """),
                {
                    "id": memory.id,
                    "agent_id": memory.agent_id,
                    "tier": memory.tier,
                    "skill_name": memory.skill_name,
                    "description": memory.description,
                    "preconditions": json.dumps(memory.preconditions),
                    "action_sequence": json.dumps(memory.action_sequence),
                    "parameters": json.dumps([p.model_dump() for p in memory.parameters]),
                    "performance": json.dumps(memory.performance.model_dump(mode="json")),
                    "context_affinity": json.dumps(memory.context_affinity),
                    "source_ids": json.dumps(memory.source_episode_ids),
                    "embedding": json.dumps(memory.embedding) if memory.embedding else None,
                    "tags": json.dumps(memory.tags),
                    "metadata": json.dumps(memory.metadata),
                    "utility_score": memory.utility_score,
                    "confidence": memory.confidence,
                    "source_trust": memory.source_trust,
                    "emotional_salience": memory.emotional_salience,
                    "access_count": memory.access_count,
                    "created_at": memory.created_at,
                    "updated_at": memory.updated_at,
                    "last_accessed_at": memory.last_accessed_at,
                },
            )
            await session.commit()
        logger.debug("procedural_store.written", memory_id=memory.id, skill=memory.skill_name)
        return memory.id

    async def read(self, memory_id: str) -> ProceduralMemory | None:
        async with self._session() as session:
            result = await session.execute(
                text("SELECT * FROM procedural_memories WHERE id = :id"),
                {"id": memory_id},
            )
            row = result.mappings().first()
        if not row:
            return None
        return self._row_to_memory(dict(row))

    async def update(self, memory: ProceduralMemory) -> None:
        await self.write(memory)

    async def delete(self, memory_id: str) -> None:
        async with self._session() as session:
            await session.execute(
                text("DELETE FROM procedural_memories WHERE id = :id"),
                {"id": memory_id},
            )
            await session.commit()
        logger.info("procedural_store.deleted", memory_id=memory_id)

    async def query(self, query: CQLQuery) -> list[ProceduralMemory]:
        conditions = ["1=1"]
        params: dict[str, Any] = {"limit": query.limit}

        if query.agent_id:
            conditions.append("agent_id = :agent_id")
            params["agent_id"] = query.agent_id

        where = " AND ".join(conditions)
        sql = f"""
            SELECT * FROM procedural_memories
            WHERE {where}
            ORDER BY (performance->>'success_rate')::real DESC, utility_score DESC
            LIMIT :limit
        """
        async with self._session() as session:
            result = await session.execute(text(sql), params)
            rows = result.mappings().all()

        return [self._row_to_memory(dict(r)) for r in rows]

    async def count(self, agent_id: str) -> int:
        async with self._session() as session:
            result = await session.execute(
                text("SELECT COUNT(*) FROM procedural_memories WHERE agent_id = :agent_id"),
                {"agent_id": agent_id},
            )
            return result.scalar() or 0

    async def find_by_skill_name(self, skill_name: str, agent_id: str) -> ProceduralMemory | None:
        async with self._session() as session:
            result = await session.execute(
                text("SELECT * FROM procedural_memories WHERE skill_name = :name AND agent_id = :agent_id LIMIT 1"),
                {"name": skill_name, "agent_id": agent_id},
            )
            row = result.mappings().first()
        if not row:
            return None
        return self._row_to_memory(dict(row))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _session(self) -> AsyncSession:
        if self._session_factory is None:
            raise RuntimeError("ProceduralStore not connected.")
        return self._session_factory()  # type: ignore[return-value]

    @staticmethod
    def _row_to_memory(row: dict[str, Any]) -> ProceduralMemory:
        def _j(v: Any) -> Any:
            return json.loads(v) if isinstance(v, str) else v

        parameters = [SkillParameter(**p) for p in _j(row["parameters"])]
        performance = SkillPerformance(**_j(row["performance"]))
        embedding_raw = _j(row.get("embedding"))

        return ProceduralMemory(
            id=row["id"],
            agent_id=row["agent_id"],
            tier=row["tier"],
            skill_name=row["skill_name"],
            description=row["description"],
            preconditions=_j(row["preconditions"]),
            action_sequence=_j(row["action_sequence"]),
            parameters=parameters,
            performance=performance,
            context_affinity=_j(row["context_affinity"]),
            source_episode_ids=_j(row["source_episode_ids"]),
            embedding=embedding_raw,
            tags=_j(row["tags"]),
            metadata=_j(row["metadata"]),
            utility_score=row["utility_score"],
            confidence=row["confidence"],
            source_trust=row["source_trust"],
            emotional_salience=row["emotional_salience"],
            access_count=row["access_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_accessed_at=row["last_accessed_at"],
        )
