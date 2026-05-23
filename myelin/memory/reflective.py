"""
Reflective Memory Store — PostgreSQL.

Stores the agent's self-model: capability estimates, known biases,
error attributions, and strategy deltas from past reflection cycles.
This is metacognition made persistent.
"""

from __future__ import annotations

import json
from typing import Any

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from myelin.core.config import PostgresConfig
from myelin.core.types import (
    BiasRecord,
    CapabilityEstimate,
    CQLQuery,
    ErrorAttribution,
    MemoryType,
    ReflectiveMemory,
)
from myelin.memory.base import MemoryStore

logger = structlog.get_logger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS reflective_memories (
    id                  TEXT PRIMARY KEY,
    agent_id            TEXT NOT NULL,
    tier                TEXT NOT NULL DEFAULT 'private',
    reflection_summary  TEXT NOT NULL,
    capabilities        JSONB NOT NULL DEFAULT '[]',
    known_biases        JSONB NOT NULL DEFAULT '[]',
    error_attributions  JSONB NOT NULL DEFAULT '[]',
    reflection_score    REAL NOT NULL DEFAULT 0.0,
    goal_deviation      REAL NOT NULL DEFAULT 0.0,
    strategy_deltas     JSONB NOT NULL DEFAULT '[]',
    source_episode_ids  JSONB NOT NULL DEFAULT '[]',
    embedding           JSONB,
    tags                JSONB NOT NULL DEFAULT '[]',
    metadata            JSONB NOT NULL DEFAULT '{}',
    utility_score       REAL NOT NULL DEFAULT 0.5,
    confidence          REAL NOT NULL DEFAULT 1.0,
    source_trust        REAL NOT NULL DEFAULT 1.0,
    emotional_salience  REAL NOT NULL DEFAULT 0.0,
    access_count        INTEGER NOT NULL DEFAULT 0,
    surprise_score      REAL NOT NULL DEFAULT 0.0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_accessed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS reflective_agent_idx ON reflective_memories (agent_id);
CREATE INDEX IF NOT EXISTS reflective_score_idx ON reflective_memories (reflection_score DESC);
"""


class ReflectiveStore(MemoryStore[ReflectiveMemory]):
    memory_type = MemoryType.REFLECTIVE

    def __init__(self, config: PostgresConfig) -> None:
        self._config = config
        self._engine: AsyncEngine | None = None
        self._session_factory: sessionmaker | None = None  # type: ignore[type-arg]

    async def connect(self) -> None:
        self._engine = create_async_engine(self._config.dsn, echo=False)
        self._session_factory = sessionmaker(
            self._engine, class_=AsyncSession, expire_on_commit=False
        )
        async with self._engine.begin() as conn:
            await conn.execute(text(_DDL))
        logger.info("reflective_store.connected")

    async def disconnect(self) -> None:
        if self._engine:
            await self._engine.dispose()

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

    async def write(self, memory: ReflectiveMemory) -> str:
        async with self._session() as session:
            await session.execute(
                text("""
                    INSERT INTO reflective_memories
                        (id, agent_id, tier, reflection_summary, capabilities,
                         known_biases, error_attributions, reflection_score,
                         goal_deviation, strategy_deltas, source_episode_ids,
                         embedding, tags, metadata, utility_score, confidence,
                         source_trust, emotional_salience, access_count, surprise_score,
                         created_at, updated_at, last_accessed_at)
                    VALUES
                        (:id, :agent_id, :tier, :summary, :capabilities::jsonb,
                         :biases::jsonb, :attributions::jsonb, :reflection_score,
                         :goal_deviation, :strategy_deltas::jsonb, :source_ids::jsonb,
                         :embedding::jsonb, :tags::jsonb, :metadata::jsonb,
                         :utility_score, :confidence, :source_trust, :emotional_salience,
                         :access_count, :surprise_score,
                         :created_at, :updated_at, :last_accessed_at)
                    ON CONFLICT (id) DO UPDATE SET
                        reflection_summary = EXCLUDED.reflection_summary,
                        capabilities = EXCLUDED.capabilities,
                        known_biases = EXCLUDED.known_biases,
                        error_attributions = EXCLUDED.error_attributions,
                        reflection_score = EXCLUDED.reflection_score,
                        goal_deviation = EXCLUDED.goal_deviation,
                        strategy_deltas = EXCLUDED.strategy_deltas,
                        updated_at = EXCLUDED.updated_at
                """),
                {
                    "id": memory.id,
                    "agent_id": memory.agent_id,
                    "tier": memory.tier,
                    "summary": memory.reflection_summary,
                    "capabilities": json.dumps([c.model_dump(mode="json") for c in memory.capabilities]),
                    "biases": json.dumps([b.model_dump() for b in memory.known_biases]),
                    "attributions": json.dumps([e.model_dump() for e in memory.error_attributions]),
                    "reflection_score": memory.reflection_score,
                    "goal_deviation": memory.goal_deviation,
                    "strategy_deltas": json.dumps(memory.strategy_deltas),
                    "source_ids": json.dumps(memory.source_episode_ids),
                    "embedding": json.dumps(memory.embedding) if memory.embedding else None,
                    "tags": json.dumps(memory.tags),
                    "metadata": json.dumps(memory.metadata),
                    "utility_score": memory.utility_score,
                    "confidence": memory.confidence,
                    "source_trust": memory.source_trust,
                    "emotional_salience": memory.emotional_salience,
                    "access_count": memory.access_count,
                    "surprise_score": memory.surprise_score,
                    "created_at": memory.created_at,
                    "updated_at": memory.updated_at,
                    "last_accessed_at": memory.last_accessed_at,
                },
            )
            await session.commit()
        logger.debug("reflective_store.written", memory_id=memory.id)
        return memory.id

    async def read(self, memory_id: str) -> ReflectiveMemory | None:
        async with self._session() as session:
            result = await session.execute(
                text("SELECT * FROM reflective_memories WHERE id = :id"),
                {"id": memory_id},
            )
            row = result.mappings().first()
        if not row:
            return None
        return self._row_to_memory(dict(row))

    async def update(self, memory: ReflectiveMemory) -> None:
        await self.write(memory)

    async def delete(self, memory_id: str) -> None:
        async with self._session() as session:
            await session.execute(
                text("DELETE FROM reflective_memories WHERE id = :id"), {"id": memory_id}
            )
            await session.commit()

    async def query(self, query: CQLQuery) -> list[ReflectiveMemory]:
        conditions = ["1=1"]
        params: dict[str, Any] = {"limit": query.limit}

        if query.agent_id:
            conditions.append("agent_id = :agent_id")
            params["agent_id"] = query.agent_id

        where = " AND ".join(conditions)
        sql = f"""
            SELECT * FROM reflective_memories
            WHERE {where}
            ORDER BY reflection_score DESC, created_at DESC
            LIMIT :limit
        """
        async with self._session() as session:
            result = await session.execute(text(sql), params)
            rows = result.mappings().all()
        return [self._row_to_memory(dict(r)) for r in rows]

    async def count(self, agent_id: str) -> int:
        async with self._session() as session:
            result = await session.execute(
                text("SELECT COUNT(*) FROM reflective_memories WHERE agent_id = :agent_id"),
                {"agent_id": agent_id},
            )
            return result.scalar() or 0

    async def get_latest_self_model(self, agent_id: str) -> ReflectiveMemory | None:
        """Return the most recent reflection for an agent — the current self-model."""
        async with self._session() as session:
            result = await session.execute(
                text("""
                    SELECT * FROM reflective_memories
                    WHERE agent_id = :agent_id
                    ORDER BY created_at DESC
                    LIMIT 1
                """),
                {"agent_id": agent_id},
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
            raise RuntimeError("ReflectiveStore not connected.")
        return self._session_factory()  # type: ignore[return-value]

    @staticmethod
    def _row_to_memory(row: dict[str, Any]) -> ReflectiveMemory:
        def _j(v: Any) -> Any:
            return json.loads(v) if isinstance(v, str) else (v or [])

        capabilities = [CapabilityEstimate(**c) for c in _j(row["capabilities"])]
        biases = [BiasRecord(**b) for b in _j(row["known_biases"])]
        attributions = [ErrorAttribution(**e) for e in _j(row["error_attributions"])]
        embedding_raw = _j(row.get("embedding"))

        return ReflectiveMemory(
            id=row["id"],
            agent_id=row["agent_id"],
            tier=row["tier"],
            reflection_summary=row["reflection_summary"],
            capabilities=capabilities,
            known_biases=biases,
            error_attributions=attributions,
            reflection_score=row["reflection_score"],
            goal_deviation=row["goal_deviation"],
            strategy_deltas=_j(row["strategy_deltas"]),
            source_episode_ids=_j(row["source_episode_ids"]),
            embedding=embedding_raw or None,
            tags=_j(row["tags"]),
            metadata=_j(row.get("metadata", "{}")),
            utility_score=row["utility_score"],
            confidence=row["confidence"],
            source_trust=row["source_trust"],
            emotional_salience=row["emotional_salience"],
            access_count=row["access_count"],
            surprise_score=row.get("surprise_score", 0.0),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_accessed_at=row["last_accessed_at"],
        )
