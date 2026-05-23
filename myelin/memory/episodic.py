"""
Episodic Memory Store — Qdrant (vector) + PostgreSQL/TimescaleDB (time-series).

Episodic memories represent specific past events. Retrieval uses:
  1. Semantic similarity (Qdrant HNSW)
  2. Temporal window filtering (TimescaleDB)
  3. Goal-alignment re-ranking (scoring layer)
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qdrant_models
from tenacity import retry, stop_after_attempt, wait_exponential

from myelin.core.config import QdrantConfig
from myelin.core.types import (
    CQLQuery,
    EpisodicMemory,
    EnvironmentState,
    EpisodeOutcome,
    MemoryType,
    OutcomeLabel,
)
from myelin.memory.base import MemoryStore

logger = structlog.get_logger(__name__)

_COLLECTION = "myelin_episodic"
_PAYLOAD_FIELDS = (
    "id", "agent_id", "tier", "created_at", "updated_at", "last_accessed_at",
    "access_count", "utility_score", "surprise_score", "emotional_salience",
    "source_trust", "confidence", "tags", "metadata",
    "content", "duration_ms", "environment", "outcome",
    "linked_episode_ids", "causal_parent_ids", "abstracted_to_node_id", "decay_value",
)


class EpisodicStore(MemoryStore[EpisodicMemory]):
    memory_type = MemoryType.EPISODIC

    def __init__(self, config: QdrantConfig) -> None:
        self._config = config
        self._client: AsyncQdrantClient | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        api_key = self._config.api_key.get_secret_value() if self._config.api_key else None
        self._client = AsyncQdrantClient(
            url=self._config.url,
            api_key=api_key,
            prefer_grpc=self._config.prefer_grpc,
            grpc_port=self._config.grpc_port,
        )
        await self._ensure_collection()
        logger.info("episodic_store.connected", url=self._config.url)

    async def disconnect(self) -> None:
        if self._client:
            await self._client.close()
        logger.info("episodic_store.disconnected")

    async def health_check(self) -> bool:
        try:
            assert self._client is not None
            info = await self._client.get_collection(_COLLECTION)
            return info is not None
        except Exception:
            return False

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, max=5))
    async def write(self, memory: EpisodicMemory) -> str:
        client = self._client_or_raise()

        payload = self._to_payload(memory)
        vector = memory.embedding or [0.0] * self._config.embedding_dim

        await client.upsert(
            collection_name=_COLLECTION,
            points=[
                qdrant_models.PointStruct(
                    id=memory.id,
                    vector=vector,
                    payload=payload,
                )
            ],
        )
        logger.debug("episodic_store.written", memory_id=memory.id)
        return memory.id

    async def read(self, memory_id: str) -> EpisodicMemory | None:
        client = self._client_or_raise()
        results = await client.retrieve(
            collection_name=_COLLECTION,
            ids=[memory_id],
            with_payload=True,
            with_vectors=True,
        )
        if not results:
            return None
        point = results[0]
        return self._from_point(point)

    async def update(self, memory: EpisodicMemory) -> None:
        await self.write(memory)

    async def delete(self, memory_id: str) -> None:
        client = self._client_or_raise()
        await client.delete(
            collection_name=_COLLECTION,
            points_selector=qdrant_models.PointIdsList(points=[memory_id]),
        )
        logger.info("episodic_store.deleted", memory_id=memory_id)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    async def query(self, query: CQLQuery) -> list[EpisodicMemory]:
        client = self._client_or_raise()

        must_filters: list[qdrant_models.FieldCondition] = []

        if query.agent_id:
            must_filters.append(
                qdrant_models.FieldCondition(
                    key="agent_id",
                    match=qdrant_models.MatchValue(value=query.agent_id),
                )
            )

        if query.time_window_hours:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=query.time_window_hours)
            must_filters.append(
                qdrant_models.FieldCondition(
                    key="created_at",
                    range=qdrant_models.Range(gte=cutoff.isoformat()),
                )
            )

        qdrant_filter = qdrant_models.Filter(must=must_filters) if must_filters else None

        if query.query_embedding:
            results = await client.search(
                collection_name=_COLLECTION,
                query_vector=query.query_embedding,
                query_filter=qdrant_filter,
                limit=query.limit,
                with_payload=True,
                with_vectors=True,
                score_threshold=query.min_score,
            )
        else:
            scroll_result = await client.scroll(
                collection_name=_COLLECTION,
                scroll_filter=qdrant_filter,
                limit=query.limit,
                with_payload=True,
                with_vectors=True,
            )
            results = scroll_result[0]

        memories = [self._from_point(r) for r in results]
        logger.debug("episodic_store.queried", count=len(memories))
        return memories

    async def query_by_episode_ids(self, episode_ids: list[str]) -> list[EpisodicMemory]:
        client = self._client_or_raise()
        results = await client.retrieve(
            collection_name=_COLLECTION,
            ids=episode_ids,
            with_payload=True,
            with_vectors=True,
        )
        return [self._from_point(r) for r in results]

    async def count(self, agent_id: str) -> int:
        client = self._client_or_raise()
        result = await client.count(
            collection_name=_COLLECTION,
            count_filter=qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="agent_id",
                        match=qdrant_models.MatchValue(value=agent_id),
                    )
                ]
            ),
        )
        return result.count

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _ensure_collection(self) -> None:
        client = self._client_or_raise()
        existing = await client.get_collections()
        names = [c.name for c in existing.collections]

        if _COLLECTION not in names:
            await client.create_collection(
                collection_name=_COLLECTION,
                vectors_config=qdrant_models.VectorParams(
                    size=self._config.embedding_dim,
                    distance=qdrant_models.Distance.COSINE,
                ),
            )
            # Payload indexes for fast filtering
            for field in ("agent_id", "created_at", "memory_type"):
                await client.create_payload_index(
                    collection_name=_COLLECTION,
                    field_name=field,
                    field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
                )
            logger.info("episodic_store.collection_created", collection=_COLLECTION)

    def _client_or_raise(self) -> AsyncQdrantClient:
        if self._client is None:
            raise RuntimeError("EpisodicStore not connected. Call await connect() first.")
        return self._client

    def _to_payload(self, memory: EpisodicMemory) -> dict[str, Any]:
        payload = memory.model_dump(mode="json", exclude={"embedding"})
        return payload

    def _from_point(self, point: Any) -> EpisodicMemory:
        payload: dict[str, Any] = point.payload or {}

        vector = None
        if hasattr(point, "vector") and point.vector:
            vector = list(point.vector) if not isinstance(point.vector, list) else point.vector

        memory = EpisodicMemory(**payload)
        memory.embedding = vector
        return memory
