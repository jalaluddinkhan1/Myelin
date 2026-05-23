"""
Hybrid Memory Fabric — unified async interface over all six memory stores.

This is the single entry point for all memory read/write operations.
It owns:
  - Store lifecycle (connect/disconnect)
  - Unified query fan-out across memory types
  - Embedding computation (lazy, batched)
  - Router integration (scoring + lifecycle decisions)
  - Post-write budget admission
"""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

import structlog

from myelin.core.budget import CognitiveBudget
from myelin.core.config import MyelinConfig
from myelin.core.types import (
    AnyMemory,
    CQLQuery,
    CQLResult,
    CausalMemory,
    EpisodicMemory,
    MemoryScore,
    MemoryType,
    MetaMemory,
    PreferenceMemory,
    ProceduralMemory,
    ReflectiveMemory,
    RetrievalStrategy,
    SemanticMemory,
    ShortTermMemory,
)
from myelin.core.validation import sanitize_memory, sanitize_query
from myelin.memory.base import MemoryStore
from myelin.telemetry.tracing import fabric_query_span, fabric_write_span
from myelin.memory.causal import CausalStore
from myelin.memory.episodic import EpisodicStore
from myelin.memory.meta import MetaMemoryStore
from myelin.memory.preference import PreferenceStore
from myelin.memory.procedural import ProceduralStore
from myelin.memory.reflective import ReflectiveStore
from myelin.memory.semantic import SemanticStore
from myelin.memory.short_term import ShortTermStore
from myelin.router.router import MemoryRouter

logger = structlog.get_logger(__name__)


class EmbeddingEngine:
    """
    Lazy-loaded embedding engine. Computes embeddings using sentence-transformers.
    Batches requests for efficiency. Falls back gracefully if model unavailable.
    """

    def __init__(self, model_name: str, device: str = "cpu", normalize: bool = True) -> None:
        self._model_name = model_name
        self._device = device
        self._normalize = normalize
        self._model: Any = None

    def _load(self) -> None:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self._model_name, device=self._device)
                logger.info("embedding_engine.loaded", model=self._model_name)
            except ImportError:
                logger.warning("embedding_engine.unavailable", reason="sentence_transformers not installed")

    async def encode(self, texts: list[str]) -> list[list[float]] | None:
        if not texts:
            return None
        self._load()
        if self._model is None:
            return None

        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self._model.encode(
                texts,
                normalize_embeddings=self._normalize,
                convert_to_numpy=True,
            ).tolist()
        )
        return embeddings

    async def encode_one(self, text: str) -> list[float] | None:
        results = await self.encode([text])
        return results[0] if results else None


class HybridMemoryFabric:
    """
    The unified cognitive memory fabric.

    Instantiate once per agent. Call connect() before use, disconnect() on shutdown.

    Example:
        fabric = HybridMemoryFabric.from_config(config)
        await fabric.connect()

        episode = EpisodicMemory(agent_id="agent_001", content="Task completed")
        await fabric.write(episode)

        results = await fabric.query(CQLQuery(query_text="previous task", agent_id="agent_001"))
    """

    def __init__(
        self,
        stores: dict[MemoryType, MemoryStore],  # type: ignore[type-arg]
        router: MemoryRouter,
        budget: CognitiveBudget,
        embedding_engine: EmbeddingEngine,
    ) -> None:
        self._stores = stores
        self._router = router
        self._budget = budget
        self._embedder = embedding_engine

    @property
    def router(self) -> MemoryRouter:
        return self._router

    @property
    def budget(self) -> CognitiveBudget:
        return self._budget

    @classmethod
    def from_config(cls, config: MyelinConfig) -> "HybridMemoryFabric":
        from myelin.router.persistence import RouterWeightStore
        budget = CognitiveBudget(config.budget)
        weight_store = RouterWeightStore(config.postgres)
        router = MemoryRouter(
            budget=budget,
            config=config.router,
            weight_store=weight_store,
            agent_id=config.agent_id,
        )
        embedder = EmbeddingEngine(
            model_name=config.embedding.model_name,
            device=config.embedding.device,
            normalize=config.embedding.normalize,
        )

        stores: dict[MemoryType, MemoryStore] = {  # type: ignore[type-arg]
            MemoryType.EPISODIC:    EpisodicStore(config.qdrant),
            MemoryType.SEMANTIC:    SemanticStore(config.neo4j),
            MemoryType.PROCEDURAL:  ProceduralStore(config.postgres),
            MemoryType.CAUSAL:      CausalStore(config.neo4j),
            MemoryType.REFLECTIVE:  ReflectiveStore(config.postgres),
            MemoryType.SHORT_TERM:  ShortTermStore(config.redis.url),
            MemoryType.PREFERENCE:  PreferenceStore(config.postgres),
            MemoryType.META:        MetaMemoryStore(config.postgres),
        }

        return cls(stores, router, budget, embedder)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        if hasattr(self._router, '_weight_store') and self._router._weight_store is not None:
            await self._router._weight_store.connect()
            await self._router.load_weights()
        await asyncio.gather(*[store.connect() for store in self._stores.values()])
        logger.info("fabric.connected", stores=list(self._stores.keys()))

    async def disconnect(self) -> None:
        if hasattr(self._router, '_weight_store') and self._router._weight_store is not None:
            await self._router._weight_store.disconnect()
        await asyncio.gather(*[store.disconnect() for store in self._stores.values()])
        logger.info("fabric.disconnected")

    async def health_check(self) -> dict[str, bool]:
        results = await asyncio.gather(
            *[store.health_check() for store in self._stores.values()],
            return_exceptions=True,
        )
        return {
            mem_type: bool(result) if not isinstance(result, Exception) else False
            for mem_type, result in zip(self._stores.keys(), results)
        }

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def write(self, memory: AnyMemory) -> str:
        """
        Persist a memory to the appropriate store.
        Automatically computes embedding if missing.
        Checks cognitive budget before admission.
        """
        sanitize_memory(memory)

        if not self._budget.can_admit_memory():
            logger.warning("fabric.write_rejected", reason="budget_exhausted", memory_id=memory.id)
            raise RuntimeError("Cognitive budget exhausted. Trigger eviction before writing.")

        async with fabric_write_span(str(memory.memory_type), memory.agent_id) as s:
            if memory.embedding is None:
                content_text = self._extract_text(memory)
                if content_text:
                    memory.embedding = await self._embedder.encode_one(content_text)

            store = self._store_for(memory.memory_type)
            memory_id = await store.write(memory)
            self._budget.admit_memory()
            s.set_attribute("myelin.memory_id", memory_id)

        logger.debug("fabric.written", memory_id=memory_id, type=memory.memory_type)
        return memory_id

    async def write_many(self, memories: list[AnyMemory]) -> list[str]:
        """Batch write with single embedding pass for efficiency."""
        texts = [self._extract_text(m) for m in memories if m.embedding is None]
        texts_non_empty = [t for t in texts if t]

        if texts_non_empty:
            embeddings = await self._embedder.encode(texts_non_empty)
            emb_iter = iter(embeddings or [])
            for memory in memories:
                if memory.embedding is None and self._extract_text(memory):
                    memory.embedding = next(emb_iter, None)

        ids = await asyncio.gather(*[self.write(m) for m in memories])
        return list(ids)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def read(self, memory_id: str, memory_type: MemoryType) -> AnyMemory | None:
        store = self._store_for(memory_type)
        memory = await store.read(memory_id)
        if memory:
            memory.touch()
            await store.update(memory)  # type: ignore[arg-type]
        return memory

    # ------------------------------------------------------------------
    # Query — the main retrieval interface
    # ------------------------------------------------------------------

    async def query(
        self,
        query: CQLQuery,
        goal_embedding: list[float] | None = None,
    ) -> list[CQLResult]:
        """
        Execute a CQL query across the requested memory types.

        If query.query_text is provided and no embedding, computes it first.
        Scores all results through the Memory Router.
        Returns results sorted by relevance score.
        """
        sanitize_query(query)

        async with fabric_query_span(
            query.query_text or "", query.agent_id, query.limit
        ) as qs:
            results = await self._query_internal(query, goal_embedding)
            qs.set_attribute("myelin.results_returned", len(results))
        return results

    async def _query_internal(
        self,
        query: CQLQuery,
        goal_embedding: list[float] | None = None,
    ) -> list[CQLResult]:
        if query.query_text and not query.query_embedding:
            emb = await self._embedder.encode_one(query.query_text)
            query = query.model_copy(update={"query_embedding": emb})

        target_types = query.memory_types or list(self._stores.keys())
        active_stores = {t: self._stores[t] for t in target_types if t in self._stores}

        raw_memories: list[AnyMemory] = []
        fetch_tasks = [store.query(query) for store in active_stores.values()]
        per_store_results = await asyncio.gather(*fetch_tasks, return_exceptions=True)

        for result in per_store_results:
            if isinstance(result, Exception):
                logger.warning("fabric.query_store_error", error=str(result))
                continue
            raw_memories.extend(result)  # type: ignore[arg-type]

        if not raw_memories:
            return []

        scores, _ = await self._router.route_batch(
            memories=raw_memories,
            query_embedding=query.query_embedding,
            goal_embedding=goal_embedding,
            top_k=query.limit,
        )

        score_map = {s.memory_id: s for s in scores}
        memory_map = {m.id: m for m in raw_memories}

        results: list[CQLResult] = []
        for score in scores:
            memory = memory_map.get(score.memory_id)
            if memory and score.total_score >= query.min_score:
                results.append(
                    CQLResult(
                        memory=memory,
                        score=score,
                        retrieval_strategy_used=self._infer_strategy(query),
                    )
                )

        logger.debug(
            "fabric.queried",
            query_text=query.query_text,
            total_fetched=len(raw_memories),
            returned=len(results),
        )
        return results

    # ------------------------------------------------------------------
    # Specialized queries
    # ------------------------------------------------------------------

    async def query_episodic(
        self,
        agent_id: str,
        query_text: str,
        limit: int = 10,
        time_window_hours: float | None = None,
    ) -> list[EpisodicMemory]:
        q = CQLQuery(
            memory_types=[MemoryType.EPISODIC],
            query_text=query_text,
            agent_id=agent_id,
            limit=limit,
            time_window_hours=time_window_hours,
        )
        results = await self.query(q)
        return [r.memory for r in results if isinstance(r.memory, EpisodicMemory)]

    async def query_semantic(
        self,
        agent_id: str,
        concept: str,
        limit: int = 10,
    ) -> list[SemanticMemory]:
        q = CQLQuery(
            memory_types=[MemoryType.SEMANTIC],
            query_text=concept,
            agent_id=agent_id,
            limit=limit,
        )
        results = await self.query(q)
        return [r.memory for r in results if isinstance(r.memory, SemanticMemory)]

    async def get_causal_path(
        self,
        from_event_id: str,
        to_event_id: str,
        max_hops: int = 5,
    ) -> list[list[CausalMemory]]:
        store = self._stores.get(MemoryType.CAUSAL)
        if not isinstance(store, CausalStore):
            return []
        return await store.trace_causal_path(from_event_id, to_event_id, max_hops)

    async def get_self_model(self, agent_id: str) -> ReflectiveMemory | None:
        store = self._stores.get(MemoryType.REFLECTIVE)
        if not isinstance(store, ReflectiveStore):
            return None
        return await store.get_latest_self_model(agent_id)

    async def find_skill(self, skill_name: str, agent_id: str) -> ProceduralMemory | None:
        store = self._stores.get(MemoryType.PROCEDURAL)
        if not isinstance(store, ProceduralStore):
            return None
        return await store.find_by_skill_name(skill_name, agent_id)

    async def get_short_term(
        self, agent_id: str, session_id: str | None = None, limit: int = 20
    ) -> list[ShortTermMemory]:
        q = CQLQuery(
            memory_types=[MemoryType.SHORT_TERM],
            agent_id=agent_id,
            session_id=session_id,
            limit=limit,
        )
        results = await self.query(q)
        return [r.memory for r in results if isinstance(r.memory, ShortTermMemory)]

    async def get_preferences(
        self, agent_id: str, subject: str | None = None, limit: int = 20
    ) -> list[PreferenceMemory]:
        store = self._stores.get(MemoryType.PREFERENCE)
        if isinstance(store, PreferenceStore):
            if subject:
                return await store.find_by_subject(subject, agent_id)
            return await store.get_strongest(agent_id, limit=limit)
        return []

    async def get_meta(
        self, agent_id: str, target_memory_id: str
    ) -> MetaMemory | None:
        store = self._stores.get(MemoryType.META)
        if isinstance(store, MetaMemoryStore):
            return await store.get_for_memory(target_memory_id, agent_id)
        return None

    async def get_known_gaps(self, agent_id: str) -> list[MetaMemory]:
        store = self._stores.get(MemoryType.META)
        if isinstance(store, MetaMemoryStore):
            return await store.get_known_gaps(agent_id)
        return []

    async def upsert_memory_confidence(
        self,
        agent_id: str,
        target_memory_id: str,
        target_memory_type: MemoryType,
        confidence: float,
        reliability: float = 1.0,
    ) -> str:
        store = self._stores.get(MemoryType.META)
        if isinstance(store, MetaMemoryStore):
            return await store.upsert_confidence(
                agent_id, target_memory_id, target_memory_type, confidence, reliability
            )
        return ""

    # ------------------------------------------------------------------
    # Delete (GDPR)
    # ------------------------------------------------------------------

    async def delete(self, memory_id: str, memory_type: MemoryType) -> None:
        store = self._store_for(memory_type)
        await store.delete(memory_id)
        self._budget.release_memory()
        logger.info("fabric.deleted", memory_id=memory_id, type=memory_type)

    async def delete_agent_data(self, agent_id: str) -> dict[str, int]:
        """GDPR erasure: delete all memories for an agent across all stores."""
        counts: dict[str, int] = {}
        for mem_type, store in self._stores.items():
            count = await store.count(agent_id)
            # Type-specific batch delete via query + delete
            q = CQLQuery(agent_id=agent_id, limit=1000, memory_types=[mem_type])
            memories = await store.query(q)
            await asyncio.gather(*[store.delete(m.id) for m in memories])
            counts[mem_type] = len(memories)
            self._budget.release_memory(len(memories))

        logger.info("fabric.agent_data_erased", agent_id=agent_id, counts=counts)
        return counts

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    async def count_all(self, agent_id: str) -> dict[str, int]:
        counts = await asyncio.gather(*[
            store.count(agent_id) for store in self._stores.values()
        ])
        return dict(zip([t for t in self._stores.keys()], counts))

    def budget_utilization(self) -> dict[str, float]:
        return self._budget.utilization()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _store_for(self, memory_type: MemoryType) -> MemoryStore:  # type: ignore[type-arg]
        store = self._stores.get(memory_type)
        if store is None:
            raise ValueError(f"No store registered for memory type: {memory_type}")
        return store

    @staticmethod
    def _extract_text(memory: AnyMemory) -> str | None:
        if isinstance(memory, EpisodicMemory):
            return memory.content
        if isinstance(memory, SemanticMemory):
            return f"{memory.concept}: {memory.description}"
        if isinstance(memory, ProceduralMemory):
            return f"{memory.skill_name}: {memory.description}"
        if isinstance(memory, CausalMemory):
            return memory.event_description
        if isinstance(memory, ReflectiveMemory):
            return memory.reflection_summary
        if isinstance(memory, ShortTermMemory):
            return memory.content
        if isinstance(memory, PreferenceMemory):
            return f"{memory.subject}: {memory.preference_value}"
        if isinstance(memory, MetaMemory):
            return memory.known_about or f"meta:{memory.target_memory_id}"
        return None

    @staticmethod
    def _infer_strategy(query: CQLQuery) -> RetrievalStrategy:
        if query.strategy != RetrievalStrategy.HYBRID:
            return query.strategy
        has_embedding = query.query_embedding is not None or query.query_text is not None
        has_temporal = query.time_window_hours is not None
        if has_embedding and has_temporal:
            return RetrievalStrategy.HYBRID
        if has_temporal:
            return RetrievalStrategy.TEMPORAL
        return RetrievalStrategy.SEMANTIC
