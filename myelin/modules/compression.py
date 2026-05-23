"""
Abstraction & Compression Layer — intelligent forgetting and concept extraction.

Three compression modes:
  1. Ebbinghaus Decay: time-based probability reduction, not deletion
  2. Utility-Based Pruning: evict memories that haven't contributed to success
  3. Prototype Clustering: merge similar episodic memories into semantic concepts

This is where raw experience becomes accumulated wisdom.
The layer does NOT delete memories — it transforms them:
  Episodes → Compressed schemas stored as SemanticMemory
  Low-utility memories → decay value reduced, eventually evicted by Router
"""

from __future__ import annotations

import asyncio
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import structlog

from myelin.core.types import (
    EpisodicMemory,
    MemoryType,
    SemanticMemory,
    SemanticRelation,
    CQLQuery,
)
from myelin.fabric.fabric import HybridMemoryFabric

logger = structlog.get_logger(__name__)


@dataclass
class CompressionReport:
    agent_id: str
    decayed_count: int
    evicted_count: int
    clustered_count: int
    concepts_created: int
    run_at: datetime


class EbbinghausDecayEngine:
    """
    Applies time-based decay to episodic memories.

    Memories are NOT deleted — their decay_value is reduced.
    The Memory Router uses decay_value in its scoring, so low-decay
    memories will naturally be scored lower and eventually evicted.

    The formula: decay_value = exp(-k * t * R)
    where k = decay rate, t = time since last access (days), R = rehearsal factor
    """

    def compute_new_decay(
        self,
        current_decay: float,
        days_since_access: float,
        access_count: int,
        memory_type: str,
        surprise_score: float = 0.0,
        emotional_salience: float = 0.0,
    ) -> float:
        decay_rates: dict[str, float] = {
            "episodic":   0.080,
            "semantic":   0.005,
            "procedural": 0.015,
            "causal":     0.020,
            "reflective": 0.030,
            "predictive": 0.060,
            "short_term": 0.500,  # expires very fast — designed to be transient
            "preference": 0.010,  # preferences are sticky, fade slowly
            "meta":       0.003,  # meta-knowledge is among the most durable
        }
        k = decay_rates.get(memory_type, 0.08)

        rehearsal = math.log1p(access_count) / math.log1p(20.0)

        # Emotional salience and surprise protect against decay
        salience_protection = 0.5 * (surprise_score + emotional_salience)

        effective_k = k * (1.0 - rehearsal) * (1.0 - salience_protection)
        new_decay = current_decay * math.exp(-effective_k * max(0.0, days_since_access))
        return max(0.0, min(1.0, new_decay))

    async def run_decay_pass(
        self,
        agent_id: str,
        fabric: HybridMemoryFabric,
        eviction_threshold: float = 0.1,
    ) -> tuple[int, int]:
        """
        Run Ebbinghaus decay over all episodic memories.
        Returns (decayed_count, evicted_count).
        """
        q = CQLQuery(
            agent_id=agent_id,
            memory_types=[MemoryType.EPISODIC],
            limit=500,
        )
        results = await fabric.query(q)

        now = datetime.now(timezone.utc)
        decayed = 0
        evicted = 0

        for result in results:
            memory = result.memory
            if not isinstance(memory, EpisodicMemory):
                continue

            days_since = (now - memory.last_accessed_at).total_seconds() / 86400.0
            new_decay = self.compute_new_decay(
                current_decay=memory.decay_value,
                days_since_access=days_since,
                access_count=memory.access_count,
                memory_type="episodic",
                surprise_score=memory.surprise_score,
                emotional_salience=memory.emotional_salience,
            )

            if new_decay < eviction_threshold and memory.abstracted_to_node_id:
                # Already abstracted — safe to evict
                await fabric.delete(memory.id, MemoryType.EPISODIC)
                evicted += 1
            elif abs(new_decay - memory.decay_value) > 0.01:
                memory.decay_value = new_decay
                memory.updated_at = now
                store = fabric._stores.get(MemoryType.EPISODIC)
                if store:
                    await store.update(memory)  # type: ignore[arg-type]
                decayed += 1

        logger.info(
            "decay_engine.pass_complete",
            agent_id=agent_id,
            decayed=decayed,
            evicted=evicted,
        )
        return decayed, evicted


class PrototypeClusterer:
    """
    Groups similar episodic memories and extracts semantic prototype concepts.

    Algorithm:
    1. Compute pairwise cosine similarity between episode embeddings
    2. Group episodes above similarity threshold into clusters
    3. For each cluster: extract common description, create SemanticMemory
    4. Mark source episodes as abstracted_to: new semantic node id
    """

    def __init__(self, similarity_threshold: float = 0.85) -> None:
        self._threshold = similarity_threshold

    async def cluster_and_abstract(
        self,
        agent_id: str,
        fabric: HybridMemoryFabric,
        min_cluster_size: int = 3,
    ) -> int:
        """
        Find clusters of similar episodes and abstract them into semantic concepts.
        Returns count of new semantic concepts created.
        """
        q = CQLQuery(
            agent_id=agent_id,
            memory_types=[MemoryType.EPISODIC],
            limit=200,
        )
        results = await fabric.query(q)
        episodes = [r.memory for r in results if isinstance(r.memory, EpisodicMemory)]

        embedded = [e for e in episodes if e.embedding is not None]
        if len(embedded) < min_cluster_size:
            return 0

        clusters = self._cluster(embedded)
        concepts_created = 0

        for cluster in clusters:
            if len(cluster) < min_cluster_size:
                continue

            concept_node = await self._create_concept(cluster, agent_id, fabric)
            if concept_node:
                for episode in cluster:
                    episode.abstracted_to_node_id = concept_node.id
                    store = fabric._stores.get(MemoryType.EPISODIC)
                    if store:
                        await store.update(episode)  # type: ignore[arg-type]
                concepts_created += 1

        logger.info(
            "clusterer.abstractions_created",
            agent_id=agent_id,
            concepts=concepts_created,
        )
        return concepts_created

    def _cluster(self, episodes: list[EpisodicMemory]) -> list[list[EpisodicMemory]]:
        """Greedy single-linkage clustering based on embedding cosine similarity."""
        import numpy as np

        if not episodes:
            return []

        embeddings = np.array([e.embedding for e in episodes], dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-9)

        assigned = [False] * len(episodes)
        clusters: list[list[EpisodicMemory]] = []

        for i in range(len(episodes)):
            if assigned[i]:
                continue
            cluster = [episodes[i]]
            assigned[i] = True
            for j in range(i + 1, len(episodes)):
                if assigned[j]:
                    continue
                sim = float(np.dot(embeddings[i], embeddings[j]))
                if sim >= self._threshold:
                    cluster.append(episodes[j])
                    assigned[j] = True
            clusters.append(cluster)

        return clusters

    async def _create_concept(
        self,
        cluster: list[EpisodicMemory],
        agent_id: str,
        fabric: HybridMemoryFabric,
    ) -> SemanticMemory | None:
        import numpy as np

        embeddings = [e.embedding for e in cluster if e.embedding is not None]
        if not embeddings:
            return None

        centroid = np.mean(np.array(embeddings, dtype=np.float32), axis=0).tolist()

        representative = max(cluster, key=lambda e: e.utility_score)
        concept_text = representative.content[:80].replace("\n", " ")
        description = (
            f"Abstracted from {len(cluster)} similar episodes. "
            f"Representative: {representative.content[:200]}"
        )

        concept = SemanticMemory(
            agent_id=agent_id,
            concept=f"cluster:{concept_text}",
            description=description,
            embedding=centroid,
            confidence=sum(e.confidence for e in cluster) / len(cluster),
            source_episode_ids=[e.id for e in cluster],
            abstracted_from_count=len(cluster),
        )

        try:
            await fabric.write(concept)
            return concept
        except Exception as e:
            logger.warning("clusterer.concept_write_failed", error=str(e))
            return None


class AbstractionCompressionLayer:
    """
    Orchestrates the full compression pipeline:
      1. Ebbinghaus decay pass
      2. Prototype clustering → semantic abstraction
      3. Reports statistics
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        decay_engine: EbbinghausDecayEngine | None = None,
        clusterer: PrototypeClusterer | None = None,
        similarity_threshold: float = 0.85,
    ) -> None:
        self._fabric = fabric
        self._decay = decay_engine or EbbinghausDecayEngine()
        self._clusterer = clusterer or PrototypeClusterer(similarity_threshold)

    async def run(
        self,
        agent_id: str,
        eviction_threshold: float = 0.1,
        min_cluster_size: int = 3,
    ) -> CompressionReport:
        """Run the full compression pipeline for one agent."""
        logger.info("compression.starting", agent_id=agent_id)

        decayed, evicted = await self._decay.run_decay_pass(
            agent_id=agent_id,
            fabric=self._fabric,
            eviction_threshold=eviction_threshold,
        )

        concepts_created = await self._clusterer.cluster_and_abstract(
            agent_id=agent_id,
            fabric=self._fabric,
            min_cluster_size=min_cluster_size,
        )

        report = CompressionReport(
            agent_id=agent_id,
            decayed_count=decayed,
            evicted_count=evicted,
            clustered_count=concepts_created * min_cluster_size,
            concepts_created=concepts_created,
            run_at=datetime.now(timezone.utc),
        )

        logger.info(
            "compression.complete",
            agent_id=agent_id,
            decayed=decayed,
            evicted=evicted,
            concepts=concepts_created,
        )
        return report
