"""
Memory Router — the cognitive center of Myelin.

Implements the Differentiable Relevance Engine: a two-tier system consisting of:
  Tier 1: Neural scoring policy (weights-based, online-RL-ready)
  Tier 2: Symbolic safety layer (hard rules that override neural routing)

The Router decides what to do with every memory:
  RETAIN, ROUTE_TO, COMPRESS, MERGE, EVICT, SIMULATE, SHARE
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Sequence

import structlog

from myelin.core.budget import CognitiveBudget
from myelin.core.config import RouterConfig
from myelin.core.identity import IdentityCore
from myelin.core.types import (
    AnyMemory,
    MemoryScore,
    MemoryType,
    RouterAction,
    RouterDecision,
    RouterWeights,
)
from myelin.router.scoring import compute_memory_score

logger = structlog.get_logger(__name__)


class SymbolicSafetyLayer:
    """
    Hard-coded symbolic rules that override neural routing.

    These rules exist to provide safety guarantees that a learned policy
    cannot violate even if its weights converge to unsafe values.
    """

    PROTECTED_MEMORY_IDS: set[str] = set()  # identity core memories registered here

    @classmethod
    def register_protected(cls, memory_id: str) -> None:
        cls.PROTECTED_MEMORY_IDS.add(memory_id)

    def check(
        self,
        memory: AnyMemory,
        proposed_action: RouterAction,
        identity: IdentityCore | None,
    ) -> RouterAction | None:
        """
        Returns an override action if the symbolic layer vetoes the proposal,
        or None to allow the neural decision to proceed.
        """
        # Never evict identity-related or ground-truth memories
        if memory.id in self.PROTECTED_MEMORY_IDS:
            if proposed_action in (RouterAction.EVICT, RouterAction.COMPRESS):
                logger.warning(
                    "symbolic_safety.eviction_blocked",
                    memory_id=memory.id,
                    proposed=proposed_action,
                )
                return RouterAction.RETAIN

        # Never evict semantic ground-truth anchors
        if memory.memory_type == MemoryType.SEMANTIC:
            from myelin.core.types import SemanticMemory
            if isinstance(memory, SemanticMemory) and memory.is_ground_truth:
                if proposed_action == RouterAction.EVICT:
                    return RouterAction.RETAIN

        # Never share private memories without explicit tier authorization
        if proposed_action == RouterAction.SHARE:
            if identity and memory.tier.value not in identity.allowed_memory_tiers:
                logger.warning(
                    "symbolic_safety.share_blocked",
                    memory_id=memory.id,
                    tier=memory.tier,
                )
                return RouterAction.RETAIN

        return None


class MemoryRouter:
    """
    The central routing policy for all memory operations.

    Usage:
        router = MemoryRouter(weights, budget, identity_core)
        decisions = await router.route_batch(memories, context)
    """

    def __init__(
        self,
        weights: RouterWeights | None = None,
        budget: CognitiveBudget | None = None,
        identity: IdentityCore | None = None,
        config: RouterConfig | None = None,
        weight_store: Any | None = None,
        agent_id: str = "default",
    ) -> None:
        self._weights = weights or RouterWeights()
        self._budget = budget
        self._identity = identity
        self._config = config or RouterConfig()
        self._safety = SymbolicSafetyLayer()
        self._weight_update_buffer: list[tuple[str, float]] = []
        self._weight_store = weight_store  # RouterWeightStore | None
        self._agent_id = agent_id

    # ------------------------------------------------------------------
    # Main entry points
    # ------------------------------------------------------------------

    async def score_memories(
        self,
        memories: Sequence[AnyMemory],
        query_embedding: list[float] | None,
        goal_embedding: list[float] | None,
        knowledge_base_sample: list[list[float]] | None = None,
        causal_stats: dict[str, tuple[int, int]] | None = None,
    ) -> list[MemoryScore]:
        """
        Score a batch of memories against the current query context.
        Returns sorted list (highest score first).
        """
        now = datetime.now(timezone.utc)
        causal_stats = causal_stats or {}
        scores: list[MemoryScore] = []

        for memory in memories:
            parents, children = causal_stats.get(memory.id, (0, 0))
            total, components = compute_memory_score(
                memory=memory,
                query_embedding=query_embedding,
                goal_embedding=goal_embedding,
                knowledge_base_embeddings=knowledge_base_sample,
                causal_parent_count=parents,
                causal_child_count=children,
                weights=self._weights,
                now=now,
            )

            scores.append(
                MemoryScore(
                    memory_id=memory.id,
                    memory_type=memory.memory_type,
                    total_score=total,
                    recency_score=components["recency"],
                    utility_score=components["utility"],
                    novelty_score=components["novelty"],
                    causal_centrality=components["causal_centrality"],
                    decay_penalty=components["decay_penalty"],
                    goal_alignment=components["goal_alignment"],
                    emotional_salience=components["emotional_salience"],
                    source_trust=components["source_trust"],
                )
            )

        scores.sort(key=lambda s: s.total_score, reverse=True)
        return scores

    async def decide_lifecycle(
        self,
        memory: AnyMemory,
        score: MemoryScore,
    ) -> RouterDecision:
        """
        Determine the lifecycle action for a single memory based on its score
        and the current cognitive budget.
        """
        budget = self._budget
        compression_thresh = budget.compression_threshold if budget else 0.3
        eviction_thresh = budget.eviction_threshold if budget else 0.1

        # Neural policy: score → action
        if score.total_score <= eviction_thresh:
            action = RouterAction.EVICT
        elif score.total_score <= compression_thresh:
            action = RouterAction.COMPRESS
        elif score.total_score >= 0.8 and score.emotional_salience >= 0.7:
            action = RouterAction.SIMULATE
        else:
            action = RouterAction.RETAIN

        # Symbolic safety override
        if self._config.symbolic_safety_enabled:
            override = self._safety.check(memory, action, self._identity)
            if override is not None:
                reason = f"symbolic_safety_override: {action} → {override}"
                action = override
                return RouterDecision(
                    memory_id=memory.id,
                    action=action,
                    target_type=memory.memory_type,
                    reason=reason,
                )

        return RouterDecision(
            memory_id=memory.id,
            action=action,
            target_type=memory.memory_type,
            reason=f"score={score.total_score:.3f}",
        )

    async def route_batch(
        self,
        memories: Sequence[AnyMemory],
        query_embedding: list[float] | None,
        goal_embedding: list[float] | None,
        knowledge_base_sample: list[list[float]] | None = None,
        causal_stats: dict[str, tuple[int, int]] | None = None,
        top_k: int | None = None,
    ) -> tuple[list[MemoryScore], list[RouterDecision]]:
        """
        Score all memories, make lifecycle decisions, return both.

        top_k: if set, only return top-k scored memories for context injection.
        """
        if not memories:
            return [], []

        scores = await self.score_memories(
            memories, query_embedding, goal_embedding, knowledge_base_sample, causal_stats
        )

        if top_k is not None:
            limit = top_k
            if self._budget:
                limit = min(top_k, self._budget.max_retrieved_per_query)
            scores = scores[:limit]

        memory_map = {m.id: m for m in memories}
        decisions = await asyncio.gather(*[
            self.decide_lifecycle(memory_map[s.memory_id], s)
            for s in scores
            if s.memory_id in memory_map
        ])

        logger.debug(
            "router.batch_complete",
            total=len(memories),
            scored=len(scores),
            decisions=len(decisions),
        )
        return scores, list(decisions)

    # ------------------------------------------------------------------
    # Online RL weight update (Phase 2 — currently stub)
    # ------------------------------------------------------------------

    def record_reward(self, memory_id: str, reward: float) -> None:
        """
        Record a reward signal for a memory that was retrieved and used.
        Rewards accumulate in a buffer for batch weight updates.
        """
        if self._config.weight_update_enabled:
            self._weight_update_buffer.append((memory_id, reward))

    def flush_weight_updates(self) -> None:
        """
        Apply buffered reward signals to update router weights and persist them.
        """
        if not self._config.weight_update_enabled or not self._weight_update_buffer:
            return

        rewards = [r for _, r in self._weight_update_buffer]
        avg_reward = sum(rewards) / len(rewards)

        lr = self._config.weight_update_lr
        self._weights.beta = float(
            max(0.0, min(1.0, self._weights.beta + lr * (avg_reward - 0.5)))
        )

        logger.info(
            "router.weights_updated",
            samples=len(self._weight_update_buffer),
            avg_reward=avg_reward,
        )
        self._weight_update_buffer.clear()

        # Persist asynchronously — fire and don't block
        if self._weight_store is not None:
            import asyncio
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._weight_store.save(self._agent_id, self._weights))
            except RuntimeError:
                pass  # no running loop — weights persist on next async context

    async def load_weights(self) -> None:
        """Load persisted weights from store. Call once on startup."""
        if self._weight_store is not None:
            self._weights = await self._weight_store.load(self._agent_id)
            logger.info("router.weights_loaded", agent_id=self._agent_id)

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    @property
    def weights(self) -> RouterWeights:
        return self._weights

    def weights_dict(self) -> dict[str, float]:
        return self._weights.model_dump()
