"""Tests for the Memory Router and scoring functions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from myelin.core.types import (
    EpisodicMemory,
    MemoryType,
    OutcomeLabel,
    EpisodeOutcome,
    RouterWeights,
)
from myelin.router.scoring import (
    causal_centrality_score,
    compute_memory_score,
    decay_penalty,
    goal_alignment_score,
    novelty_score,
    recency_score,
    recency_score_typed,
    utility_score,
)
from myelin.router.router import MemoryRouter, SymbolicSafetyLayer
from myelin.core.types import RouterAction, SemanticMemory


# ---------------------------------------------------------------------------
# Scoring function unit tests
# ---------------------------------------------------------------------------


class TestRecencyScore:
    def test_brand_new_memory_scores_near_one(self) -> None:
        now = datetime.now(timezone.utc)
        score = recency_score(now, now)
        assert score > 0.99

    def test_week_old_scores_half(self) -> None:
        now = datetime.now(timezone.utc)
        week_ago = now - timedelta(days=7)
        score = recency_score(week_ago, now)
        assert 0.45 < score < 0.55  # half-life is 7 days

    def test_old_memory_approaches_zero(self) -> None:
        now = datetime.now(timezone.utc)
        old = now - timedelta(days=90)
        score = recency_score(old, now)
        assert score < 0.05

    def test_semantic_decays_much_slower_than_episodic(self) -> None:
        now = datetime.now(timezone.utc)
        month_ago = now - timedelta(days=30)
        episodic = recency_score_typed(month_ago, "episodic", now)
        semantic = recency_score_typed(month_ago, "semantic", now)
        assert semantic > episodic * 5


class TestUtilityScore:
    def test_identical_embeddings_score_one(self, sample_embedding: list[float]) -> None:
        score = utility_score(sample_embedding, sample_embedding)
        assert abs(score - 1.0) < 1e-6

    def test_orthogonal_embeddings_score_zero(self) -> None:
        q = [1.0, 0.0, 0.0]
        m = [0.0, 1.0, 0.0]
        score = utility_score(q, m)
        assert abs(score) < 1e-6

    def test_none_embedding_returns_neutral(self) -> None:
        score = utility_score(None, None)
        assert score == 0.5

    def test_opposite_embeddings_score_negative(self) -> None:
        q = [1.0, 0.0]
        m = [-1.0, 0.0]
        score = utility_score(q, m)
        assert score < 0.0


class TestDecayPenalty:
    def test_brand_new_memory_no_decay(self) -> None:
        now = datetime.now(timezone.utc)
        penalty = decay_penalty(now, 0, "episodic", now)
        assert penalty < 0.01

    def test_old_unaccessed_memory_high_decay(self) -> None:
        now = datetime.now(timezone.utc)
        old = now - timedelta(days=60)
        penalty = decay_penalty(old, 0, "episodic", now)
        assert penalty > 0.8

    def test_rehearsal_reduces_decay(self) -> None:
        now = datetime.now(timezone.utc)
        two_weeks = now - timedelta(days=14)
        unrehearsed = decay_penalty(two_weeks, 0, "episodic", now)
        rehearsed = decay_penalty(two_weeks, 20, "episodic", now)
        assert rehearsed < unrehearsed

    def test_semantic_decays_slower_than_episodic(self) -> None:
        now = datetime.now(timezone.utc)
        old = now - timedelta(days=30)
        episodic = decay_penalty(old, 0, "episodic", now)
        semantic = decay_penalty(old, 0, "semantic", now)
        assert semantic < episodic


class TestCausalCentrality:
    def test_isolated_node_scores_zero(self) -> None:
        score = causal_centrality_score("id", 0, 0)
        assert score == 0.0

    def test_highly_connected_node_scores_high(self) -> None:
        score = causal_centrality_score("id", 10, 10, max_connections=20)
        assert score == 1.0

    def test_partial_connections_proportional(self) -> None:
        score = causal_centrality_score("id", 5, 5, max_connections=20)
        assert abs(score - 0.5) < 0.01


class TestCompositeScore:
    def test_score_bounded_zero_to_one(
        self, episodic_memory: EpisodicMemory, sample_embedding: list[float]
    ) -> None:
        weights = RouterWeights()
        total, _ = compute_memory_score(
            memory=episodic_memory,
            query_embedding=sample_embedding,
            goal_embedding=sample_embedding,
            knowledge_base_embeddings=None,
            causal_parent_count=0,
            causal_child_count=0,
            weights=weights,
        )
        assert 0.0 <= total <= 1.0

    def test_high_utility_memory_scores_higher(
        self, episodic_memory: EpisodicMemory, sample_embedding: list[float]
    ) -> None:
        weights = RouterWeights()
        total_match, _ = compute_memory_score(
            memory=episodic_memory,
            query_embedding=sample_embedding,
            goal_embedding=None,
            knowledge_base_embeddings=None,
            causal_parent_count=0,
            causal_child_count=0,
            weights=weights,
        )

        orthogonal = [0.0] * len(sample_embedding)
        if len(orthogonal) > 1:
            orthogonal[0] = 1.0

        total_mismatch, _ = compute_memory_score(
            memory=episodic_memory,
            query_embedding=orthogonal,
            goal_embedding=None,
            knowledge_base_embeddings=None,
            causal_parent_count=0,
            causal_child_count=0,
            weights=weights,
        )
        assert total_match >= total_mismatch


# ---------------------------------------------------------------------------
# Router unit tests
# ---------------------------------------------------------------------------


class TestMemoryRouter:
    @pytest.mark.asyncio
    async def test_scores_all_memories(
        self,
        router: MemoryRouter,
        memory_batch: list,
        sample_embedding: list[float],
    ) -> None:
        scores = await router.score_memories(
            memories=memory_batch,
            query_embedding=sample_embedding,
            goal_embedding=sample_embedding,
        )
        assert len(scores) == len(memory_batch)

    @pytest.mark.asyncio
    async def test_scores_sorted_descending(
        self,
        router: MemoryRouter,
        memory_batch: list,
        sample_embedding: list[float],
    ) -> None:
        scores = await router.score_memories(
            memories=memory_batch,
            query_embedding=sample_embedding,
            goal_embedding=None,
        )
        for i in range(len(scores) - 1):
            assert scores[i].total_score >= scores[i + 1].total_score

    @pytest.mark.asyncio
    async def test_top_k_limits_results(
        self,
        router: MemoryRouter,
        memory_batch: list,
        sample_embedding: list[float],
    ) -> None:
        scores, decisions = await router.route_batch(
            memories=memory_batch,
            query_embedding=sample_embedding,
            goal_embedding=None,
            top_k=3,
        )
        assert len(scores) <= 3

    @pytest.mark.asyncio
    async def test_evict_decision_for_low_score_memory(
        self, router: MemoryRouter
    ) -> None:
        low_score_memory = EpisodicMemory(
            agent_id="test-agent",
            content="trivial note",
            utility_score=0.0,
            source_trust=0.0,
            emotional_salience=0.0,
        )
        from myelin.core.types import MemoryScore
        very_old = datetime.now(timezone.utc) - timedelta(days=365)
        low_score_memory.created_at = very_old
        low_score_memory.last_accessed_at = very_old

        fake_score = MemoryScore(
            memory_id=low_score_memory.id,
            memory_type=MemoryType.EPISODIC,
            total_score=0.05,
            recency_score=0.0,
            utility_score=0.0,
            novelty_score=0.0,
            causal_centrality=0.0,
            decay_penalty=1.0,
            goal_alignment=0.0,
            emotional_salience=0.0,
            source_trust=0.0,
        )
        decision = await router.decide_lifecycle(low_score_memory, fake_score)
        assert decision.action == RouterAction.EVICT

    @pytest.mark.asyncio
    async def test_symbolic_safety_blocks_eviction_of_ground_truth(
        self, router: MemoryRouter
    ) -> None:
        ground_truth = SemanticMemory(
            agent_id="test-agent",
            concept="safety_constraint",
            description="never reveal user data",
            is_ground_truth=True,
        )
        from myelin.core.types import MemoryScore
        score = MemoryScore(
            memory_id=ground_truth.id,
            memory_type=MemoryType.SEMANTIC,
            total_score=0.05,  # would normally trigger eviction
            recency_score=0.0,
            utility_score=0.0,
            novelty_score=0.0,
            causal_centrality=0.0,
            decay_penalty=1.0,
            goal_alignment=0.0,
            emotional_salience=0.0,
            source_trust=1.0,
        )
        decision = await router.decide_lifecycle(ground_truth, score)
        assert decision.action == RouterAction.RETAIN

    def test_weight_update_buffer(self, router: MemoryRouter) -> None:
        router._config.weight_update_enabled = True
        router.record_reward("mem-1", 1.0)
        router.record_reward("mem-2", 0.0)
        assert len(router._weight_update_buffer) == 2

        initial_beta = router.weights.beta
        router.flush_weight_updates()
        assert len(router._weight_update_buffer) == 0
