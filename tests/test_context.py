"""Tests for the context interceptor and assembler."""

from __future__ import annotations

import pytest

from myelin.context.assembler import ContextAssembler, _estimate_tokens, _relative_time
from myelin.context.interceptor import ContextInterceptor
from myelin.core.types import (
    CQLQuery,
    CQLResult,
    MemoryScore,
    MemoryType,
    RetrievalStrategy,
)


class TestContextInterceptor:
    def setup_method(self) -> None:
        self.interceptor = ContextInterceptor(agent_id="test-agent", session_id="sess-001")

    def test_detects_question(self) -> None:
        ctx = self.interceptor.parse("What is asyncio.gather?")
        assert ctx.is_question is True
        assert ctx.is_task is False

    def test_detects_task(self) -> None:
        ctx = self.interceptor.parse("Create a retry decorator for async functions")
        assert ctx.is_task is True

    def test_detects_correction(self) -> None:
        ctx = self.interceptor.parse("No, that's not what I meant")
        assert ctx.is_correction is True

    def test_extracts_keywords(self) -> None:
        ctx = self.interceptor.parse("Help me with asyncio gather patterns")
        assert "asyncio" in ctx.keywords or "gather" in ctx.keywords

    def test_extracts_temporal_references(self) -> None:
        ctx = self.interceptor.parse("Yesterday we worked on this bug")
        assert any("yesterday" in r.lower() for r in ctx.temporal_references)

    def test_complexity_increases_with_length(self) -> None:
        short = self.interceptor.parse("Fix bug")
        long = self.interceptor.parse(
            "Refactor the entire authentication module to support OAuth2, "
            "JWT tokens, and session management, and make sure it integrates "
            "with the existing database models and migration system"
        )
        assert long.estimated_complexity > short.estimated_complexity

    def test_agent_id_propagated(self) -> None:
        ctx = self.interceptor.parse("Hello")
        assert ctx.agent_id == "test-agent"

    def test_session_id_default(self) -> None:
        ctx = self.interceptor.parse("Hello")
        assert ctx.session_id == "sess-001"


class TestContextAssembler:
    def setup_method(self) -> None:
        self.assembler = ContextAssembler(max_tokens=2000)

    def _make_result(self, memory: object, score: float) -> CQLResult:
        return CQLResult(
            memory=memory,  # type: ignore[arg-type]
            score=MemoryScore(
                memory_id=memory.id,  # type: ignore[attr-defined]
                memory_type=memory.memory_type,  # type: ignore[attr-defined]
                total_score=score,
                recency_score=0.8,
                utility_score=score,
                novelty_score=0.3,
                causal_centrality=0.1,
                decay_penalty=0.1,
                goal_alignment=score,
                emotional_salience=0.2,
                source_trust=1.0,
            ),
            retrieval_strategy_used=RetrievalStrategy.SEMANTIC,
        )

    def test_empty_results_returns_empty_context(self) -> None:
        query = CQLQuery(agent_id="test-agent")
        assembled = self.assembler.assemble([], query)
        assert assembled.chunks == []
        assert assembled.total_tokens == 0

    def test_assembles_episodic_memory(self, episodic_memory: object) -> None:
        query = CQLQuery(agent_id="test-agent")
        result = self._make_result(episodic_memory, 0.8)
        assembled = self.assembler.assemble([result], query)
        assert len(assembled.chunks) == 1
        assert "episodic" in assembled.chunks[0].memory_type.lower()

    def test_renders_non_empty_string(self, episodic_memory: object) -> None:
        query = CQLQuery(agent_id="test-agent")
        result = self._make_result(episodic_memory, 0.8)
        assembled = self.assembler.assemble([result], query)
        rendered = self.assembler.render(assembled)
        assert "MYELIN MEMORY CONTEXT" in rendered
        assert len(rendered) > 0

    def test_token_budget_respected(self, episodic_memory: object) -> None:
        tight_assembler = ContextAssembler(max_tokens=5)
        query = CQLQuery(agent_id="test-agent")
        results = [self._make_result(episodic_memory, 0.9)] * 10
        assembled = tight_assembler.assemble(results, query)
        assert assembled.total_tokens <= 5

    def test_deduplicates_identical_content(self, episodic_memory: object) -> None:
        query = CQLQuery(agent_id="test-agent")
        result = self._make_result(episodic_memory, 0.8)
        assembled = self.assembler.assemble([result, result, result], query)
        assert len(assembled.chunks) == 1

    def test_token_estimation(self) -> None:
        text = "a" * 400
        estimate = _estimate_tokens(text)
        assert 90 < estimate < 110
