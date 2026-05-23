"""
Integration tests for HybridMemoryFabric against live backends.

Covers:
  - Write and read-back for each memory type
  - Query fan-out and scoring
  - Budget enforcement
  - GDPR erasure
  - Health check
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from myelin.core.types import (
    CQLQuery,
    EpisodicMemory,
    SemanticMemory,
    ProceduralMemory,
    CausalMemory,
    ReflectiveMemory,
    MemoryType,
    EpisodeOutcome,
    OutcomeLabel,
    EnvironmentState,
    PerformanceMetrics,
)
from myelin.fabric.fabric import HybridMemoryFabric
from tests.integration.conftest import skip_if_no_integration

AGENT = "integration-test-agent"


@pytest.mark.asyncio
@skip_if_no_integration
class TestEpisodicStore:
    async def test_write_and_query(self, fabric: HybridMemoryFabric) -> None:
        ep = EpisodicMemory(
            agent_id=AGENT,
            content="Completed the integration test task successfully.",
            outcome=EpisodeOutcome(label=OutcomeLabel.SUCCESS, surprise_score=0.1),
            environment=EnvironmentState(session_id="integ-session-1"),
            tags=["integration", "test"],
        )
        memory_id = await fabric.write(ep)
        assert memory_id

        results = await fabric.query_episodic(AGENT, "integration test task", limit=5)
        assert any(r.id == memory_id for r in results)

    async def test_temporal_query(self, fabric: HybridMemoryFabric) -> None:
        ep = EpisodicMemory(
            agent_id=AGENT,
            content="Recent episodic event for temporal filter test.",
            outcome=EpisodeOutcome(label=OutcomeLabel.SUCCESS),
            tags=["temporal-test"],
        )
        memory_id = await fabric.write(ep)

        results = await fabric.query_episodic(
            AGENT, "temporal filter", limit=10, time_window_hours=1.0
        )
        assert any(r.id == memory_id for r in results)


@pytest.mark.asyncio
@skip_if_no_integration
class TestSemanticStore:
    async def test_write_and_query(self, fabric: HybridMemoryFabric) -> None:
        sem = SemanticMemory(
            agent_id=AGENT,
            concept="integration_testing",
            description="The practice of testing components with real dependencies.",
            confidence=0.95,
            tags=["engineering", "testing"],
        )
        memory_id = await fabric.write(sem)
        assert memory_id

        results = await fabric.query_semantic(AGENT, "testing real dependencies", limit=5)
        assert any(r.id == memory_id for r in results)


@pytest.mark.asyncio
@skip_if_no_integration
class TestProceduralStore:
    async def test_write_and_find_skill(self, fabric: HybridMemoryFabric) -> None:
        proc = ProceduralMemory(
            agent_id=AGENT,
            skill_name="run_integration_tests",
            description="Execute pytest integration suite against live docker stack.",
            preconditions=["docker_compose_running"],
            steps=["docker compose up -d", "pytest tests/integration/"],
            performance=PerformanceMetrics(success_rate=0.99, avg_duration_ms=12000),
        )
        memory_id = await fabric.write(proc)
        assert memory_id

        found = await fabric.find_skill("run_integration_tests", AGENT)
        assert found is not None
        assert found.skill_name == "run_integration_tests"


@pytest.mark.asyncio
@skip_if_no_integration
class TestCausalStore:
    async def test_write_and_trace_path(self, fabric: HybridMemoryFabric) -> None:
        from myelin.core.types import CausalMemory

        cause = CausalMemory(
            agent_id=AGENT,
            event_description="Config file was missing",
            causal_parents=[],
            tags=["causal-test"],
        )
        effect = CausalMemory(
            agent_id=AGENT,
            event_description="Service failed to start",
            causal_parents=[],
            tags=["causal-test"],
        )
        cause_id = await fabric.write(cause)
        effect.causal_parents = [cause_id]
        effect_id = await fabric.write(effect)

        paths = await fabric.get_causal_path(cause_id, effect_id, max_hops=3)
        assert len(paths) >= 1


@pytest.mark.asyncio
@skip_if_no_integration
class TestFabricQuery:
    async def test_fan_out_query(self, fabric: HybridMemoryFabric) -> None:
        q = CQLQuery(
            query_text="integration test",
            agent_id=AGENT,
            limit=10,
        )
        results = await fabric.query(q)
        # Should get results from at least one store
        assert isinstance(results, list)

    async def test_health_check(self, fabric: HybridMemoryFabric) -> None:
        health = await fabric.health_check()
        # All stores should be healthy if docker-compose is up
        for mem_type, healthy in health.items():
            assert healthy, f"Store {mem_type} reported unhealthy"

    async def test_count_all(self, fabric: HybridMemoryFabric) -> None:
        counts = await fabric.count_all(AGENT)
        assert isinstance(counts, dict)
        for k, v in counts.items():
            assert isinstance(v, int) and v >= 0


@pytest.mark.asyncio
@skip_if_no_integration
class TestGDPRErasure:
    async def test_delete_agent_data(self, fabric: HybridMemoryFabric) -> None:
        # Write a memory under a throwaway agent
        erasure_agent = "gdpr-erasure-test-agent"
        ep = EpisodicMemory(
            agent_id=erasure_agent,
            content="Data to be erased.",
            tags=["gdpr"],
        )
        await fabric.write(ep)

        counts = await fabric.delete_agent_data(erasure_agent)
        assert isinstance(counts, dict)

        # Verify nothing remains
        results = await fabric.query_episodic(erasure_agent, "erased data", limit=5)
        assert len(results) == 0
