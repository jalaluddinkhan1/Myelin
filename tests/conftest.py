"""Shared pytest fixtures for Myelin tests."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from myelin.core.budget import CognitiveBudget
from myelin.core.config import CognitiveBudgetConfig, RouterConfig
from myelin.core.types import (
    CausalMemory,
    CausalStrength,
    EpisodicMemory,
    EnvironmentState,
    EpisodeOutcome,
    MemoryType,
    MemoryTier,
    OutcomeLabel,
    ProceduralMemory,
    ReflectiveMemory,
    RouterWeights,
    SemanticMemory,
    SkillPerformance,
)
from myelin.router.router import MemoryRouter


@pytest.fixture
def default_weights() -> RouterWeights:
    return RouterWeights()


@pytest.fixture
def budget() -> CognitiveBudget:
    return CognitiveBudget(CognitiveBudgetConfig())


@pytest.fixture
def router(budget: CognitiveBudget) -> MemoryRouter:
    return MemoryRouter(weights=RouterWeights(), budget=budget, config=RouterConfig())


@pytest.fixture
def sample_embedding() -> list[float]:
    import random
    rng = random.Random(42)
    vec = [rng.gauss(0, 1) for _ in range(384)]
    norm = sum(x ** 2 for x in vec) ** 0.5
    return [x / norm for x in vec]


@pytest.fixture
def query_embedding() -> list[float]:
    import random
    rng = random.Random(99)
    vec = [rng.gauss(0, 1) for _ in range(384)]
    norm = sum(x ** 2 for x in vec) ** 0.5
    return [x / norm for x in vec]


@pytest.fixture
def episodic_memory(sample_embedding: list[float]) -> EpisodicMemory:
    return EpisodicMemory(
        agent_id="test-agent",
        content="The user asked about Python async patterns. We discussed asyncio.gather.",
        embedding=sample_embedding,
        environment=EnvironmentState(
            task="python_help",
            active_goal="understand_async",
            session_id="session-001",
        ),
        outcome=EpisodeOutcome(
            label=OutcomeLabel.SUCCESS,
            surprise_score=0.2,
            goal_progress_delta=0.3,
        ),
        tags=["python", "async"],
        utility_score=0.8,
        emotional_salience=0.3,
        source_trust=1.0,
    )


@pytest.fixture
def semantic_memory(sample_embedding: list[float]) -> SemanticMemory:
    return SemanticMemory(
        agent_id="test-agent",
        concept="asyncio.gather",
        description="Runs multiple coroutines concurrently and returns when all complete.",
        embedding=sample_embedding,
        confidence=0.95,
        source_trust=0.9,
        tags=["python", "concurrency"],
    )


@pytest.fixture
def procedural_memory() -> ProceduralMemory:
    return ProceduralMemory(
        agent_id="test-agent",
        skill_name="retry_with_backoff",
        description="Retry a failing async call with exponential backoff.",
        preconditions=["callable is async", "failure is transient"],
        action_sequence=[
            {"step": 1, "action": "try call"},
            {"step": 2, "action": "on failure, wait 2^attempt seconds"},
            {"step": 3, "action": "retry up to max_attempts"},
        ],
        performance=SkillPerformance(success_rate=0.91, execution_count=47),
        context_affinity=["api_call", "network_request"],
    )


@pytest.fixture
def causal_memory() -> CausalMemory:
    return CausalMemory(
        agent_id="test-agent",
        event_description="API rate limit exceeded",
        causal_parents=[
            CausalStrength(target_event_id="event-001", strength=0.9, relation="caused_by")
        ],
        centrality_score=0.7,
        emotional_salience=0.6,
    )


@pytest.fixture
def reflective_memory() -> ReflectiveMemory:
    from myelin.core.types import CapabilityEstimate, BiasRecord
    return ReflectiveMemory(
        agent_id="test-agent",
        reflection_summary="Consistently underestimate regex complexity. Strong in Python async patterns.",
        reflection_score=0.75,
        goal_deviation=0.1,
        capabilities=[
            CapabilityEstimate(capability="python_async", confidence=0.92),
            CapabilityEstimate(capability="regex", confidence=0.55),
        ],
        known_biases=[
            BiasRecord(bias_type="complexity_underestimation", magnitude=0.3),
        ],
        strategy_deltas=["Add regex complexity check before attempting regex tasks"],
    )


@pytest.fixture
def memory_batch(
    episodic_memory: EpisodicMemory,
    semantic_memory: SemanticMemory,
    procedural_memory: ProceduralMemory,
    causal_memory: CausalMemory,
    reflective_memory: ReflectiveMemory,
) -> list:
    return [
        episodic_memory,
        semantic_memory,
        procedural_memory,
        causal_memory,
        reflective_memory,
    ]
