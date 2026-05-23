"""
Integration tests for the higher-order cognitive modules against live backends.

Tests the full Reflection → Dreaming → Evolution pipeline with real fabric I/O.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from myelin.core.config import get_config
from myelin.core.types import (
    AssembledContext,
    EpisodicMemory,
    EpisodeOutcome,
    InteractionTrace,
    OutcomeLabel,
)
from myelin.fabric.fabric import HybridMemoryFabric
from myelin.modules.compression import AbstractionCompressionLayer
from myelin.modules.dreaming import DreamingLayer
from myelin.modules.reflection import ReflectionLayer
from tests.integration.conftest import skip_if_no_integration

AGENT = "cognitive-module-integration-test-agent"


@pytest.mark.asyncio
@skip_if_no_integration
async def test_reflection_writes_to_fabric(fabric: HybridMemoryFabric) -> None:
    """ReflectionLayer.process() should persist a ReflectiveMemory."""
    reflection = ReflectionLayer(fabric=fabric, identity=None)

    trace = InteractionTrace(
        agent_id=AGENT,
        session_id="reflect-test-session",
        input_text="How should I handle auth?",
        output_text="Use JWT with short expiry and refresh tokens.",
        assembled_context=AssembledContext(chunks=[], total_tokens=0, query=None),
        latency_ms=320.0,
        tokens_used=80,
        model_id="gpt-4o",
        outcome=OutcomeLabel.SUCCESS,
        surprise_score=0.1,
    )

    result = await reflection.process(trace, existing_self_model=None)
    assert result is not None
    assert 0.0 <= result.reflection_score <= 1.0

    # Verify persistence
    self_model = await fabric.get_self_model(AGENT)
    assert self_model is not None


@pytest.mark.asyncio
@skip_if_no_integration
async def test_dreaming_runs_on_seeded_episodes(fabric: HybridMemoryFabric) -> None:
    """DreamingLayer.run() should complete without error given enough episodes."""
    compression = AbstractionCompressionLayer(fabric)
    dreaming = DreamingLayer(
        fabric=fabric,
        compression_layer=compression,
        replay_batch_size=5,
        min_episodes_before_run=3,
    )

    # Seed 5 episodes
    for i in range(5):
        ep = EpisodicMemory(
            agent_id=AGENT,
            content=f"Episode {i}: Completed subtask {i} with result: success.",
            outcome=EpisodeOutcome(label=OutcomeLabel.SUCCESS, surprise_score=0.2),
            surprise_score=0.2,
            tags=["dreaming-test"],
        )
        await fabric.write(ep)
        dreaming.feed_episode(ep)

    report = await dreaming.run(agent_id=AGENT, triggered_by="integration_test")
    assert report.episodes_replayed >= 0
    assert report.run_duration_ms >= 0


@pytest.mark.asyncio
@skip_if_no_integration
async def test_compression_runs_decay(fabric: HybridMemoryFabric) -> None:
    """AbstractionCompressionLayer.run() should complete without error."""
    compression = AbstractionCompressionLayer(fabric)
    report = await compression.run(
        agent_id=AGENT,
        eviction_threshold=0.05,
        min_cluster_size=2,
    )
    assert report.memories_processed >= 0
