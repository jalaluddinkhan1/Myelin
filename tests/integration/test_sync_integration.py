"""
Integration tests for the cross-agent sync layer against live Redis.

Two agents publish and receive memories via the shared Redis pub/sub bus.
"""

from __future__ import annotations

import asyncio

import pytest

from myelin.core.types import EpisodicMemory, EpisodeOutcome, OutcomeLabel
from myelin.sync.sync import MemorySyncLayer, SyncEvent, SyncScope
from tests.integration.conftest import skip_if_no_integration

REDIS_URL = "redis://localhost:6379"
NAMESPACE = "integration-test-team"


@pytest.mark.asyncio
@skip_if_no_integration
async def test_publish_receive_roundtrip() -> None:
    """Agent B should receive a memory published by Agent A."""
    agent_a = MemorySyncLayer("agent-a", namespace=NAMESPACE, scope=SyncScope.TEAM)
    agent_b = MemorySyncLayer("agent-b", namespace=NAMESPACE, scope=SyncScope.TEAM)

    received: list[SyncEvent] = []

    async def handler(event: SyncEvent) -> None:
        received.append(event)

    agent_b.on_receive(handler)

    await agent_a.connect(redis_url=REDIS_URL)
    await agent_b.connect(redis_url=REDIS_URL)

    # Give subscribers a moment to register
    await asyncio.sleep(0.1)

    ep = EpisodicMemory(
        agent_id="agent-a",
        content="Agent A completed the shared task.",
        outcome=EpisodeOutcome(label=OutcomeLabel.SUCCESS),
        tags=["sync-test"],
    )
    await agent_a.publish(ep, scope=SyncScope.TEAM)

    # Allow pub/sub delivery
    await asyncio.sleep(0.3)

    await agent_a.disconnect()
    await agent_b.disconnect()

    assert len(received) >= 1
    assert received[0].memory_id == ep.id
    assert received[0].source_agent_id == "agent-a"


@pytest.mark.asyncio
@skip_if_no_integration
async def test_private_scope_not_published() -> None:
    """PRIVATE scope memories must never leave the originating agent."""
    agent = MemorySyncLayer("agent-private", namespace=NAMESPACE)
    await agent.connect(redis_url=REDIS_URL)

    received: list[SyncEvent] = []

    listener = MemorySyncLayer("agent-listener", namespace=NAMESPACE)
    listener.on_receive(lambda e: received.append(e))
    await listener.connect(redis_url=REDIS_URL)

    await asyncio.sleep(0.1)

    ep = EpisodicMemory(
        agent_id="agent-private",
        content="Secret private memory.",
        tags=["private-test"],
    )
    await agent.publish(ep, scope=SyncScope.PRIVATE)

    await asyncio.sleep(0.2)

    await agent.disconnect()
    await listener.disconnect()

    # Listener should have received nothing
    assert len(received) == 0


@pytest.mark.asyncio
@skip_if_no_integration
async def test_crdt_conflict_resolution() -> None:
    """Later timestamp should win in LWW conflict resolution."""
    from datetime import datetime, timezone, timedelta
    from myelin.sync.crdt import LWWRegister, VectorClock

    t1 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    t2 = t1 + timedelta(seconds=1)

    reg = LWWRegister(
        memory_id="mem-1",
        value={"content": "older"},
        timestamp=t1,
        agent_id="agent-x",
        clock=VectorClock({"agent-x": 1}),
    )
    updated = reg.update(
        new_value={"content": "newer"},
        new_timestamp=t2,
        new_agent_id="agent-y",
        new_clock=VectorClock({"agent-y": 1}),
    )

    assert updated.value == {"content": "newer"}
    assert updated.agent_id == "agent-y"
    # Clock should be merged
    assert updated.clock.counters.get("agent-x") == 1
    assert updated.clock.counters.get("agent-y") == 1
