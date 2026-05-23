"""
Integration tests for the OpenAI and Anthropic adapters against a live fabric.

These tests verify the full adapter pipeline:
  - Message sanitization
  - Memory retrieval + context injection
  - Post-execution episodic write-back
  - Streaming (if API key is configured)

LLM calls are mocked via monkeypatch to avoid API costs in CI.
The fabric calls are REAL (hitting Qdrant/Neo4j/PostgreSQL).
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from myelin.fabric.fabric import HybridMemoryFabric
from tests.integration.conftest import skip_if_no_integration

AGENT = "adapter-integration-test-agent"
SESSION = "adapter-test-session"


def _fake_openai_response(content: str = "Test response") -> MagicMock:
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    usage = MagicMock()
    usage.total_tokens = 42
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = usage
    return resp


def _fake_anthropic_response(content: str = "Test response") -> MagicMock:
    block = MagicMock()
    block.text = content
    usage = MagicMock()
    usage.input_tokens = 20
    usage.output_tokens = 22
    resp = MagicMock()
    resp.content = [block]
    resp.usage = usage
    return resp


@pytest.mark.asyncio
@skip_if_no_integration
async def test_openai_adapter_write_back(fabric: HybridMemoryFabric) -> None:
    """Adapter should write an episodic memory after each call."""
    from myelin.adapters.openai import MyelinOpenAI

    client = MyelinOpenAI(
        fabric=fabric,
        agent_id=AGENT,
        session_id=SESSION,
    )

    with patch.object(
        client.chat.completions._openai.chat.completions,
        "create",
        new_callable=AsyncMock,
        return_value=_fake_openai_response("Memory test answer"),
    ):
        await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": "What do you remember about our project?"}
            ],
        )

    # Give async write a moment to complete
    import asyncio
    await asyncio.sleep(0.1)

    # Verify the episode was stored
    results = await fabric.query_episodic(AGENT, "project memory", limit=5)
    assert any("Memory test answer" in r.content for r in results)


@pytest.mark.asyncio
@skip_if_no_integration
async def test_anthropic_adapter_write_back(fabric: HybridMemoryFabric) -> None:
    """Anthropic adapter should write an episodic memory after each call."""
    from myelin.adapters.anthropic import MyelinAnthropic

    client = MyelinAnthropic(
        fabric=fabric,
        agent_id=AGENT,
        session_id=SESSION,
    )

    with patch.object(
        client.messages._anthropic.messages,
        "create",
        new_callable=AsyncMock,
        return_value=_fake_anthropic_response("Anthropic memory answer"),
    ):
        await client.messages.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Summarize our last session."}],
        )

    import asyncio
    await asyncio.sleep(0.1)

    results = await fabric.query_episodic(AGENT, "last session summary", limit=5)
    assert any("Anthropic memory answer" in r.content for r in results)


@pytest.mark.asyncio
@skip_if_no_integration
async def test_message_sanitization_rejects_control_chars(
    fabric: HybridMemoryFabric,
) -> None:
    """Adapter must reject messages containing null bytes."""
    from myelin.adapters.openai import MyelinOpenAI
    from myelin.core.validation import sanitize_messages

    with pytest.raises(ValueError, match="control characters"):
        sanitize_messages(
            [{"role": "user", "content": "Hello\x00 world"}]
        )


@pytest.mark.asyncio
@skip_if_no_integration
async def test_memory_context_injected_into_system(fabric: HybridMemoryFabric) -> None:
    """After seeding an episode, the next call should receive memory context."""
    from myelin.core.types import EpisodicMemory, EpisodeOutcome, OutcomeLabel
    from myelin.adapters.openai import MyelinOpenAI

    # Seed a distinctive memory
    seed = EpisodicMemory(
        agent_id=AGENT,
        content="User: Tell me about Project Nexus.\nAssistant: Project Nexus is a stealth AI framework.",
        outcome=EpisodeOutcome(label=OutcomeLabel.SUCCESS),
        tags=["context-injection-test"],
    )
    await fabric.write(seed)

    client = MyelinOpenAI(fabric=fabric, agent_id=AGENT, session_id=SESSION)

    captured_messages: list[Any] = []

    async def fake_create(**kwargs: Any) -> Any:
        captured_messages.extend(kwargs.get("messages", []))
        return _fake_openai_response()

    with patch.object(
        client.chat.completions._openai.chat.completions,
        "create",
        new_callable=AsyncMock,
        side_effect=fake_create,
    ):
        await client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": "What is Project Nexus?"}],
        )

    # The system message should contain the seeded memory
    system_msgs = [m for m in captured_messages if m.get("role") == "system"]
    full_context = " ".join(m.get("content", "") for m in system_msgs)
    assert "Project Nexus" in full_context or "stealth AI" in full_context
