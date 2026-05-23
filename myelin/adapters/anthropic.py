"""
Anthropic Adapter — wraps the Anthropic client with Myelin's cognitive layer.

Usage:
    from myelin.adapters.anthropic import MyelinAnthropic

    client = MyelinAnthropic(fabric=fabric, agent_id="my-agent")
    response = await client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Summarize what we built yesterday."}]
    )
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import structlog
from anthropic import AsyncAnthropic
from anthropic.types import Message

from myelin.context.assembler import ContextAssembler
from myelin.context.interceptor import ContextInterceptor
from myelin.core.validation import sanitize_messages
from myelin.telemetry.tracing import adapter_create_span
from myelin.core.types import (
    CQLQuery,
    EpisodicMemory,
    EnvironmentState,
    EpisodeOutcome,
    InteractionTrace,
    OutcomeLabel,
)
from myelin.fabric.fabric import HybridMemoryFabric

logger = structlog.get_logger(__name__)


class MyelinMessages:
    def __init__(
        self,
        anthropic_client: AsyncAnthropic,
        fabric: HybridMemoryFabric,
        interceptor: ContextInterceptor,
        assembler: ContextAssembler,
        agent_id: str,
        session_id: str,
        active_goal: str | None,
    ) -> None:
        self._anthropic = anthropic_client
        self._fabric = fabric
        self._interceptor = interceptor
        self._assembler = assembler
        self._agent_id = agent_id
        self._session_id = session_id
        self._active_goal = active_goal

    async def create(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        system: str | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> "Message | AsyncIterator[Any]":
        messages = sanitize_messages(messages)
        user_text = self._extract_last_user_message(messages)
        parsed = self._interceptor.parse(
            user_text or "",
            session_id=self._session_id,
            active_goal=self._active_goal,
        )

        q = CQLQuery(
            query_text=parsed.intent_summary,
            agent_id=self._agent_id,
            session_id=self._session_id,
            limit=20,
        )
        results = await self._fabric.query(q)
        assembled = self._assembler.assemble(results, q)
        memory_prefix = self._assembler.render(assembled)

        augmented_system = (
            f"{system}\n\n{memory_prefix}" if system else memory_prefix
        ) or None

        start_ms = time.monotonic() * 1000

        if stream:
            return self._stream_with_logging(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                system=augmented_system or "",
                user_text=user_text or "",
                assembled=assembled,
                start_ms=start_ms,
                kwargs=kwargs,
            )  # returns async generator

        async with adapter_create_span("anthropic", model, self._agent_id):
            response: Message = await self._anthropic.messages.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                system=augmented_system or "",
                **kwargs,
            )
        latency_ms = time.monotonic() * 1000 - start_ms

        output_text = ""
        for block in response.content:
            if hasattr(block, "text"):
                output_text = block.text
                break

        await self._post_execution(
            input_text=user_text or "",
            output_text=output_text,
            model_id=model,
            latency_ms=latency_ms,
            tokens_used=(response.usage.input_tokens + response.usage.output_tokens),
            assembled_context=assembled,
        )

        return response

    async def _stream_with_logging(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        system: str,
        user_text: str,
        assembled: Any,
        start_ms: float,
        kwargs: dict[str, Any],
    ) -> AsyncIterator[Any]:
        """Async generator that streams text chunks and logs the episode after completion."""
        collected: list[str] = []
        input_tokens = 0
        output_tokens = 0

        async with self._anthropic.messages.stream(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            system=system,
            **kwargs,
        ) as stream:
            async for text in stream.text_stream:
                collected.append(text)
                yield text

            # Capture token counts from the final message if available
            try:
                final_message = await stream.get_final_message()
                input_tokens = final_message.usage.input_tokens
                output_tokens = final_message.usage.output_tokens
            except Exception:
                pass

        latency_ms = time.monotonic() * 1000 - start_ms
        await self._post_execution(
            input_text=user_text,
            output_text="".join(collected),
            model_id=model,
            latency_ms=latency_ms,
            tokens_used=input_tokens + output_tokens,
            assembled_context=assembled,
        )

    async def _post_execution(
        self,
        input_text: str,
        output_text: str,
        model_id: str,
        latency_ms: float,
        tokens_used: int,
        assembled_context: Any,
    ) -> None:
        try:
            episode = EpisodicMemory(
                agent_id=self._agent_id,
                content=f"User: {input_text[:500]}\nAssistant: {output_text[:500]}",
                duration_ms=int(latency_ms),
                environment=EnvironmentState(
                    session_id=self._session_id,
                    active_goal=self._active_goal,
                ),
                outcome=EpisodeOutcome(
                    label=OutcomeLabel.SUCCESS,
                    surprise_score=0.0,
                ),
                tags=["anthropic", model_id],
                metadata={"model": model_id, "tokens": tokens_used},
            )
            await self._fabric.write(episode)
        except Exception as e:
            logger.warning("post_execution.failed", error=str(e))

    @staticmethod
    def _extract_last_user_message(messages: list[dict[str, Any]]) -> str | None:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            return part.get("text", "")
        return None


class MyelinAnthropic:
    """
    Anthropic client wrapper with Myelin cognitive memory.
    Drop-in replacement for anthropic.AsyncAnthropic.
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        agent_id: str,
        session_id: str | None = None,
        active_goal: str | None = None,
        max_memory_tokens: int = 2048,
        anthropic_api_key: str | None = None,
    ) -> None:
        self._fabric = fabric
        self._agent_id = agent_id
        self._session_id = session_id or str(uuid.uuid4())
        self._active_goal = active_goal

        self._anthropic_client = AsyncAnthropic(api_key=anthropic_api_key)
        interceptor = ContextInterceptor(agent_id=agent_id, session_id=self._session_id)
        assembler = ContextAssembler(max_tokens=max_memory_tokens)

        self.messages = MyelinMessages(
            anthropic_client=self._anthropic_client,
            fabric=fabric,
            interceptor=interceptor,
            assembler=assembler,
            agent_id=agent_id,
            session_id=self._session_id,
            active_goal=active_goal,
        )
