"""
OpenAI Adapter — wraps the OpenAI client with Myelin's cognitive layer.

Drop-in replacement. Any code that calls openai.ChatCompletion works
unchanged but gains persistent memory, episodic logging, and reflective
learning with zero code changes to the host application.

Usage:
    from myelin.adapters.openai import MyelinOpenAI

    client = MyelinOpenAI(fabric=fabric, agent_id="my-agent")
    response = await client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "What did we work on last week?"}]
    )
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import structlog
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk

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
    MemoryType,
    OutcomeLabel,
)
from myelin.fabric.fabric import HybridMemoryFabric

logger = structlog.get_logger(__name__)


class MyelinChatCompletions:
    def __init__(
        self,
        openai_client: AsyncOpenAI,
        fabric: HybridMemoryFabric,
        interceptor: ContextInterceptor,
        assembler: ContextAssembler,
        agent_id: str,
        session_id: str,
        active_goal: str | None,
        max_memory_tokens: int,
    ) -> None:
        self._openai = openai_client
        self._fabric = fabric
        self._interceptor = interceptor
        self._assembler = assembler
        self._agent_id = agent_id
        self._session_id = session_id
        self._active_goal = active_goal
        self._max_memory_tokens = max_memory_tokens

    async def create(
        self,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool = False,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        messages = sanitize_messages(messages)
        user_text = self._extract_last_user_message(messages)
        parsed = self._interceptor.parse(
            user_text or "",
            session_id=self._session_id,
            active_goal=self._active_goal,
        )

        # Retrieve relevant memories
        q = CQLQuery(
            query_text=parsed.intent_summary,
            agent_id=self._agent_id,
            session_id=self._session_id,
            limit=20,
            include_confidence_annotations=True,
        )
        results = await self._fabric.query(q)

        assembled = self._assembler.assemble(results, q)
        memory_prefix = self._assembler.render(assembled)

        augmented_messages = self._inject_memory(messages, memory_prefix)

        start_ms = time.monotonic() * 1000
        if stream:
            return self._stream_with_logging(
                model=model,
                messages=augmented_messages,
                user_text=user_text or "",
                assembled=assembled,
                start_ms=start_ms,
                kwargs=kwargs,
            )

        async with adapter_create_span("openai", model, self._agent_id):
            response: ChatCompletion = await self._openai.chat.completions.create(
                model=model, messages=augmented_messages, stream=False, **kwargs
            )
        latency_ms = time.monotonic() * 1000 - start_ms

        output_text = ""
        if response.choices:
            output_text = response.choices[0].message.content or ""

        await self._post_execution(
            input_text=user_text or "",
            output_text=output_text,
            model_id=model,
            latency_ms=latency_ms,
            tokens_used=response.usage.total_tokens if response.usage else 0,
            assembled_context=assembled,
        )

        return response

    async def _stream_with_logging(
        self,
        model: str,
        messages: list[dict[str, Any]],
        user_text: str,
        assembled: Any,
        start_ms: float,
        kwargs: dict[str, Any],
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Streams chunks and logs the full episode after the stream completes."""
        collected: list[str] = []
        async with await self._openai.chat.completions.create(
            model=model, messages=messages, stream=True, **kwargs
        ) as stream:
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    collected.append(delta)
                yield chunk

        latency_ms = time.monotonic() * 1000 - start_ms
        output_text = "".join(collected)
        await self._post_execution(
            input_text=user_text,
            output_text=output_text,
            model_id=model,
            latency_ms=latency_ms,
            tokens_used=0,  # not available from streaming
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
                tags=["openai", model_id],
                metadata={"model": model_id, "tokens": tokens_used},
            )
            await self._fabric.write(episode)

            trace = InteractionTrace(
                agent_id=self._agent_id,
                session_id=self._session_id,
                input_text=input_text,
                output_text=output_text,
                assembled_context=assembled_context,
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                model_id=model_id,
            )
            logger.info(
                "interaction.logged",
                trace_id=trace.trace_id,
                tokens=tokens_used,
                latency_ms=round(latency_ms, 1),
            )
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

    @staticmethod
    def _inject_memory(
        messages: list[dict[str, Any]], memory_prefix: str
    ) -> list[dict[str, Any]]:
        if not memory_prefix:
            return messages

        augmented = list(messages)
        system_idx = next(
            (i for i, m in enumerate(augmented) if m.get("role") == "system"), None
        )

        if system_idx is not None:
            existing = augmented[system_idx].get("content", "")
            augmented[system_idx] = {
                "role": "system",
                "content": f"{existing}\n\n{memory_prefix}",
            }
        else:
            augmented.insert(0, {"role": "system", "content": memory_prefix})

        return augmented


class MyelinOpenAI:
    """
    OpenAI client wrapper with Myelin cognitive memory.

    Mirrors the openai.AsyncOpenAI interface so it is a drop-in replacement.
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        agent_id: str,
        session_id: str | None = None,
        active_goal: str | None = None,
        max_memory_tokens: int = 2048,
        openai_api_key: str | None = None,
        openai_base_url: str | None = None,
    ) -> None:
        self._fabric = fabric
        self._agent_id = agent_id
        self._session_id = session_id or str(uuid.uuid4())
        self._active_goal = active_goal

        self._openai_client = AsyncOpenAI(
            api_key=openai_api_key,
            base_url=openai_base_url,
        )
        interceptor = ContextInterceptor(agent_id=agent_id, session_id=self._session_id)
        assembler = ContextAssembler(max_tokens=max_memory_tokens)

        self.chat = type("_Chat", (), {})()
        self.chat.completions = MyelinChatCompletions(
            openai_client=self._openai_client,
            fabric=fabric,
            interceptor=interceptor,
            assembler=assembler,
            agent_id=agent_id,
            session_id=self._session_id,
            active_goal=active_goal,
            max_memory_tokens=max_memory_tokens,
        )

    def new_session(self) -> "MyelinOpenAI":
        """Start a new session while keeping the same agent context."""
        return MyelinOpenAI(
            fabric=self._fabric,
            agent_id=self._agent_id,
            active_goal=self._active_goal,
        )
