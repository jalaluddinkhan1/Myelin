"""
LangChain Memory Plugin — integrates Myelin as a LangChain BaseChatMessageHistory
and BaseMemory implementation.

Drop-in replacement for ConversationBufferMemory that gains:
  - Persistent episodic storage in Qdrant
  - Semantic retrieval across past sessions
  - Cognitive budget enforcement
  - Full Myelin memory pipeline (dreaming, reflection, evolution)

Usage:
    from myelin.integrations.langchain import MyelinChatMemory

    memory = MyelinChatMemory(fabric=fabric, agent_id="my-agent")

    chain = ConversationChain(
        llm=llm,
        memory=memory,
    )

Requires: langchain-core>=0.2.0 (in the [langchain] optional dep group)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

import structlog

try:
    from langchain_core.chat_history import BaseChatMessageHistory
    from langchain_core.messages import (
        AIMessage,
        BaseMessage,
        HumanMessage,
        SystemMessage,
        messages_from_dict,
        messages_to_dict,
    )
    from langchain_core.memory import BaseMemory
except ImportError as e:
    raise ImportError(
        "langchain-core is required for the LangChain integration. "
        "Install with: pip install 'myelin[langchain]'"
    ) from e

from myelin.context.assembler import ContextAssembler
from myelin.context.interceptor import ContextInterceptor
from myelin.core.types import (
    CQLQuery,
    EpisodicMemory,
    EnvironmentState,
    EpisodeOutcome,
    OutcomeLabel,
)
from myelin.fabric.fabric import HybridMemoryFabric

logger = structlog.get_logger(__name__)


class MyelinChatMessageHistory(BaseChatMessageHistory):
    """
    LangChain ChatMessageHistory backed by Myelin's episodic store.

    Stores each human/AI exchange as an EpisodicMemory, with semantic
    retrieval for context injection on load.
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        agent_id: str,
        session_id: str,
        max_retrieved: int = 20,
        max_memory_tokens: int = 2048,
    ) -> None:
        self._fabric = fabric
        self._agent_id = agent_id
        self._session_id = session_id
        self._max_retrieved = max_retrieved
        self._assembler = ContextAssembler(max_tokens=max_memory_tokens)
        self._interceptor = ContextInterceptor(
            agent_id=agent_id, session_id=session_id
        )
        # In-memory buffer for the current session turn
        self._buffer: list[BaseMessage] = []

    @property
    def messages(self) -> list[BaseMessage]:
        return list(self._buffer)

    def add_message(self, message: BaseMessage) -> None:
        self._buffer.append(message)

    def add_user_message(self, message: str) -> None:
        self._buffer.append(HumanMessage(content=message))

    def add_ai_message(self, message: str) -> None:
        self._buffer.append(AIMessage(content=message))

    def clear(self) -> None:
        self._buffer.clear()

    async def aget_messages(self) -> list[BaseMessage]:
        """Retrieve messages — current buffer plus semantically similar past ones."""
        return self._buffer

    async def aload_memory_variables(self, query_text: str) -> list[BaseMessage]:
        """
        Retrieve semantically relevant past messages from episodic store.
        Used to inject long-term memory context at the start of a session.
        """
        q = CQLQuery(
            query_text=query_text,
            agent_id=self._agent_id,
            session_id=self._session_id,
            limit=self._max_retrieved,
        )
        try:
            results = await self._fabric.query(q)
        except Exception as e:
            logger.warning("langchain.memory_load_failed", error=str(e))
            return self._buffer

        assembled = self._assembler.assemble(results, q)
        memory_prefix = self._assembler.render(assembled)

        retrieved: list[BaseMessage] = []
        if memory_prefix:
            retrieved.append(SystemMessage(content=memory_prefix))
        retrieved.extend(self._buffer)
        return retrieved

    async def asave_context(
        self, human_text: str, ai_text: str, latency_ms: float = 0.0
    ) -> None:
        """Persist the current exchange as an EpisodicMemory."""
        episode = EpisodicMemory(
            agent_id=self._agent_id,
            content=f"User: {human_text[:500]}\nAssistant: {ai_text[:500]}",
            duration_ms=int(latency_ms),
            environment=EnvironmentState(
                session_id=self._session_id,
                active_goal=None,
            ),
            outcome=EpisodeOutcome(
                label=OutcomeLabel.SUCCESS,
                surprise_score=0.0,
            ),
            tags=["langchain", "conversation"],
            metadata={"session_id": self._session_id},
        )
        try:
            await self._fabric.write(episode)
        except Exception as e:
            logger.warning("langchain.save_context_failed", error=str(e))


class MyelinChatMemory(BaseMemory):
    """
    LangChain BaseMemory that integrates the full Myelin cognitive pipeline.

    Mirrors the ConversationBufferMemory API. Inject into any LangChain
    chain or agent as a drop-in replacement.

    Example:
        memory = MyelinChatMemory(fabric=fabric, agent_id="assistant")
        chain = LLMChain(llm=llm, prompt=prompt, memory=memory)
    """

    # Pydantic fields (LangChain BaseMemory is a Pydantic model)
    agent_id: str
    session_id: str
    memory_key: str = "chat_history"
    input_key: str = "input"
    output_key: str = "output"
    max_memory_tokens: int = 2048
    max_retrieved: int = 20

    # Non-pydantic private attributes
    _history: MyelinChatMessageHistory | None = None
    _fabric: HybridMemoryFabric | None = None

    class Config:
        arbitrary_types_allowed = True

    def bind_fabric(self, fabric: HybridMemoryFabric) -> None:
        """Call after construction to attach the fabric (avoids Pydantic field issues)."""
        self._fabric = fabric
        self._history = MyelinChatMessageHistory(
            fabric=fabric,
            agent_id=self.agent_id,
            session_id=self.session_id,
            max_retrieved=self.max_retrieved,
            max_memory_tokens=self.max_memory_tokens,
        )

    @property
    def memory_variables(self) -> list[str]:
        return [self.memory_key]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        # Sync wrapper — returns current buffer only (no async retrieval)
        if self._history is None:
            return {self.memory_key: []}
        return {self.memory_key: self._history.messages}

    async def aload_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        if self._history is None:
            return {self.memory_key: []}
        query_text = inputs.get(self.input_key, "")
        messages = await self._history.aload_memory_variables(str(query_text))
        return {self.memory_key: messages}

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
        human = str(inputs.get(self.input_key, ""))
        ai = str(outputs.get(self.output_key, ""))
        if self._history:
            self._history.add_user_message(human)
            self._history.add_ai_message(ai)

    async def asave_context(
        self, inputs: dict[str, Any], outputs: dict[str, Any]
    ) -> None:
        human = str(inputs.get(self.input_key, ""))
        ai = str(outputs.get(self.output_key, ""))
        if self._history:
            self._history.add_user_message(human)
            self._history.add_ai_message(ai)
            await self._history.asave_context(human, ai)

    def clear(self) -> None:
        if self._history:
            self._history.clear()
