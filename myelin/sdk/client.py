"""
CognitiveAdapter — the main Myelin SDK entry point.

This is the top-level class that developers instantiate. It provides:
  - High-level memory write/read API
  - LLM client wrappers (OpenAI, Anthropic)
  - Direct fabric access for power users
  - Identity Core management
  - Session management
  - Health checks and observability

Example — minimal:
    adapter = await CognitiveAdapter.create(agent_id="my-agent")
    client = adapter.openai(api_key="sk-...")

    response = await client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "What did we discuss yesterday?"}]
    )

Example — with identity core:
    core, private_key = IdentityCore.create(
        agent_id="research-agent",
        name="Research Assistant",
        purpose="Assist with long-running scientific research",
        core_values=["accuracy", "transparency", "intellectual_honesty"],
        hard_constraints=["never fabricate citations", "always cite sources"],
    )
    core.save("identity.json")

    adapter = await CognitiveAdapter.create(
        agent_id="research-agent",
        identity_core=core,
    )
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import structlog

from myelin.adapters.anthropic import MyelinAnthropic
from myelin.adapters.openai import MyelinOpenAI
from myelin.core.budget import CognitiveBudget
from myelin.core.config import MyelinConfig, get_config
from myelin.core.identity import IdentityCore
from myelin.modules.orchestrator import CognitiveOrchestrator
from myelin.core.types import (
    AnyMemory,
    CQLQuery,
    CQLResult,
    CausalMemory,
    EpisodicMemory,
    EnvironmentState,
    EpisodeOutcome,
    MemoryType,
    OutcomeLabel,
    ProceduralMemory,
    ReflectiveMemory,
    SemanticMemory,
)
from myelin.fabric.fabric import HybridMemoryFabric

logger = structlog.get_logger(__name__)


class CognitiveAdapter:
    """
    The universal cognitive memory adapter.

    One instance per agent. Manages the full cognitive infrastructure:
    fabric, router, budget, identity, and LLM adapters.
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        config: MyelinConfig,
        identity: IdentityCore | None = None,
        session_id: str | None = None,
        orchestrator: CognitiveOrchestrator | None = None,
    ) -> None:
        self._fabric = fabric
        self._config = config
        self._identity = identity
        self._session_id = session_id or str(uuid.uuid4())
        self._orchestrator = orchestrator

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    async def create(
        cls,
        agent_id: str | None = None,
        config: MyelinConfig | None = None,
        identity_core: IdentityCore | None = None,
        identity_core_path: str | None = None,
        session_id: str | None = None,
    ) -> "CognitiveAdapter":
        """
        Create and connect a CognitiveAdapter.

        Loads config from environment variables + .env file unless provided.
        Loads Identity Core from path if identity_core_path provided.
        """
        cfg = config or get_config()
        if agent_id:
            cfg = cfg.model_copy(update={"agent_id": agent_id})

        identity = identity_core
        if identity is None and identity_core_path:
            try:
                identity = IdentityCore.load(identity_core_path)
            except FileNotFoundError:
                logger.warning("identity_core.not_found", path=identity_core_path)

        fabric = HybridMemoryFabric.from_config(cfg)
        await fabric.connect()

        budget = fabric.budget
        router = fabric.router
        orchestrator = CognitiveOrchestrator.from_config(cfg, fabric, router, budget, identity)

        adapter = cls(
            fabric=fabric, config=cfg, identity=identity,
            session_id=session_id, orchestrator=orchestrator,
        )
        logger.info("cognitive_adapter.ready", agent_id=cfg.agent_id)
        return adapter

    @staticmethod
    @asynccontextmanager
    async def session(
        agent_id: str | None = None,
        config: MyelinConfig | None = None,
        identity_core: IdentityCore | None = None,
    ) -> AsyncGenerator["CognitiveAdapter", None]:
        """Async context manager that auto-connects and disconnects."""
        adapter = await CognitiveAdapter.create(
            agent_id=agent_id,
            config=config,
            identity_core=identity_core,
        )
        try:
            yield adapter
        finally:
            await adapter.close()

    async def close(self) -> None:
        if self._orchestrator:
            await self._orchestrator.stop()
        await self._fabric.disconnect()
        logger.info("cognitive_adapter.closed", agent_id=self._config.agent_id)

    # ------------------------------------------------------------------
    # LLM Client Wrappers
    # ------------------------------------------------------------------

    def openai(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        active_goal: str | None = None,
        max_memory_tokens: int = 2048,
    ) -> MyelinOpenAI:
        """Return an OpenAI-compatible client with cognitive memory."""
        return MyelinOpenAI(
            fabric=self._fabric,
            agent_id=self._config.agent_id,
            session_id=self._session_id,
            active_goal=active_goal,
            max_memory_tokens=max_memory_tokens,
            openai_api_key=api_key,
            openai_base_url=base_url,
        )

    def anthropic(
        self,
        api_key: str | None = None,
        active_goal: str | None = None,
        max_memory_tokens: int = 2048,
    ) -> MyelinAnthropic:
        """Return an Anthropic-compatible client with cognitive memory."""
        return MyelinAnthropic(
            fabric=self._fabric,
            agent_id=self._config.agent_id,
            session_id=self._session_id,
            active_goal=active_goal,
            max_memory_tokens=max_memory_tokens,
            anthropic_api_key=api_key,
        )

    # ------------------------------------------------------------------
    # Direct Memory API
    # ------------------------------------------------------------------

    async def remember(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.EPISODIC,
        tags: list[str] | None = None,
        importance: float = 0.5,
    ) -> str:
        """
        High-level API to store a piece of information as a memory.
        Use this for explicit "remember this" operations.
        """
        if memory_type == MemoryType.EPISODIC:
            memory: AnyMemory = EpisodicMemory(
                agent_id=self._config.agent_id,
                content=content,
                tags=tags or [],
                utility_score=importance,
                outcome=EpisodeOutcome(label=OutcomeLabel.SUCCESS),
            )
        elif memory_type == MemoryType.SEMANTIC:
            memory = SemanticMemory(
                agent_id=self._config.agent_id,
                concept=content[:50],
                description=content,
                tags=tags or [],
                confidence=importance,
            )
        else:
            memory = EpisodicMemory(
                agent_id=self._config.agent_id,
                content=content,
                tags=tags or [],
                utility_score=importance,
            )

        memory_id = await self._fabric.write(memory)
        logger.info("memory.stored", memory_id=memory_id, type=memory_type)
        return memory_id

    async def recall(
        self,
        query: str,
        memory_types: list[MemoryType] | None = None,
        limit: int = 10,
    ) -> list[CQLResult]:
        """High-level API to retrieve memories relevant to a query."""
        q = CQLQuery(
            query_text=query,
            agent_id=self._config.agent_id,
            memory_types=memory_types or [],
            limit=limit,
        )
        return await self._fabric.query(q)

    async def forget(self, memory_id: str, memory_type: MemoryType) -> None:
        """Explicitly delete a memory. Also used for GDPR erasure."""
        await self._fabric.delete(memory_id, memory_type)

    async def log_episode(
        self,
        user_input: str,
        agent_output: str,
        outcome: OutcomeLabel = OutcomeLabel.SUCCESS,
        surprise_score: float = 0.0,
        goal_progress_delta: float = 0.0,
        tags: list[str] | None = None,
    ) -> str:
        """Log a completed interaction as an episodic memory."""
        episode = EpisodicMemory(
            agent_id=self._config.agent_id,
            content=f"User: {user_input[:500]}\nAgent: {agent_output[:500]}",
            environment=EnvironmentState(session_id=self._session_id),
            outcome=EpisodeOutcome(
                label=outcome,
                surprise_score=surprise_score,
                goal_progress_delta=goal_progress_delta,
            ),
            tags=tags or [],
            surprise_score=surprise_score,
        )
        return await self._fabric.write(episode)

    async def add_skill(
        self,
        skill_name: str,
        description: str,
        preconditions: list[str] | None = None,
        action_sequence: list[dict[str, Any]] | None = None,
    ) -> str:
        """Register a learned skill in procedural memory."""
        skill = ProceduralMemory(
            agent_id=self._config.agent_id,
            skill_name=skill_name,
            description=description,
            preconditions=preconditions or [],
            action_sequence=action_sequence or [],
        )
        return await self._fabric.write(skill)

    async def reflect(
        self,
        summary: str,
        reflection_score: float = 0.5,
        strategy_deltas: list[str] | None = None,
        source_episode_ids: list[str] | None = None,
    ) -> str:
        """Store a self-reflection as reflective memory."""
        reflection = ReflectiveMemory(
            agent_id=self._config.agent_id,
            reflection_summary=summary,
            reflection_score=reflection_score,
            strategy_deltas=strategy_deltas or [],
            source_episode_ids=source_episode_ids or [],
        )
        return await self._fabric.write(reflection)

    async def add_causal_link(
        self,
        cause_description: str,
        effect_description: str,
        causal_strength: float = 0.8,
    ) -> tuple[str, str]:
        """Add a cause → effect relationship to causal memory."""
        cause = CausalMemory(
            agent_id=self._config.agent_id,
            event_description=cause_description,
        )
        effect = CausalMemory(
            agent_id=self._config.agent_id,
            event_description=effect_description,
        )
        from myelin.core.types import CausalStrength
        cause_id = await self._fabric.write(cause)
        effect.causal_parents = [
            CausalStrength(target_event_id=cause_id, strength=causal_strength)
        ]
        effect_id = await self._fabric.write(effect)
        return cause_id, effect_id

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    async def stats(self) -> dict[str, Any]:
        """Return memory counts, budget utilization, and health status."""
        memory_counts = await self._fabric.count_all(self._config.agent_id)
        health = await self._fabric.health_check()
        budget = self._fabric.budget_utilization()
        return {
            "agent_id": self._config.agent_id,
            "session_id": self._session_id,
            "memory_counts": {k: v for k, v in memory_counts.items()},
            "budget_utilization": budget,
            "store_health": health,
            "identity_loaded": self._identity is not None,
        }

    async def health(self) -> dict[str, bool]:
        return await self._fabric.health_check()

    async def cognitive_health(self) -> dict[str, Any]:
        """Full cognitive health report including module status."""
        if self._orchestrator:
            return await self._orchestrator.get_health(self._config.agent_id)
        return await self.stats()

    async def trigger_dreaming(self) -> None:
        """Manually trigger a dreaming consolidation pass."""
        if self._orchestrator:
            await self._orchestrator.trigger_dreaming(self._config.agent_id)

    async def trigger_compression(self) -> None:
        """Manually trigger an abstraction/compression pass."""
        if self._orchestrator:
            await self._orchestrator.trigger_compression(self._config.agent_id)

    @property
    def orchestrator(self) -> CognitiveOrchestrator | None:
        return self._orchestrator

    # ------------------------------------------------------------------
    # Advanced access
    # ------------------------------------------------------------------

    @property
    def fabric(self) -> HybridMemoryFabric:
        """Direct access to the Memory Fabric for advanced operations."""
        return self._fabric

    @property
    def identity(self) -> IdentityCore | None:
        return self._identity

    @property
    def agent_id(self) -> str:
        return self._config.agent_id

    @property
    def session_id(self) -> str:
        return self._session_id
