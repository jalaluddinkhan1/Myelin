"""
Cognitive Orchestrator — ties all higher-order modules to the SDK lifecycle.

The Orchestrator:
  1. Wires Reflection → Evolution → Dreaming into a single post-execution pipeline
  2. Manages background task scheduling
  3. Provides a single trigger point for all cognitive modules
  4. Ensures modules run in the right order with proper error isolation

This is what turns separate modules into a unified cognitive system.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import structlog

from myelin.core.config import MyelinConfig, DreamingConfig, ReflectionConfig
from myelin.core.identity import IdentityCore
from myelin.core.types import EpisodicMemory, InteractionTrace, MemoryType, OutcomeLabel
from myelin.fabric.fabric import HybridMemoryFabric
from myelin.modules.compression import AbstractionCompressionLayer
from myelin.modules.dreaming import DreamingLayer
from myelin.modules.evolution import AdaptiveCognitionEvolutionLayer
from myelin.modules.health import MemoryHealthMonitor
from myelin.modules.reflection import ReflectionLayer
from myelin.modules.scheduler import DreamingScheduler
from myelin.router.router import MemoryRouter
from myelin.core.budget import CognitiveBudget

logger = structlog.get_logger(__name__)


class CognitiveOrchestrator:
    """
    The master coordinator of Myelin's higher-order cognitive modules.

    Usage:
        orchestrator = CognitiveOrchestrator.from_config(config, fabric, router, budget)
        await orchestrator.start()

        # After each interaction:
        await orchestrator.post_interaction(trace)

        # Shutdown:
        await orchestrator.stop()
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        router: MemoryRouter,
        budget: CognitiveBudget,
        reflection_layer: ReflectionLayer,
        compression_layer: AbstractionCompressionLayer,
        dreaming_layer: DreamingLayer,
        evolution_layer: AdaptiveCognitionEvolutionLayer,
        health_monitor: MemoryHealthMonitor,
        dreaming_config: DreamingConfig,
        reflection_config: ReflectionConfig,
    ) -> None:
        self._fabric = fabric
        self._router = router
        self._budget = budget
        self._reflection = reflection_layer
        self._compression = compression_layer
        self._dreaming = dreaming_layer
        self._evolution = evolution_layer
        self._health = health_monitor
        self._dreaming_config = dreaming_config
        self._reflection_config = reflection_config

        self._scheduler = DreamingScheduler(dreaming_layer, dreaming_config, compression_layer)
        self._background_tasks: list[asyncio.Task] = []  # type: ignore[type-arg]
        self._interaction_count: int = 0
        self._evolution_interval: int = 50

    @classmethod
    def from_config(
        cls,
        config: MyelinConfig,
        fabric: HybridMemoryFabric,
        router: MemoryRouter,
        budget: CognitiveBudget,
        identity: IdentityCore | None = None,
    ) -> "CognitiveOrchestrator":
        reflection = ReflectionLayer(
            fabric=fabric,
            identity=identity,
            adversarial_mode=config.reflection.adversarial_reflection,
            surprise_threshold=config.reflection.surprise_threshold,
        )
        compression = AbstractionCompressionLayer(fabric)
        dreaming = DreamingLayer(
            fabric=fabric,
            compression_layer=compression,
            replay_batch_size=config.dreaming.replay_batch_size,
            min_episodes_before_run=config.dreaming.min_episodes_before_run,
        )
        evolution = AdaptiveCognitionEvolutionLayer(
            fabric=fabric,
            router=router,
            budget=budget,
        )
        health = MemoryHealthMonitor(fabric, router, budget)

        return cls(
            fabric=fabric,
            router=router,
            budget=budget,
            reflection_layer=reflection,
            compression_layer=compression,
            dreaming_layer=dreaming,
            evolution_layer=evolution,
            health_monitor=health,
            dreaming_config=config.dreaming,
            reflection_config=config.reflection,
        )

    async def start(self, agent_id: str) -> None:
        """Start background tasks (health monitoring, scheduled dreaming)."""
        await self._scheduler.start(agent_id)
        health_task = asyncio.create_task(
            self._health.run_continuous(agent_id, interval_seconds=60.0),
            name="myelin_health_monitor",
        )
        self._background_tasks.append(health_task)
        logger.info("orchestrator.started", agent_id=agent_id)

    async def stop(self) -> None:
        """Cancel all background tasks and scheduler."""
        await self._scheduler.stop()
        for task in self._background_tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._background_tasks.clear()
        logger.info("orchestrator.stopped")

    async def post_interaction(
        self,
        trace: InteractionTrace,
        run_reflection: bool = True,
    ) -> None:
        """
        Execute the post-interaction cognitive pipeline asynchronously.
        This runs AFTER the LLM response has been returned to the user
        — never on the critical path.
        """
        self._interaction_count += 1

        # Always feed the dreaming buffer
        if trace.assembled_context:
            # Create episodic trace from interaction
            episode = EpisodicMemory(
                agent_id=trace.agent_id,
                content=f"User: {trace.input_text[:200]}\nAgent: {trace.output_text[:200]}",
                emotional_salience=trace.surprise_score,
                surprise_score=trace.surprise_score,
            )
            self._dreaming.feed_episode(episode)

        # Run reflection if enabled and conditions met
        should_reflect = (
            run_reflection
            and self._reflection_config.enabled
            and (
                trace.outcome == OutcomeLabel.FAILURE
                and self._reflection_config.trigger_on_failure
                or trace.surprise_score >= self._reflection_config.surprise_threshold
                or self._interaction_count % 10 == 0  # periodic
            )
        )

        if should_reflect:
            asyncio.create_task(
                self._run_reflection_safely(trace),
                name=f"reflection_{trace.trace_id[:8]}",
            )

        # Run evolution periodically
        if self._interaction_count % self._evolution_interval == 0:
            asyncio.create_task(
                self._run_evolution_safely(trace.agent_id),
                name="myelin_evolution",
            )

        # Trigger dreaming after failures or high-surprise events
        if trace.outcome == OutcomeLabel.FAILURE or trace.surprise_score > 0.8:
            if self._dreaming_config.enabled:
                self._scheduler.trigger_delayed(300.0, reason="post_failure")

    async def trigger_dreaming(self, agent_id: str) -> None:
        """Manually trigger a dreaming pass."""
        await self._dreaming.run(agent_id, triggered_by="manual")

    async def trigger_compression(self, agent_id: str) -> None:
        """Manually trigger a compression pass."""
        await self._compression.run(agent_id)

    async def get_health(self, agent_id: str) -> dict[str, Any]:
        report = await self._health.check(agent_id)
        return report.to_dict()

    # ------------------------------------------------------------------
    # Safe wrappers (don't let module failures crash the system)
    # ------------------------------------------------------------------

    async def _run_reflection_safely(self, trace: InteractionTrace) -> None:
        try:
            existing_self_model = await self._fabric.get_self_model(trace.agent_id)
            result = await self._reflection.process(trace, existing_self_model)

            # Feed retrieval quality signals to evolution
            if trace.assembled_context:
                for chunk in trace.assembled_context.chunks:
                    was_useful = trace.outcome in (OutcomeLabel.SUCCESS, OutcomeLabel.PARTIAL)
                    self._evolution.record_retrieval_outcome(
                        memory_id=chunk.memory_id,
                        memory_type=chunk.memory_type,
                        was_useful=was_useful,
                        outcome=str(trace.outcome),
                    )
        except Exception as e:
            logger.error("orchestrator.reflection_failed", error=str(e), trace_id=trace.trace_id)

    async def _run_evolution_safely(self, agent_id: str) -> None:
        try:
            await self._evolution.evolve(agent_id)
        except Exception as e:
            logger.error("orchestrator.evolution_failed", error=str(e), agent_id=agent_id)
