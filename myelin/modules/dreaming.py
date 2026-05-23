"""
Dreaming & Simulation Layer — offline memory consolidation.

Biological basis: During slow-wave and REM sleep, the hippocampus replays
recent experiences to the neocortex for consolidation. The brain also runs
forward simulations — preparing for future scenarios.

This layer runs asynchronously in the background (not on the critical path).
It performs:
  1. Experience Replay: Re-process recent episodes through the compression pipeline
  2. Counterfactual Generation: Simulate "what if X instead of Y?" scenarios
  3. Pattern Detection: Identify recurring failure modes across episodes
  4. Schema Extraction: Extract abstract lessons from concrete experiences
  5. Predictive Memory Update: Update world model snapshots from replay insights
  6. Strategy Stress-Testing: Apply simulated adversarial conditions to current plans

Triggers:
  - Scheduled (default: 2am daily via cron)
  - Low system load detection
  - Post-failure events with high surprise score
  - Manual trigger via fabric.modules.dreaming.run()
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import structlog

from myelin.telemetry.tracing import module_span
from myelin.core.types import (
    CQLQuery,
    EpisodicMemory,
    MemoryType,
    OutcomeLabel,
    PredictiveMemory,
    OutcomeDistribution,
    ReflectiveMemory,
    SemanticMemory,
)
from myelin.fabric.fabric import HybridMemoryFabric
from myelin.modules.compression import AbstractionCompressionLayer

logger = structlog.get_logger(__name__)


@dataclass
class DreamingReport:
    agent_id: str
    episodes_replayed: int
    counterfactuals_generated: int
    patterns_detected: int
    predictive_memories_updated: int
    schemas_extracted: int
    run_duration_ms: float
    run_at: datetime
    triggered_by: str = "scheduled"


@dataclass
class FailurePattern:
    pattern_description: str
    episode_ids: list[str]
    frequency: int
    first_seen: datetime
    last_seen: datetime
    suggested_mitigation: str


class ExperienceReplayBuffer:
    """
    Manages a bounded replay buffer of recent significant episodes.
    Prioritizes high-surprise and high-impact experiences for replay.
    """

    def __init__(self, capacity: int = 1000) -> None:
        self._capacity = capacity
        self._buffer: list[EpisodicMemory] = []

    def add(self, episode: EpisodicMemory) -> None:
        self._buffer.append(episode)
        if len(self._buffer) > self._capacity:
            # Evict lowest-salience episode
            self._buffer.sort(key=lambda e: e.surprise_score + e.emotional_salience)
            self._buffer = self._buffer[-self._capacity:]

    def sample(
        self,
        n: int,
        prioritize_failures: bool = True,
        prioritize_surprises: bool = True,
    ) -> list[EpisodicMemory]:
        if not self._buffer:
            return []

        def priority(e: EpisodicMemory) -> float:
            score = e.surprise_score * 2.0 + e.emotional_salience
            if prioritize_failures and e.outcome and e.outcome.label == OutcomeLabel.FAILURE:
                score += 1.5
            return score

        sorted_buffer = sorted(self._buffer, key=priority, reverse=True)
        top_half = sorted_buffer[:max(1, len(sorted_buffer) // 2)]

        # Mix priority + random for diversity
        n_priority = n * 2 // 3
        n_random = n - n_priority
        selected = top_half[:n_priority]
        if n_random > 0 and len(sorted_buffer) > n_priority:
            remainder = sorted_buffer[n_priority:]
            selected += random.sample(remainder, min(n_random, len(remainder)))

        return selected[:n]

    def __len__(self) -> int:
        return len(self._buffer)


class CounterfactualGenerator:
    """
    Generates "what if?" scenarios from past failures.

    For each failure episode:
    - Identify the key decision point
    - Generate plausible alternative actions
    - Estimate outcome under each alternative
    - Store as predictive memories with simulation_confidence < 1.0
    """

    async def generate(
        self,
        episode: EpisodicMemory,
        agent_id: str,
        fabric: HybridMemoryFabric,
    ) -> list[PredictiveMemory]:
        if not episode.outcome or episode.outcome.label != OutcomeLabel.FAILURE:
            return []

        counterfactuals = await self._generate_counterfactuals(episode, fabric, agent_id)

        predictions: list[PredictiveMemory] = []
        for cf_scenario, cf_outcome, confidence in counterfactuals:
            pred = PredictiveMemory(
                agent_id=agent_id,
                scenario_description=f"Counterfactual for: {episode.content[:100]}",
                trigger_conditions=[episode.environment.task or "unknown_task"],
                predicted_outcomes=[
                    OutcomeDistribution(label=cf_outcome, probability=confidence),
                    OutcomeDistribution(label="failure", probability=1.0 - confidence),
                ],
                world_model_snapshot={
                    "original_episode_id": episode.id,
                    "alternative_action": cf_scenario,
                    "original_outcome": episode.outcome.label,
                },
                simulation_confidence=confidence * 0.7,  # discount for being simulated
                reality_grounded=False,
                source_episode_ids=[episode.id],
            )
            predictions.append(pred)

        for pred in predictions:
            try:
                await fabric.write(pred)
            except Exception as e:
                logger.warning("counterfactual.write_failed", error=str(e))

        return predictions

    async def _generate_counterfactuals(
        self,
        episode: EpisodicMemory,
        fabric: HybridMemoryFabric,
        agent_id: str,
    ) -> list[tuple[str, str, float]]:
        """
        Returns list of (alternative_action, predicted_outcome, confidence).

        Phase 2 heuristic implementation. Phase 3 replaces with:
        - LLM-based counterfactual generation
        - World model forward rollout
        """
        content_lower = episode.content.lower()
        counterfactuals: list[tuple[str, str, float]] = []

        if "api" in content_lower or "request" in content_lower:
            counterfactuals.append(
                ("Add retry logic with exponential backoff", "success", 0.78)
            )
            counterfactuals.append(
                ("Add request timeout guard", "partial", 0.55)
            )

        if "timeout" in content_lower:
            counterfactuals.append(
                ("Increase timeout threshold by 2x", "success", 0.65)
            )

        if "memory" in content_lower or "context" in content_lower:
            counterfactuals.append(
                ("Reduce context size before proceeding", "success", 0.70)
            )

        if not counterfactuals:
            counterfactuals.append(
                ("Apply alternative strategy based on similar past successes", "partial", 0.50)
            )

        return counterfactuals[:3]


class PatternDetector:
    """
    Identifies recurring failure patterns across recent episodes.
    """

    def detect(
        self,
        episodes: list[EpisodicMemory],
        lookback_days: int = 30,
    ) -> list[FailurePattern]:
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=lookback_days)

        recent_failures = [
            e for e in episodes
            if e.outcome
            and e.outcome.label == OutcomeLabel.FAILURE
            and e.created_at >= cutoff
        ]

        if len(recent_failures) < 2:
            return []

        # Cluster failures by task context
        task_groups: dict[str, list[EpisodicMemory]] = {}
        for episode in recent_failures:
            key = episode.environment.task or "unknown"
            task_groups.setdefault(key, []).append(episode)

        patterns: list[FailurePattern] = []
        for task, episodes_in_task in task_groups.items():
            if len(episodes_in_task) < 2:
                continue

            timestamps = sorted(e.created_at for e in episodes_in_task)
            pattern = FailurePattern(
                pattern_description=f"Recurring failure on task: {task}",
                episode_ids=[e.id for e in episodes_in_task],
                frequency=len(episodes_in_task),
                first_seen=timestamps[0],
                last_seen=timestamps[-1],
                suggested_mitigation=(
                    f"Review procedural memory for '{task}' tasks. "
                    "Consider adding explicit pre-execution checks."
                ),
            )
            patterns.append(pattern)

        patterns.sort(key=lambda p: p.frequency, reverse=True)
        return patterns[:10]


class DreamingLayer:
    """
    The offline cognitive consolidation engine.

    Runs asynchronously, never on the critical path.
    Coordinates replay, counterfactual generation, pattern detection,
    and schema extraction into a single consolidation pass.
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        compression_layer: AbstractionCompressionLayer | None = None,
        replay_batch_size: int = 32,
        min_episodes_before_run: int = 10,
    ) -> None:
        self._fabric = fabric
        self._compression = compression_layer or AbstractionCompressionLayer(fabric)
        self._replay_batch_size = replay_batch_size
        self._min_episodes = min_episodes_before_run
        self._replay_buffer = ExperienceReplayBuffer(capacity=1000)
        self._counterfactual_gen = CounterfactualGenerator()
        self._pattern_detector = PatternDetector()
        self._running = False

    def feed_episode(self, episode: EpisodicMemory) -> None:
        """Feed a completed episode into the replay buffer."""
        self._replay_buffer.add(episode)

    async def run(
        self,
        agent_id: str,
        triggered_by: str = "scheduled",
    ) -> DreamingReport:
        """
        Execute a full dreaming consolidation cycle.
        Should be called asynchronously during low-load periods.
        """
        if self._running:
            logger.warning("dreaming.already_running", agent_id=agent_id)
            return DreamingReport(
                agent_id=agent_id,
                episodes_replayed=0,
                counterfactuals_generated=0,
                patterns_detected=0,
                predictive_memories_updated=0,
                schemas_extracted=0,
                run_duration_ms=0.0,
                run_at=datetime.now(timezone.utc),
                triggered_by=triggered_by,
            )

        self._running = True
        start = datetime.now(timezone.utc)

        logger.info("dreaming.starting", agent_id=agent_id, trigger=triggered_by)
        async with module_span("dreaming", agent_id) as span:
            span.set_attribute("myelin.dreaming.triggered_by", triggered_by)
            report = await self._run_cycle(agent_id, triggered_by, start)
        self._running = False
        return report

    async def _run_cycle(
        self,
        agent_id: str,
        triggered_by: str,
        start: datetime,
    ) -> "DreamingReport":

        # 1. Fetch recent episodes
        q = CQLQuery(
            agent_id=agent_id,
            memory_types=[MemoryType.EPISODIC],
            limit=200,
            time_window_hours=168.0,  # last 7 days
        )
        results = await self._fabric.query(q)
        recent_episodes = [r.memory for r in results if isinstance(r.memory, EpisodicMemory)]

        if len(recent_episodes) < self._min_episodes:
            logger.info(
                "dreaming.skipped_insufficient_data",
                agent_id=agent_id,
                have=len(recent_episodes),
                need=self._min_episodes,
            )
            return DreamingReport(
                agent_id=agent_id,
                episodes_replayed=0,
                counterfactuals_generated=0,
                patterns_detected=0,
                predictive_memories_updated=0,
                schemas_extracted=0,
                run_duration_ms=0.0,
                run_at=start,
                triggered_by=triggered_by,
            )

        # Populate replay buffer
        for ep in recent_episodes:
            self.feed_episode(ep)

        # 2. Sample high-priority episodes for replay
        replay_batch = self._replay_buffer.sample(
            self._replay_batch_size,
            prioritize_failures=True,
            prioritize_surprises=True,
        )
        episodes_replayed = len(replay_batch)

        # 3. Generate counterfactuals for failures
        failure_episodes = [
            e for e in replay_batch
            if e.outcome and e.outcome.label == OutcomeLabel.FAILURE
        ]
        cf_tasks = [
            self._counterfactual_gen.generate(ep, agent_id, self._fabric)
            for ep in failure_episodes[:5]  # limit to 5 failures per cycle
        ]
        cf_results = await asyncio.gather(*cf_tasks, return_exceptions=True)
        counterfactuals_generated = sum(
            len(r) for r in cf_results if isinstance(r, list)
        )

        # 4. Detect patterns
        patterns = self._pattern_detector.detect(recent_episodes)
        patterns_detected = len(patterns)

        # 5. Store patterns as semantic memory (schemas)
        schemas_extracted = 0
        for pattern in patterns[:3]:
            schema = SemanticMemory(
                agent_id=agent_id,
                concept=f"failure_pattern:{pattern.pattern_description[:50]}",
                description=(
                    f"{pattern.pattern_description}. "
                    f"Frequency: {pattern.frequency}. "
                    f"Mitigation: {pattern.suggested_mitigation}"
                ),
                source_episode_ids=pattern.episode_ids[:10],
                confidence=min(0.9, 0.5 + pattern.frequency * 0.1),
                tags=["failure_pattern", "dreaming_extracted"],
            )
            try:
                await self._fabric.write(schema)
                schemas_extracted += 1
            except Exception:
                pass

        # 6. Run compression pass (Ebbinghaus decay + abstraction)
        compression_report = await self._compression.run(
            agent_id=agent_id,
            eviction_threshold=0.1,
            min_cluster_size=3,
        )

        duration_ms = (datetime.now(timezone.utc) - start).total_seconds() * 1000

        report = DreamingReport(
            agent_id=agent_id,
            episodes_replayed=episodes_replayed,
            counterfactuals_generated=counterfactuals_generated,
            patterns_detected=patterns_detected,
            predictive_memories_updated=compression_report.concepts_created,
            schemas_extracted=schemas_extracted,
            run_duration_ms=duration_ms,
            run_at=start,
            triggered_by=triggered_by,
        )

        logger.info(
            "dreaming.complete",
            agent_id=agent_id,
            replayed=episodes_replayed,
            counterfactuals=counterfactuals_generated,
            patterns=patterns_detected,
            schemas=schemas_extracted,
            duration_ms=round(duration_ms),
        )
        return report

    async def run_background(self, agent_id: str) -> None:
        """Fire-and-forget dreaming run — logs but doesn't raise."""
        try:
            await self.run(agent_id, triggered_by="background")
        except Exception as e:
            logger.error("dreaming.background_run_failed", error=str(e), agent_id=agent_id)
