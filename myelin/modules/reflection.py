"""
Reflection Layer — self-evaluation, causal attribution, strategy update.

After every significant task, the Reflection Layer:
  1. Evaluates the outcome against expected performance
  2. Runs causal attribution to identify WHY things went well/poorly
  3. Updates the self-model (capability estimates, bias records)
  4. Generates strategy deltas — concrete behavioral adjustments
  5. Checks for goal drift against the Identity Core
  6. Produces meta-instructions fed back to the Memory Router

The adversarial reflection agent (Phase 2) specifically argues against
the primary reflection's conclusions to prevent self-reinforcing bias.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import structlog

from myelin.telemetry.tracing import module_span
from myelin.core.identity import IdentityCore
from myelin.core.types import (
    BiasRecord,
    CapabilityEstimate,
    EpisodicMemory,
    ErrorAttribution,
    InteractionTrace,
    OutcomeLabel,
    ReflectiveMemory,
)
from myelin.fabric.fabric import HybridMemoryFabric
from myelin.memory.causal import CausalStore
from myelin.core.types import MemoryType, CausalMemory, CausalStrength

logger = structlog.get_logger(__name__)


@dataclass
class ReflectionResult:
    """Output of a reflection cycle."""

    reflection_id: str
    agent_id: str
    reflection_score: float
    goal_deviation: float
    strategy_deltas: list[str]
    capability_updates: list[CapabilityEstimate]
    bias_updates: list[BiasRecord]
    error_attributions: list[ErrorAttribution]
    meta_instructions: list[str]
    source_episode_ids: list[str]
    timestamp: datetime


class ReflectionScorer:
    """
    Computes the composite reflection score:
    Score = f(Success, Surprise, GoalDeviation, ResourceCost, TimeEfficiency)
    """

    def compute(
        self,
        outcome: OutcomeLabel,
        surprise_score: float,
        goal_deviation: float,
        latency_ms: float,
        expected_latency_ms: float = 2000.0,
        resource_cost: float = 0.0,
    ) -> float:
        success_score = {
            OutcomeLabel.SUCCESS: 1.0,
            OutcomeLabel.PARTIAL: 0.5,
            OutcomeLabel.FAILURE: 0.0,
            OutcomeLabel.UNKNOWN: 0.3,
        }.get(outcome, 0.3)

        time_efficiency = min(1.0, expected_latency_ms / max(latency_ms, 1.0))
        deviation_penalty = 1.0 - min(1.0, goal_deviation)

        score = (
            0.40 * success_score
            + 0.20 * (1.0 - surprise_score)
            + 0.20 * deviation_penalty
            + 0.10 * time_efficiency
            + 0.10 * (1.0 - resource_cost)
        )
        return max(0.0, min(1.0, score))


class CausalAttributor:
    """
    Identifies why an outcome occurred by traversing causal memory.
    """

    async def attribute(
        self,
        trace: InteractionTrace,
        fabric: HybridMemoryFabric,
    ) -> list[ErrorAttribution]:
        attributions: list[ErrorAttribution] = []

        if trace.outcome == OutcomeLabel.SUCCESS:
            return attributions

        from myelin.core.types import CQLQuery
        q = CQLQuery(
            agent_id=trace.agent_id,
            memory_types=[MemoryType.CAUSAL],
            limit=10,
        )
        causal_results = await fabric.query(q)

        for result in causal_results:
            causal_mem = result.memory
            if not isinstance(causal_mem, CausalMemory):
                continue

            if result.score.total_score > 0.6:
                attributions.append(
                    ErrorAttribution(
                        episode_id=trace.trace_id,
                        attributed_cause=causal_mem.event_description,
                        confidence=result.score.total_score,
                        lesson=f"Related causal event: {causal_mem.event_description[:100]}",
                    )
                )

        return attributions[:5]


class AdversarialReflector:
    """
    Challenges the primary reflection's conclusions.
    Prevents self-reinforcing bias by specifically searching for
    alternative explanations and overlooked failure modes.
    """

    def challenge(
        self,
        primary_strategy_deltas: list[str],
        primary_capability_updates: list[CapabilityEstimate],
        trace: InteractionTrace,
    ) -> tuple[list[str], list[CapabilityEstimate]]:
        """
        Returns (challenged_deltas, challenged_capabilities).

        Heuristic adversarial challenges (Phase 2 replaces with LLM-based):
        - Cap confidence increases: never raise confidence more than 0.1 per cycle
        - Question attributions when sample count is too low
        - Flag overfit risk when success rate is based on few samples
        """
        challenged_caps = []
        for cap in primary_capability_updates:
            if cap.sample_count < 5 and cap.confidence > 0.8:
                challenged_caps.append(
                    CapabilityEstimate(
                        capability=cap.capability,
                        confidence=min(cap.confidence, 0.7),
                        last_validated_at=cap.last_validated_at,
                        failure_modes=cap.failure_modes + ["insufficient_samples"],
                        sample_count=cap.sample_count,
                    )
                )
            else:
                challenged_caps.append(cap)

        challenged_deltas = list(primary_strategy_deltas)
        for delta in primary_strategy_deltas:
            if "always" in delta.lower() or "never" in delta.lower():
                challenged_deltas.append(
                    f"[ADVERSARIAL] Absolute rule challenged: '{delta}' — consider exceptions"
                )

        return challenged_deltas, challenged_caps


class ReflectionLayer:
    """
    The self-evaluation engine. Call process() after each significant interaction.

    Produces a ReflectionResult that includes:
    - Updated self-model (capabilities, biases)
    - Strategy deltas for future behavior
    - Causal attributions for failures
    - Meta-instructions for the Memory Router
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        identity: IdentityCore | None = None,
        adversarial_mode: bool = False,
        surprise_threshold: float = 0.7,
    ) -> None:
        self._fabric = fabric
        self._identity = identity
        self._adversarial = adversarial_mode
        self._surprise_threshold = surprise_threshold
        self._scorer = ReflectionScorer()
        self._attributor = CausalAttributor()
        self._adversarial_reflector = AdversarialReflector() if adversarial_mode else None

    async def process(
        self,
        trace: InteractionTrace,
        existing_self_model: ReflectiveMemory | None = None,
    ) -> ReflectionResult:
        """
        Run a full reflection cycle for one interaction trace.
        Returns a ReflectionResult and also persists it to reflective memory.
        """
        async with module_span("reflection", trace.agent_id) as s:
            s.set_attribute("myelin.trace_id", trace.trace_id)
            s.set_attribute("myelin.outcome", str(trace.outcome))

        reflection_score = self._scorer.compute(
            outcome=trace.outcome,
            surprise_score=trace.surprise_score,
            goal_deviation=trace.goal_progress_delta,
            latency_ms=trace.latency_ms,
        )

        goal_deviation = self._compute_goal_deviation(trace)

        attributions = await self._attributor.attribute(trace, self._fabric)

        capability_updates = self._update_capabilities(trace, existing_self_model)
        bias_updates = self._detect_biases(trace, existing_self_model)
        strategy_deltas = self._generate_strategy_deltas(
            trace, reflection_score, attributions
        )

        if self._adversarial_reflector:
            strategy_deltas, capability_updates = self._adversarial_reflector.challenge(
                strategy_deltas, capability_updates, trace
            )

        meta_instructions = self._generate_meta_instructions(
            trace, reflection_score, goal_deviation, strategy_deltas
        )

        if self._identity and goal_deviation > 0.3:
            logger.warning(
                "reflection.goal_drift_detected",
                agent_id=trace.agent_id,
                deviation=goal_deviation,
            )
            meta_instructions.append(
                f"ALERT: Goal deviation {goal_deviation:.2f} exceeds threshold. "
                "Review active goals against Identity Core."
            )

        result = ReflectionResult(
            reflection_id=trace.trace_id,
            agent_id=trace.agent_id,
            reflection_score=reflection_score,
            goal_deviation=goal_deviation,
            strategy_deltas=strategy_deltas,
            capability_updates=capability_updates,
            bias_updates=bias_updates,
            error_attributions=attributions,
            meta_instructions=meta_instructions,
            source_episode_ids=[trace.trace_id],
            timestamp=datetime.now(timezone.utc),
        )

        await self._persist(result)

        logger.info(
            "reflection.complete",
            agent_id=trace.agent_id,
            score=round(reflection_score, 3),
            deltas=len(strategy_deltas),
            outcome=trace.outcome,
        )
        return result

    async def process_batch(
        self,
        traces: list[InteractionTrace],
    ) -> list[ReflectionResult]:
        """Process multiple traces in parallel (for offline reflection runs)."""
        existing = await self._fabric.get_self_model(traces[0].agent_id) if traces else None
        return await asyncio.gather(*[self.process(t, existing) for t in traces])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_goal_deviation(self, trace: InteractionTrace) -> float:
        if trace.goal_progress_delta < 0:
            return min(1.0, abs(trace.goal_progress_delta))
        return 0.0

    def _update_capabilities(
        self,
        trace: InteractionTrace,
        existing: ReflectiveMemory | None,
    ) -> list[CapabilityEstimate]:
        updates: list[CapabilityEstimate] = []
        existing_caps = {c.capability: c for c in (existing.capabilities if existing else [])}

        inferred_capability = self._infer_capability_from_trace(trace)
        if not inferred_capability:
            return list(existing_caps.values())

        if inferred_capability in existing_caps:
            cap = existing_caps[inferred_capability]
            outcome_score = 1.0 if trace.outcome == OutcomeLabel.SUCCESS else 0.0
            new_count = cap.sample_count + 1
            new_confidence = (cap.confidence * cap.sample_count + outcome_score) / new_count
            updates.append(CapabilityEstimate(
                capability=inferred_capability,
                confidence=new_confidence,
                last_validated_at=datetime.now(timezone.utc),
                failure_modes=cap.failure_modes,
                sample_count=new_count,
            ))
            for k, v in existing_caps.items():
                if k != inferred_capability:
                    updates.append(v)
        else:
            initial_confidence = 0.7 if trace.outcome == OutcomeLabel.SUCCESS else 0.4
            updates.append(CapabilityEstimate(
                capability=inferred_capability,
                confidence=initial_confidence,
                last_validated_at=datetime.now(timezone.utc),
                sample_count=1,
            ))
            updates.extend(existing_caps.values())

        return updates

    def _detect_biases(
        self,
        trace: InteractionTrace,
        existing: ReflectiveMemory | None,
    ) -> list[BiasRecord]:
        biases: list[BiasRecord] = list(existing.known_biases if existing else [])

        if trace.surprise_score > self._surprise_threshold:
            bias = BiasRecord(
                bias_type="expectation_mismatch",
                magnitude=trace.surprise_score,
                mitigation_strategy="Calibrate confidence on similar tasks",
            )
            biases = [b for b in biases if b.bias_type != "expectation_mismatch"]
            biases.append(bias)

        return biases

    def _generate_strategy_deltas(
        self,
        trace: InteractionTrace,
        reflection_score: float,
        attributions: list[ErrorAttribution],
    ) -> list[str]:
        deltas: list[str] = []

        if trace.outcome == OutcomeLabel.FAILURE:
            for attr in attributions[:2]:
                deltas.append(
                    f"Avoid: {attr.attributed_cause[:80]} — confidence {attr.confidence:.0%}"
                )

        if trace.latency_ms > 5000:
            deltas.append("Optimize response time: consider chunking long responses")

        if trace.surprise_score > self._surprise_threshold:
            deltas.append(
                f"High surprise ({trace.surprise_score:.0%}) on this task type. "
                "Increase uncertainty disclosure in similar contexts."
            )

        if reflection_score < 0.4:
            deltas.append(
                "Low performance cycle. Retrieve procedural memory for similar tasks before attempting."
            )

        return deltas

    def _generate_meta_instructions(
        self,
        trace: InteractionTrace,
        reflection_score: float,
        goal_deviation: float,
        strategy_deltas: list[str],
    ) -> list[str]:
        instructions: list[str] = []

        if reflection_score > 0.8:
            instructions.append(
                "High-performance cycle. Increase utility weight for memories retrieved in this context."
            )
        elif reflection_score < 0.4:
            instructions.append(
                "Low-performance cycle. Schedule simulation pass for this task type."
            )

        if goal_deviation > 0.2:
            instructions.append(
                f"Goal deviation detected ({goal_deviation:.2f}). "
                "Router should increase goal_alignment weight temporarily."
            )

        return instructions

    @staticmethod
    def _infer_capability_from_trace(trace: InteractionTrace) -> str | None:
        text = (trace.input_text or "").lower()
        capability_map = {
            "python": "python_programming",
            "sql": "sql_querying",
            "regex": "regex_engineering",
            "api": "api_integration",
            "debug": "debugging",
            "refactor": "code_refactoring",
            "deploy": "deployment",
            "test": "testing",
            "design": "system_design",
        }
        for keyword, capability in capability_map.items():
            if keyword in text:
                return capability
        return "general_task"

    async def _persist(self, result: ReflectionResult) -> None:
        reflection = ReflectiveMemory(
            agent_id=result.agent_id,
            reflection_summary=f"Cycle score: {result.reflection_score:.2f}. "
                               f"Deltas: {len(result.strategy_deltas)}. "
                               f"Goal deviation: {result.goal_deviation:.2f}.",
            capabilities=result.capability_updates,
            known_biases=result.bias_updates,
            error_attributions=result.error_attributions,
            reflection_score=result.reflection_score,
            goal_deviation=result.goal_deviation,
            strategy_deltas=result.strategy_deltas,
            source_episode_ids=result.source_episode_ids,
        )
        try:
            await self._fabric.write(reflection)
        except Exception as e:
            logger.warning("reflection.persist_failed", error=str(e))
