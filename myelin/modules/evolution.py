"""
Adaptive Cognitive Evolution Layer — the system that improves itself.

The Evolution Layer continuously:
  1. Monitors retrieval quality (did retrieved memories help or hurt?)
  2. Updates routing weights based on empirical performance (online learning)
  3. Adjusts compression thresholds per domain
  4. Detects and alerts on semantic drift
  5. Triggers architectural changes when patterns demand them (spawn/merge nodes)

This is how Myelin gets smarter about its own cognition over time.
Not just learning about the world — learning about how to learn.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import structlog

from myelin.core.budget import CognitiveBudget
from myelin.core.config import RouterConfig
from myelin.core.types import (
    MemoryType,
    RouterWeights,
    CQLQuery,
    SemanticMemory,
)
from myelin.fabric.fabric import HybridMemoryFabric
from myelin.router.router import MemoryRouter

logger = structlog.get_logger(__name__)


@dataclass
class DriftAlert:
    memory_id: str
    memory_type: MemoryType
    drift_magnitude: float
    concept: str
    detected_at: datetime


@dataclass
class EvolutionReport:
    agent_id: str
    weight_updates: dict[str, float]
    drift_alerts: list[DriftAlert]
    threshold_adjustments: dict[str, float]
    run_at: datetime


class RetrievalQualityMonitor:
    """
    Tracks whether retrieved memories contributed to task success.

    Maintained in-memory (not persisted) — evolves within a session.
    After enough samples, quality signals drive weight updates.
    """

    def __init__(self) -> None:
        self._signals: list[dict[str, Any]] = []

    def record(
        self,
        memory_id: str,
        memory_type: MemoryType,
        was_useful: bool,
        outcome: str,
    ) -> None:
        self._signals.append({
            "memory_id": memory_id,
            "memory_type": memory_type,
            "was_useful": was_useful,
            "outcome": outcome,
            "timestamp": datetime.now(timezone.utc),
        })
        if len(self._signals) > 10000:
            self._signals = self._signals[-5000:]

    def quality_by_type(self) -> dict[MemoryType, float]:
        """Returns success rate of retrieval per memory type."""
        type_counts: dict[MemoryType, list[bool]] = {}
        for signal in self._signals:
            mt = signal["memory_type"]
            type_counts.setdefault(mt, []).append(signal["was_useful"])

        return {
            mt: sum(usages) / len(usages)
            for mt, usages in type_counts.items()
            if usages
        }

    def clear(self) -> None:
        self._signals.clear()


class WeightEvolver:
    """
    Updates router weights based on empirical retrieval quality.

    Uses a simple gradient-free hill-climbing approach:
    - If memory type X has high utility, increase its weight contribution
    - If memory type X is consistently unhelpful, reduce its weight
    - Constrain weights to remain normalized (sum ≈ 1.0)
    """

    def __init__(self, learning_rate: float = 0.005) -> None:
        self._lr = learning_rate

    def update(
        self,
        weights: RouterWeights,
        quality_by_type: dict[MemoryType, float],
        baseline_quality: float = 0.5,
    ) -> tuple[RouterWeights, dict[str, float]]:
        """
        Returns (updated_weights, delta_dict).
        Deltas show how much each weight changed.
        """
        deltas: dict[str, float] = {}

        episodic_q = quality_by_type.get(MemoryType.EPISODIC, baseline_quality)
        semantic_q = quality_by_type.get(MemoryType.SEMANTIC, baseline_quality)
        procedural_q = quality_by_type.get(MemoryType.PROCEDURAL, baseline_quality)
        reflective_q = quality_by_type.get(MemoryType.REFLECTIVE, baseline_quality)

        # Recency weight: increase if episodic retrieval is working
        old_alpha = weights.alpha
        weights.alpha = float(max(0.05, min(0.5,
            weights.alpha + self._lr * (episodic_q - baseline_quality)
        )))
        deltas["alpha"] = weights.alpha - old_alpha

        # Utility (semantic similarity) weight: driven by semantic quality
        old_beta = weights.beta
        weights.beta = float(max(0.05, min(0.5,
            weights.beta + self._lr * (semantic_q - baseline_quality)
        )))
        deltas["beta"] = weights.beta - old_beta

        # Goal alignment: increase if reflective memory helps
        old_zeta = weights.zeta
        weights.zeta = float(max(0.05, min(0.4,
            weights.zeta + self._lr * (reflective_q - baseline_quality)
        )))
        deltas["zeta"] = weights.zeta - old_zeta

        # Renormalize to prevent weight explosion
        weight_sum = (
            weights.alpha + weights.beta + weights.gamma + weights.delta
            + weights.zeta + weights.eta + weights.theta
        )
        if weight_sum > 0:
            scale = 1.0 / weight_sum
            weights.alpha = float(weights.alpha * scale)
            weights.beta = float(weights.beta * scale)
            weights.gamma = float(weights.gamma * scale)
            weights.delta = float(weights.delta * scale)
            weights.zeta = float(weights.zeta * scale)
            weights.eta = float(weights.eta * scale)
            weights.theta = float(weights.theta * scale)

        logger.info(
            "weight_evolver.updated",
            deltas={k: round(v, 5) for k, v in deltas.items()},
            new_weights=weights.model_dump(),
        )
        return weights, deltas


class SemanticDriftDetector:
    """
    Monitors semantic memory for concept drift.

    Drift occurs when a concept's embedding has shifted significantly
    from its original representation — indicating that the stored
    understanding no longer matches the current knowledge state.

    Detected drift triggers:
    - Alert to the Evolution Layer
    - Optional: version the drifted concept
    - Optional: schedule re-abstraction from source episodes
    """

    def __init__(self, drift_threshold: float = 0.15) -> None:
        self._threshold = drift_threshold
        self._baselines: dict[str, list[float]] = {}  # concept_id → original embedding

    def register_baseline(self, concept_id: str, embedding: list[float]) -> None:
        """Store the original embedding for a concept when first created."""
        if concept_id not in self._baselines:
            self._baselines[concept_id] = list(embedding)

    async def scan(
        self,
        agent_id: str,
        fabric: HybridMemoryFabric,
    ) -> list[DriftAlert]:
        """Scan all semantic memories for drift from their baselines."""
        import numpy as np

        q = CQLQuery(
            agent_id=agent_id,
            memory_types=[MemoryType.SEMANTIC],
            limit=200,
        )
        results = await fabric.query(q)
        alerts: list[DriftAlert] = []

        for result in results:
            memory = result.memory
            if not isinstance(memory, SemanticMemory):
                continue
            if not memory.embedding:
                continue
            if memory.id not in self._baselines:
                self._baselines[memory.id] = list(memory.embedding)
                continue

            baseline = np.array(self._baselines[memory.id], dtype=np.float32)
            current = np.array(memory.embedding, dtype=np.float32)

            b_norm = np.linalg.norm(baseline)
            c_norm = np.linalg.norm(current)
            if b_norm < 1e-9 or c_norm < 1e-9:
                continue

            similarity = float(np.dot(baseline / b_norm, current / c_norm))
            drift = 1.0 - similarity

            if drift > self._threshold:
                alerts.append(DriftAlert(
                    memory_id=memory.id,
                    memory_type=MemoryType.SEMANTIC,
                    drift_magnitude=drift,
                    concept=memory.concept,
                    detected_at=datetime.now(timezone.utc),
                ))
                logger.warning(
                    "drift_detector.drift_detected",
                    concept=memory.concept,
                    drift=round(drift, 4),
                    memory_id=memory.id,
                )

        return alerts


class AdaptiveCognitionEvolutionLayer:
    """
    Orchestrates all adaptive self-improvement processes.

    Runs periodically (after reflection cycles, or on schedule).
    Combines retrieval quality monitoring, weight evolution, and drift detection.
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        router: MemoryRouter,
        budget: CognitiveBudget,
        learning_rate: float = 0.005,
        drift_threshold: float = 0.15,
    ) -> None:
        self._fabric = fabric
        self._router = router
        self._budget = budget
        self._quality_monitor = RetrievalQualityMonitor()
        self._weight_evolver = WeightEvolver(learning_rate)
        self._drift_detector = SemanticDriftDetector(drift_threshold)

    def record_retrieval_outcome(
        self,
        memory_id: str,
        memory_type: MemoryType,
        was_useful: bool,
        outcome: str = "unknown",
    ) -> None:
        """Call this after each interaction to track retrieval quality."""
        self._quality_monitor.record(memory_id, memory_type, was_useful, outcome)

    async def evolve(
        self,
        agent_id: str,
        min_samples: int = 20,
    ) -> EvolutionReport:
        """
        Run one evolution cycle:
        1. Update routing weights from quality signals
        2. Scan for semantic drift
        3. Adjust cognitive budget thresholds if needed
        """
        logger.info("evolution.starting", agent_id=agent_id)

        quality_by_type = self._quality_monitor.quality_by_type()
        weight_deltas: dict[str, float] = {}

        sample_count = sum(
            len([s for s in self._quality_monitor._signals if s["memory_type"] == mt])
            for mt in quality_by_type
        )

        if sample_count >= min_samples:
            updated_weights, weight_deltas = self._weight_evolver.update(
                self._router.weights,
                quality_by_type,
            )
            self._quality_monitor.clear()
        else:
            logger.info(
                "evolution.insufficient_samples",
                have=sample_count,
                need=min_samples,
            )

        drift_alerts = await self._drift_detector.scan(agent_id, self._fabric)

        threshold_adjustments = self._adjust_thresholds(quality_by_type)

        report = EvolutionReport(
            agent_id=agent_id,
            weight_updates=weight_deltas,
            drift_alerts=drift_alerts,
            threshold_adjustments=threshold_adjustments,
            run_at=datetime.now(timezone.utc),
        )

        logger.info(
            "evolution.complete",
            agent_id=agent_id,
            weight_changes=len(weight_deltas),
            drift_alerts=len(drift_alerts),
        )
        return report

    def _adjust_thresholds(
        self,
        quality_by_type: dict[MemoryType, float],
    ) -> dict[str, float]:
        adjustments: dict[str, float] = {}

        avg_quality = (
            sum(quality_by_type.values()) / len(quality_by_type)
            if quality_by_type else 0.5
        )

        current_budget = self._budget.snapshot()

        # If average quality is high, we can be more aggressive with compression
        if avg_quality > 0.75 and current_budget.active_memories > 400:
            new_threshold = min(0.5, self._budget.compression_threshold + 0.05)
            self._budget._config.compression_threshold = new_threshold
            adjustments["compression_threshold"] = new_threshold

        # If average quality is low, relax eviction to retain more context
        if avg_quality < 0.35:
            new_threshold = max(0.05, self._budget.eviction_threshold - 0.02)
            self._budget._config.eviction_threshold = new_threshold
            adjustments["eviction_threshold"] = new_threshold

        return adjustments
