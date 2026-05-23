"""Cognitive Budget — resource envelope that bounds memory compute and storage."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import Lock

import structlog

from myelin.core.config import CognitiveBudgetConfig

logger = structlog.get_logger(__name__)


@dataclass
class BudgetSnapshot:
    active_memories: int
    context_tokens_used: int
    simulation_queue_depth: int
    timestamp: float = field(default_factory=time.monotonic)


class CognitiveBudget:
    """
    Thread-safe resource governor.

    All memory operations check the budget before executing.
    When budgets are exceeded, lower-priority operations are deferred
    or rejected rather than causing unbounded resource consumption.
    """

    def __init__(self, config: CognitiveBudgetConfig) -> None:
        self._config = config
        self._active_memories: int = 0
        self._context_tokens_used: int = 0
        self._simulation_queue_depth: int = 0
        self._lock = Lock()

    # ------------------------------------------------------------------
    # Active memory budget
    # ------------------------------------------------------------------

    def can_admit_memory(self) -> bool:
        with self._lock:
            return self._active_memories < self._config.max_active_memories

    def admit_memory(self) -> bool:
        with self._lock:
            if self._active_memories >= self._config.max_active_memories:
                logger.warning(
                    "cognitive_budget.memory_limit_reached",
                    active=self._active_memories,
                    limit=self._config.max_active_memories,
                )
                return False
            self._active_memories += 1
            return True

    def release_memory(self, count: int = 1) -> None:
        with self._lock:
            self._active_memories = max(0, self._active_memories - count)

    # ------------------------------------------------------------------
    # Context token budget
    # ------------------------------------------------------------------

    def remaining_context_tokens(self) -> int:
        with self._lock:
            return max(0, self._config.max_context_tokens - self._context_tokens_used)

    def consume_context_tokens(self, tokens: int) -> bool:
        with self._lock:
            if self._context_tokens_used + tokens > self._config.max_context_tokens:
                return False
            self._context_tokens_used += tokens
            return True

    def reset_context(self) -> None:
        with self._lock:
            self._context_tokens_used = 0

    # ------------------------------------------------------------------
    # Simulation queue budget
    # ------------------------------------------------------------------

    def can_queue_simulation(self) -> bool:
        with self._lock:
            return self._simulation_queue_depth < self._config.simulation_queue_size

    def enqueue_simulation(self) -> bool:
        with self._lock:
            if self._simulation_queue_depth >= self._config.simulation_queue_size:
                return False
            self._simulation_queue_depth += 1
            return True

    def dequeue_simulation(self) -> None:
        with self._lock:
            self._simulation_queue_depth = max(0, self._simulation_queue_depth - 1)

    # ------------------------------------------------------------------
    # Thresholds
    # ------------------------------------------------------------------

    @property
    def compression_threshold(self) -> float:
        return self._config.compression_threshold

    @property
    def eviction_threshold(self) -> float:
        return self._config.eviction_threshold

    @property
    def max_retrieved_per_query(self) -> int:
        return self._config.max_retrieved_per_query

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            return BudgetSnapshot(
                active_memories=self._active_memories,
                context_tokens_used=self._context_tokens_used,
                simulation_queue_depth=self._simulation_queue_depth,
            )

    def utilization(self) -> dict[str, float]:
        snap = self.snapshot()
        return {
            "memory": snap.active_memories / self._config.max_active_memories,
            "context_tokens": snap.context_tokens_used / self._config.max_context_tokens,
            "simulation_queue": snap.simulation_queue_depth / self._config.simulation_queue_size,
        }
