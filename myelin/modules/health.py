"""
Memory Health Monitor — observability, diagnostics, and alerting.

Provides:
  - Per-store health checks (connectivity, latency)
  - Cognitive budget utilization gauges
  - Memory quality metrics (avg score, type distribution, decay histogram)
  - Semantic drift summary
  - Router weight snapshots
  - Exportable health report (JSON / dict)

Designed to integrate with Prometheus, Grafana, or any observability stack
via OpenTelemetry metrics. Runs lightweight checks every N seconds in background.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import structlog

from myelin.core.budget import CognitiveBudget
from myelin.core.types import CQLQuery, MemoryType
from myelin.fabric.fabric import HybridMemoryFabric
from myelin.router.router import MemoryRouter

logger = structlog.get_logger(__name__)


@dataclass
class StoreHealth:
    memory_type: str
    is_healthy: bool
    latency_ms: float
    memory_count: int


@dataclass
class RouterHealth:
    weights: dict[str, float]
    buffer_depth: int


@dataclass
class BudgetHealth:
    memory_utilization: float
    context_token_utilization: float
    simulation_queue_utilization: float
    active_memories: int
    context_tokens_used: int


@dataclass
class MemoryQualityMetrics:
    agent_id: str
    total_memories: int
    type_distribution: dict[str, int]
    avg_confidence: float
    avg_utility_score: float
    low_decay_count: int  # memories with decay_value < 0.2


@dataclass
class HealthReport:
    agent_id: str
    timestamp: str
    overall_healthy: bool
    store_health: list[StoreHealth]
    budget: BudgetHealth
    router: RouterHealth
    quality: MemoryQualityMetrics
    drift_alerts_count: int
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemoryHealthMonitor:
    """
    Collects and reports on the health of the entire Myelin cognitive system.
    """

    def __init__(
        self,
        fabric: HybridMemoryFabric,
        router: MemoryRouter,
        budget: CognitiveBudget,
    ) -> None:
        self._fabric = fabric
        self._router = router
        self._budget = budget
        self._last_drift_count: int = 0

    async def check(self, agent_id: str) -> HealthReport:
        """Run a full health check and return a HealthReport."""
        store_health = await self._check_stores(agent_id)
        budget_health = self._check_budget()
        router_health = self._check_router()
        quality = await self._measure_quality(agent_id)
        warnings = self._generate_warnings(store_health, budget_health, quality)

        overall = all(s.is_healthy for s in store_health)

        return HealthReport(
            agent_id=agent_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            overall_healthy=overall,
            store_health=store_health,
            budget=budget_health,
            router=router_health,
            quality=quality,
            drift_alerts_count=self._last_drift_count,
            warnings=warnings,
        )

    async def run_continuous(
        self,
        agent_id: str,
        interval_seconds: float = 60.0,
    ) -> None:
        """Continuous background health monitoring. Run as asyncio task."""
        logger.info("health_monitor.starting", agent_id=agent_id, interval=interval_seconds)
        while True:
            try:
                report = await self.check(agent_id)
                if not report.overall_healthy:
                    logger.error(
                        "health_monitor.unhealthy",
                        agent_id=agent_id,
                        warnings=report.warnings,
                    )
                elif report.warnings:
                    logger.warning(
                        "health_monitor.warnings",
                        agent_id=agent_id,
                        warnings=report.warnings,
                    )
                else:
                    logger.debug("health_monitor.healthy", agent_id=agent_id)

                self._emit_metrics(report)
            except Exception as e:
                logger.error("health_monitor.check_failed", error=str(e))

            await asyncio.sleep(interval_seconds)

    # ------------------------------------------------------------------
    # Internal checks
    # ------------------------------------------------------------------

    async def _check_stores(self, agent_id: str) -> list[StoreHealth]:
        results: list[StoreHealth] = []
        for mem_type, store in self._fabric._stores.items():
            start = time.monotonic()
            try:
                healthy = await asyncio.wait_for(store.health_check(), timeout=5.0)
                latency_ms = (time.monotonic() - start) * 1000
                count = await asyncio.wait_for(store.count(agent_id), timeout=5.0)
            except Exception as e:
                logger.warning("store_health_check_failed", store=mem_type, error=str(e))
                healthy = False
                latency_ms = -1.0
                count = -1

            results.append(StoreHealth(
                memory_type=str(mem_type),
                is_healthy=healthy,
                latency_ms=round(latency_ms, 2),
                memory_count=count,
            ))
        return results

    def _check_budget(self) -> BudgetHealth:
        snap = self._budget.snapshot()
        util = self._budget.utilization()
        return BudgetHealth(
            memory_utilization=round(util["memory"], 4),
            context_token_utilization=round(util["context_tokens"], 4),
            simulation_queue_utilization=round(util["simulation_queue"], 4),
            active_memories=snap.active_memories,
            context_tokens_used=snap.context_tokens_used,
        )

    def _check_router(self) -> RouterHealth:
        return RouterHealth(
            weights={k: round(v, 5) for k, v in self._router.weights_dict().items()},
            buffer_depth=len(self._router._weight_update_buffer),
        )

    async def _measure_quality(self, agent_id: str) -> MemoryQualityMetrics:
        total = 0
        type_dist: dict[str, int] = {}
        confidence_sum = 0.0
        utility_sum = 0.0
        low_decay = 0

        for mem_type, store in self._fabric._stores.items():
            try:
                count = await store.count(agent_id)
                type_dist[str(mem_type)] = count
                total += count
            except Exception:
                type_dist[str(mem_type)] = 0

        # Sample episodic memories for quality metrics
        try:
            q = CQLQuery(
                agent_id=agent_id,
                memory_types=[MemoryType.EPISODIC],
                limit=50,
            )
            results = await self._fabric.query(q)
            from myelin.core.types import EpisodicMemory
            for r in results:
                m = r.memory
                confidence_sum += m.confidence
                utility_sum += m.utility_score
                if isinstance(m, EpisodicMemory) and m.decay_value < 0.2:
                    low_decay += 1
            sample_n = len(results) or 1
        except Exception:
            sample_n = 1

        return MemoryQualityMetrics(
            agent_id=agent_id,
            total_memories=total,
            type_distribution=type_dist,
            avg_confidence=round(confidence_sum / sample_n, 4),
            avg_utility_score=round(utility_sum / sample_n, 4),
            low_decay_count=low_decay,
        )

    def _generate_warnings(
        self,
        store_health: list[StoreHealth],
        budget: BudgetHealth,
        quality: MemoryQualityMetrics,
    ) -> list[str]:
        warnings: list[str] = []

        for sh in store_health:
            if not sh.is_healthy:
                warnings.append(f"Store {sh.memory_type} is unhealthy")
            if sh.latency_ms > 500:
                warnings.append(f"Store {sh.memory_type} latency high: {sh.latency_ms:.0f}ms")

        if budget.memory_utilization > 0.85:
            warnings.append(
                f"Memory budget at {budget.memory_utilization:.0%} — trigger compression"
            )

        if quality.avg_confidence < 0.4:
            warnings.append("Low average memory confidence — consider re-abstraction pass")

        if quality.low_decay_count > 50:
            warnings.append(
                f"{quality.low_decay_count} memories near expiry — run dreaming/eviction pass"
            )

        if self._last_drift_count > 0:
            warnings.append(f"{self._last_drift_count} semantic drift alerts pending review")

        return warnings

    def _emit_metrics(self, report: HealthReport) -> None:
        """
        Emit metrics to OpenTelemetry (or log them as structured events).
        In production: replace log calls with OTEL Counter/Gauge instruments.
        """
        logger.info(
            "health_metrics",
            agent_id=report.agent_id,
            total_memories=report.quality.total_memories,
            memory_utilization=report.budget.memory_utilization,
            healthy=report.overall_healthy,
            warning_count=len(report.warnings),
        )
