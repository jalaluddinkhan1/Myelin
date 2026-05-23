"""
Dreaming Scheduler — APScheduler AsyncIOScheduler integration.

Runs dreaming consolidation cycles on a configurable cron schedule.
Also supports one-shot delayed triggers for post-failure analysis.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger

from myelin.core.config import DreamingConfig
from myelin.modules.dreaming import DreamingLayer
from myelin.modules.compression import AbstractionCompressionLayer

logger = structlog.get_logger(__name__)


class DreamingScheduler:
    """
    Manages scheduled and triggered dreaming + compression runs.

    Usage:
        scheduler = DreamingScheduler(dreaming_layer, config)
        await scheduler.start(agent_id="my-agent")
        # ... runs automatically per cron schedule ...
        await scheduler.stop()
    """

    def __init__(
        self,
        dreaming_layer: DreamingLayer,
        config: DreamingConfig,
        compression_layer: AbstractionCompressionLayer | None = None,
    ) -> None:
        self._dreaming = dreaming_layer
        self._compression = compression_layer
        self._config = config
        self._scheduler = AsyncIOScheduler(timezone="UTC")
        self._agent_id: str = ""

    async def start(self, agent_id: str) -> None:
        self._agent_id = agent_id

        if self._config.enabled:
            self._scheduler.add_job(
                self._run_dreaming_job,
                trigger=CronTrigger.from_crontab(self._config.cron_schedule),
                id=f"dreaming_{agent_id}",
                name=f"Myelin Dreaming ({agent_id})",
                replace_existing=True,
                misfire_grace_time=3600,
            )
            self._scheduler.start()
            logger.info(
                "dreaming_scheduler.started",
                agent_id=agent_id,
                schedule=self._config.cron_schedule,
            )

    async def stop(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            logger.info("dreaming_scheduler.stopped")

    def trigger_now(self, reason: str = "manual") -> None:
        """Immediately queue a dreaming run (non-blocking)."""
        asyncio.create_task(
            self._run_dreaming_job(triggered_by=reason),
            name=f"dreaming_oneshot_{reason}",
        )

    def trigger_delayed(self, delay_seconds: float, reason: str = "post_failure") -> None:
        """Schedule a one-shot dreaming run after a delay."""
        from datetime import timedelta
        run_at = datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)
        self._scheduler.add_job(
            self._run_dreaming_job,
            trigger=DateTrigger(run_date=run_at),
            kwargs={"triggered_by": reason},
            id=f"dreaming_delayed_{run_at.timestamp():.0f}",
            name=f"Myelin Dreaming delayed ({reason})",
            replace_existing=False,
        )
        logger.info(
            "dreaming_scheduler.delayed_job_queued",
            reason=reason,
            delay_seconds=delay_seconds,
        )

    async def _run_dreaming_job(self, triggered_by: str = "scheduled") -> None:
        try:
            report = await self._dreaming.run(
                agent_id=self._agent_id,
                triggered_by=triggered_by,
            )
            logger.info(
                "dreaming_scheduler.job_complete",
                triggered_by=triggered_by,
                replayed=report.episodes_replayed,
                schemas=report.schemas_extracted,
                duration_ms=round(report.run_duration_ms),
            )
        except Exception as e:
            logger.error("dreaming_scheduler.job_failed", error=str(e), triggered_by=triggered_by)
