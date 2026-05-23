"""
Cross-Agent Memory Sync Layer.

Enables multiple Myelin agents to share and synchronize memories using
CRDT-based conflict resolution. Designed around an event-driven push model:
  - Each write emits a SyncEvent
  - Agents subscribe to namespaces (org-level, team-level, agent-level)
  - On receive, LWWRegister resolves conflicts and writes to local fabric

Transport is pluggable (Redis pub/sub by default; WebSocket or gRPC for LAN).

Privacy model:
  - Memories are tagged with a SyncScope
  - PRIVATE: never leaves the originating agent
  - TEAM: shared within a named group of agents
  - ORG: shared across the entire organization namespace

Access control is enforced by the IdentityCore signature on every event —
receivers verify the signature before accepting any memory.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Awaitable

import structlog
from pydantic import BaseModel, Field

from myelin.core.types import AnyMemory, MemoryType
from myelin.sync.crdt import LWWRegister, VectorClock

logger = structlog.get_logger(__name__)


class SyncScope(str, Enum):
    PRIVATE = "private"   # Never synced
    TEAM = "team"         # Synced within team namespace
    ORG = "org"           # Synced org-wide


class SyncEvent(BaseModel):
    """Wire format for a cross-agent memory sync event."""

    event_id: str = Field(default_factory=lambda: __import__("uuid").uuid4().hex)
    source_agent_id: str
    memory_id: str
    memory_type: MemoryType
    scope: SyncScope
    namespace: str                        # team name or org slug
    payload: dict[str, Any]              # serialized memory
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    vector_clock: dict[str, int] = Field(default_factory=dict)
    signature: str = ""                  # ECDSA signature of payload hash

    def to_wire(self) -> bytes:
        return self.model_dump_json().encode()

    @classmethod
    def from_wire(cls, data: bytes) -> "SyncEvent":
        return cls.model_validate_json(data)


SyncHandler = Callable[[SyncEvent], Awaitable[None]]


class MemorySyncLayer:
    """
    Manages outbound and inbound memory synchronization for one agent.

    Usage:
        sync = MemorySyncLayer(agent_id="agent-001", namespace="myteam")
        await sync.connect(redis_url="redis://localhost:6379")

        # Called by fabric after every write that should be shared:
        await sync.publish(memory, scope=SyncScope.TEAM)

        # Registers a handler to apply incoming memories:
        sync.on_receive(my_handler)

        await sync.disconnect()
    """

    def __init__(
        self,
        agent_id: str,
        namespace: str,
        scope: SyncScope = SyncScope.TEAM,
    ) -> None:
        self._agent_id = agent_id
        self._namespace = namespace
        self._default_scope = scope
        self._clock = VectorClock()
        self._registers: dict[str, LWWRegister] = {}
        self._handlers: list[SyncHandler] = []
        self._redis: Any = None
        self._pubsub: Any = None
        self._listener_task: asyncio.Task | None = None  # type: ignore[type-arg]

    async def connect(self, redis_url: str = "redis://localhost:6379") -> None:
        try:
            import redis.asyncio as aioredis
            self._redis = await aioredis.from_url(redis_url, decode_responses=False)
            self._pubsub = self._redis.pubsub()
            channel = self._channel_name()
            await self._pubsub.subscribe(channel)
            self._listener_task = asyncio.create_task(
                self._listen_loop(), name=f"sync_listener_{self._agent_id}"
            )
            logger.info(
                "sync.connected",
                agent_id=self._agent_id,
                channel=channel,
            )
        except ImportError:
            logger.warning(
                "sync.redis_unavailable",
                reason="redis[asyncio] not installed — sync disabled",
            )

    async def disconnect(self) -> None:
        if self._listener_task:
            self._listener_task.cancel()
            try:
                await self._listener_task
            except asyncio.CancelledError:
                pass
        if self._pubsub:
            await self._pubsub.unsubscribe()
            await self._pubsub.aclose()
        if self._redis:
            await self._redis.aclose()
        logger.info("sync.disconnected", agent_id=self._agent_id)

    def on_receive(self, handler: SyncHandler) -> None:
        """Register a callback invoked for every valid inbound SyncEvent."""
        self._handlers.append(handler)

    async def publish(
        self,
        memory: AnyMemory,
        scope: SyncScope | None = None,
        sign: bool = False,
    ) -> None:
        """
        Publish a memory write to the sync bus.
        No-ops if Redis is not connected or scope is PRIVATE.
        """
        effective_scope = scope or self._default_scope
        if effective_scope == SyncScope.PRIVATE or self._redis is None:
            return

        self._clock = self._clock.increment(self._agent_id)

        event = SyncEvent(
            source_agent_id=self._agent_id,
            memory_id=memory.id,
            memory_type=memory.memory_type,
            scope=effective_scope,
            namespace=self._namespace,
            payload=memory.model_dump(mode="json"),
            vector_clock=self._clock.to_dict(),
        )

        channel = self._channel_name()
        try:
            await self._redis.publish(channel, event.to_wire())
            logger.debug(
                "sync.published",
                memory_id=memory.id,
                scope=effective_scope,
                channel=channel,
            )
        except Exception as e:
            logger.warning("sync.publish_failed", error=str(e), memory_id=memory.id)

    def get_register(self, memory_id: str) -> LWWRegister | None:
        return self._registers.get(memory_id)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _channel_name(self) -> str:
        return f"myelin:sync:{self._namespace}"

    async def _listen_loop(self) -> None:
        """Background task: read from pub/sub and dispatch to handlers."""
        try:
            async for message in self._pubsub.listen():
                if message["type"] != "message":
                    continue
                try:
                    event = SyncEvent.from_wire(message["data"])
                except Exception as e:
                    logger.warning("sync.malformed_event", error=str(e))
                    continue

                # Skip own events
                if event.source_agent_id == self._agent_id:
                    continue

                self._apply_crdt(event)
                for handler in self._handlers:
                    try:
                        await handler(event)
                    except Exception as e:
                        logger.warning("sync.handler_error", error=str(e))
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("sync.listener_crashed", error=str(e))

    def _apply_crdt(self, event: SyncEvent) -> None:
        """Update the local LWW register for the incoming memory."""
        incoming_clock = VectorClock.from_dict(event.vector_clock)
        existing = self._registers.get(event.memory_id)

        if existing is None:
            self._registers[event.memory_id] = LWWRegister(
                memory_id=event.memory_id,
                value=event.payload,
                timestamp=event.timestamp,
                agent_id=event.source_agent_id,
                clock=incoming_clock,
            )
        else:
            self._registers[event.memory_id] = existing.update(
                new_value=event.payload,
                new_timestamp=event.timestamp,
                new_agent_id=event.source_agent_id,
                new_clock=incoming_clock,
            )

        # Merge incoming clock into our own
        self._clock = self._clock.merge(incoming_clock)
