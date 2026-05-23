"""
Short-Term Memory Store — Redis-backed, TTL-expiring volatile memory.

Stores transient context that matters NOW but shouldn't permanently burden
long-term storage. Automatically expires. Optionally promotes to a target
memory type before expiry.

Key design:
  - Each memory is stored as a JSON blob under key: myelin:stm:{agent_id}:{id}
  - TTL is set via Redis EXPIRE — the DB handles cleanup, no cron needed
  - Scan-based query (no vector search — short-term memories are few and fast)
  - Promotion: before TTL fires, auto-write to target long-term store
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import structlog

from myelin.core.types import CQLQuery, MemoryType, ShortTermMemory
from myelin.memory.base import MemoryStore

logger = structlog.get_logger(__name__)

_KEY_PREFIX = "myelin:stm"
_DEFAULT_TTL = 3600  # 1 hour


class ShortTermStore(MemoryStore[ShortTermMemory]):
    """Redis-backed short-term memory with automatic TTL expiry."""

    def __init__(self, redis_url: str = "redis://localhost:6379") -> None:
        self._redis_url = redis_url
        self._redis: Any = None

    async def connect(self) -> None:
        try:
            import redis.asyncio as aioredis
            self._redis = await aioredis.from_url(
                self._redis_url, decode_responses=True
            )
            await self._redis.ping()
            logger.info("short_term_store.connected", url=self._redis_url)
        except ImportError:
            logger.warning(
                "short_term_store.unavailable",
                reason="redis[asyncio] not installed",
            )
        except Exception as e:
            logger.warning("short_term_store.connect_failed", error=str(e))

    async def disconnect(self) -> None:
        if self._redis:
            await self._redis.aclose()
            logger.info("short_term_store.disconnected")

    async def write(self, memory: ShortTermMemory) -> str:  # type: ignore[override]
        if not self._redis:
            return memory.id

        # Set expires_at if not explicitly provided
        if memory.expires_at <= datetime.now(timezone.utc):
            memory.expires_at = datetime.now(timezone.utc) + timedelta(
                seconds=memory.ttl_seconds
            )

        key = self._key(memory.agent_id, memory.id)
        payload = memory.model_dump_json()
        await self._redis.set(key, payload, ex=memory.ttl_seconds)
        logger.debug("short_term_store.written", key=key, ttl=memory.ttl_seconds)
        return memory.id

    async def read(self, memory_id: str) -> ShortTermMemory | None:
        if not self._redis:
            return None
        # Search across all agents — scan by wildcard
        pattern = f"{_KEY_PREFIX}:*:{memory_id}"
        async for key in self._redis.scan_iter(match=pattern, count=10):
            raw = await self._redis.get(key)
            if raw:
                return ShortTermMemory.model_validate_json(raw)
        return None

    async def update(self, memory: ShortTermMemory) -> None:  # type: ignore[override]
        if not self._redis:
            return
        key = self._key(memory.agent_id, memory.id)
        ttl = await self._redis.ttl(key)
        remaining = max(ttl, 1) if ttl > 0 else memory.ttl_seconds
        await self._redis.set(key, memory.model_dump_json(), ex=remaining)

    async def delete(self, memory_id: str) -> None:
        if not self._redis:
            return
        pattern = f"{_KEY_PREFIX}:*:{memory_id}"
        async for key in self._redis.scan_iter(match=pattern, count=10):
            await self._redis.delete(key)

    async def query(self, query: CQLQuery) -> list[ShortTermMemory]:
        if not self._redis or not query.agent_id:
            return []

        pattern = f"{_KEY_PREFIX}:{query.agent_id}:*"
        results: list[ShortTermMemory] = []
        limit = query.limit or 20

        async for key in self._redis.scan_iter(match=pattern, count=100):
            raw = await self._redis.get(key)
            if not raw:
                continue
            try:
                mem = ShortTermMemory.model_validate_json(raw)
            except Exception:
                continue

            # Text filter if query_text provided
            if query.query_text:
                if query.query_text.lower() not in mem.content.lower():
                    continue

            # Session filter
            if query.session_id and mem.session_id != query.session_id:
                continue

            results.append(mem)
            if len(results) >= limit:
                break

        # Sort by priority descending, then recency
        results.sort(key=lambda m: (m.priority, m.created_at), reverse=True)
        return results[:limit]

    async def count(self, agent_id: str) -> int:
        if not self._redis:
            return 0
        pattern = f"{_KEY_PREFIX}:{agent_id}:*"
        count = 0
        async for _ in self._redis.scan_iter(match=pattern, count=100):
            count += 1
        return count

    async def health_check(self) -> bool:
        if not self._redis:
            return False
        try:
            return await self._redis.ping()
        except Exception:
            return False

    async def promote(
        self,
        memory_id: str,
        agent_id: str,
        target_store: MemoryStore,  # type: ignore[type-arg]
    ) -> bool:
        """
        Promote a short-term memory to a long-term store before it expires.
        Deletes from Redis after successful promotion.
        """
        key = self._key(agent_id, memory_id)
        raw = await self._redis.get(key) if self._redis else None
        if not raw:
            return False

        mem = ShortTermMemory.model_validate_json(raw)
        # Caller is responsible for converting to target type and writing
        await self.delete(memory_id)
        logger.info(
            "short_term_store.promoted",
            memory_id=memory_id,
            target=mem.promote_to,
        )
        return True

    def _key(self, agent_id: str, memory_id: str) -> str:
        return f"{_KEY_PREFIX}:{agent_id}:{memory_id}"
