"""
CRDT primitives for cross-agent memory synchronization.

Two primitives:
  - VectorClock: causality tracking across agents
  - LWWRegister: Last-Write-Wins register per memory entry

These are the building blocks for the SyncLayer. No external CRDT library
is required — the logic is simple enough to own directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class VectorClock:
    """
    Per-agent logical clock. Tracks causal happens-before relationships.
    Each agent increments its own counter on every write.
    """

    counters: dict[str, int] = field(default_factory=dict)

    def increment(self, agent_id: str) -> "VectorClock":
        """Return a new clock with agent_id's counter incremented."""
        new_counters = dict(self.counters)
        new_counters[agent_id] = new_counters.get(agent_id, 0) + 1
        return VectorClock(counters=new_counters)

    def merge(self, other: "VectorClock") -> "VectorClock":
        """Return a new clock that is the component-wise max of self and other."""
        all_agents = set(self.counters) | set(other.counters)
        merged = {
            a: max(self.counters.get(a, 0), other.counters.get(a, 0))
            for a in all_agents
        }
        return VectorClock(counters=merged)

    def happens_before(self, other: "VectorClock") -> bool:
        """Return True if self causally happens-before other (strict)."""
        all_agents = set(self.counters) | set(other.counters)
        self_le = all(
            self.counters.get(a, 0) <= other.counters.get(a, 0) for a in all_agents
        )
        strictly_less = any(
            self.counters.get(a, 0) < other.counters.get(a, 0) for a in all_agents
        )
        return self_le and strictly_less

    def concurrent_with(self, other: "VectorClock") -> bool:
        """Return True if neither clock happens-before the other (concurrent writes)."""
        return (
            not self.happens_before(other) and not other.happens_before(self)
        )

    def to_dict(self) -> dict[str, int]:
        return dict(self.counters)

    @classmethod
    def from_dict(cls, data: dict[str, int]) -> "VectorClock":
        return cls(counters=dict(data))


@dataclass
class LWWRegister:
    """
    Last-Write-Wins register for a single memory entry.

    Conflict resolution: highest wall-clock timestamp wins.
    Tie-break: lexicographically larger agent_id wins (deterministic).

    This is appropriate for Myelin because:
    - Memory entries are typically independent (no user-facing mergeability needed)
    - Recency naturally wins for episodic/reflective memories
    - Semantic/procedural memories are write-rarely, read-heavily
    """

    memory_id: str
    value: Any
    timestamp: datetime
    agent_id: str
    clock: VectorClock

    def update(
        self,
        new_value: Any,
        new_timestamp: datetime,
        new_agent_id: str,
        new_clock: VectorClock,
    ) -> "LWWRegister":
        """
        Apply a remote update. Returns the winning register (self or the new value).
        Mutates in-place if the incoming value wins.
        """
        if new_timestamp > self.timestamp:
            return LWWRegister(
                memory_id=self.memory_id,
                value=new_value,
                timestamp=new_timestamp,
                agent_id=new_agent_id,
                clock=self.clock.merge(new_clock),
            )
        if new_timestamp == self.timestamp and new_agent_id > self.agent_id:
            return LWWRegister(
                memory_id=self.memory_id,
                value=new_value,
                timestamp=new_timestamp,
                agent_id=new_agent_id,
                clock=self.clock.merge(new_clock),
            )
        # Self wins — still merge the clocks for causal tracking
        return LWWRegister(
            memory_id=self.memory_id,
            value=self.value,
            timestamp=self.timestamp,
            agent_id=self.agent_id,
            clock=self.clock.merge(new_clock),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "timestamp": self.timestamp.isoformat(),
            "agent_id": self.agent_id,
            "clock": self.clock.to_dict(),
        }
