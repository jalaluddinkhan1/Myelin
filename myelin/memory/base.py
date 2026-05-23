"""Abstract base class for all Myelin memory stores."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from myelin.core.types import AnyMemory, CQLQuery, MemoryType

T = TypeVar("T", bound=AnyMemory)  # type: ignore[type-arg]


class MemoryStore(ABC, Generic[T]):
    """
    Universal interface that every memory backend must implement.
    All operations are async. Implementations own their connection lifecycle.
    """

    memory_type: MemoryType

    @abstractmethod
    async def connect(self) -> None:
        """Establish backend connections and run any migrations."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Gracefully close all backend connections."""

    @abstractmethod
    async def write(self, memory: T) -> str:
        """Persist a memory. Returns the stored memory's ID."""

    @abstractmethod
    async def read(self, memory_id: str) -> T | None:
        """Fetch a single memory by ID. Returns None if not found."""

    @abstractmethod
    async def update(self, memory: T) -> None:
        """Update an existing memory in place."""

    @abstractmethod
    async def delete(self, memory_id: str) -> None:
        """Hard-delete a memory. Used for GDPR erasure."""

    @abstractmethod
    async def query(self, query: CQLQuery) -> list[T]:
        """Execute a structured query and return matching memories."""

    @abstractmethod
    async def count(self, agent_id: str) -> int:
        """Return total memory count for an agent."""

    async def health_check(self) -> bool:
        """Override in subclasses to verify backend connectivity."""
        return True
