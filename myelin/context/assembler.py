"""
Context Assembler — takes retrieved memories and assembles them into
a structured prefix that gets injected into the LLM prompt.

Responsibilities:
  - Token budget enforcement (never overflow the host LLM's context window)
  - Confidence annotation (each memory chunk tagged with its source and score)
  - Temporal framing (e.g. "3 days ago:", "Last session:")
  - Causal context linking (cite what caused this memory)
  - Deduplication (don't inject the same concept twice)
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import structlog
from pydantic import BaseModel

from myelin.core.types import (
    AnyMemory,
    AssembledContext,
    CQLQuery,
    CQLResult,
    CausalMemory,
    ContextChunk,
    EpisodicMemory,
    MemoryType,
    MetaMemory,
    PreferenceMemory,
    ProceduralMemory,
    ReflectiveMemory,
    SemanticMemory,
    ShortTermMemory,
)

logger = structlog.get_logger(__name__)

_TOKENS_PER_CHAR = 0.25  # approximate: 4 chars per token


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text) * _TOKENS_PER_CHAR))


def _relative_time(dt: datetime) -> str:
    now = datetime.now(timezone.utc)
    delta = now - dt
    seconds = delta.total_seconds()

    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds / 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds / 3600)}h ago"
    if seconds < 604800:
        return f"{int(seconds / 86400)}d ago"
    return f"{int(seconds / 604800)}w ago"


class ContextAssembler:
    """
    Assembles retrieved memory results into an injectable context prefix.

    The assembled context follows a structured format:
    ---
    [MEMORY CONTEXT]

    [Episodic | 2h ago | confidence: 0.92]
    You previously completed: ...

    [Semantic | concept: transformer_attention]
    Transformer attention mechanism enables...

    [Procedural | skill: retry_with_backoff | success: 91%]
    To retry with backoff: ...

    [Reflective | self-model]
    Known limitation: Tends to underestimate regex complexity.
    ---
    """

    def __init__(self, max_tokens: int = 4096, include_confidence: bool = True) -> None:
        self._max_tokens = max_tokens
        self._include_confidence = include_confidence

    def assemble(
        self,
        results: list[CQLResult],
        query: CQLQuery,
    ) -> AssembledContext:
        start = time.monotonic()

        if not results:
            return AssembledContext(
                chunks=[],
                total_tokens=0,
                query=query,
                assembly_latency_ms=0.0,
            )

        chunks: list[ContextChunk] = []
        token_budget = self._max_tokens
        seen_content_hashes: set[int] = set()

        for result in results:
            chunk = self._to_chunk(result.memory, result.score.total_score)
            if chunk is None:
                continue

            content_hash = hash(chunk.content[:100])
            if content_hash in seen_content_hashes:
                continue

            if chunk.token_estimate > token_budget:
                logger.debug(
                    "assembler.chunk_skipped_budget",
                    memory_id=result.memory.id,
                    tokens=chunk.token_estimate,
                    remaining=token_budget,
                )
                break

            chunks.append(chunk)
            token_budget -= chunk.token_estimate
            seen_content_hashes.add(content_hash)

        total_tokens = self._max_tokens - token_budget
        latency_ms = (time.monotonic() - start) * 1000

        logger.debug(
            "assembler.assembled",
            chunks=len(chunks),
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2),
        )

        return AssembledContext(
            chunks=chunks,
            total_tokens=total_tokens,
            query=query,
            assembly_latency_ms=latency_ms,
        )

    def render(self, context: AssembledContext) -> str:
        """Render assembled context to a string for LLM prompt injection."""
        if not context.chunks:
            return ""

        lines = ["[MYELIN MEMORY CONTEXT]", ""]

        for chunk in context.chunks:
            header_parts = [chunk.memory_type.upper()]
            if chunk.temporal_context:
                header_parts.append(chunk.temporal_context)
            if self._include_confidence:
                header_parts.append(f"confidence: {chunk.confidence:.2f}")
            if chunk.causal_context:
                header_parts.append(f"caused by: {chunk.causal_context}")

            header = f"[{' | '.join(header_parts)}]"
            lines.append(header)
            lines.append(chunk.content)
            lines.append("")

        lines.append("[END MEMORY CONTEXT]")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal: memory → chunk conversion
    # ------------------------------------------------------------------

    def _to_chunk(self, memory: AnyMemory, score: float) -> ContextChunk | None:
        content = self._format_content(memory)
        if not content:
            return None

        temporal = (
            _relative_time(memory.created_at)
            if memory.memory_type in (MemoryType.EPISODIC, MemoryType.SHORT_TERM)
            else None
        )
        causal = self._get_causal_context(memory)
        token_est = _estimate_tokens(content)

        return ContextChunk(
            memory_id=memory.id,
            memory_type=memory.memory_type,
            content=content,
            confidence=memory.confidence * score,
            temporal_context=temporal,
            causal_context=causal,
            token_estimate=token_est,
        )

    @staticmethod
    def _format_content(memory: AnyMemory) -> str | None:
        if isinstance(memory, EpisodicMemory):
            outcome_str = ""
            if memory.outcome:
                outcome_str = f" [outcome: {memory.outcome.label}]"
            return f"Previous event{outcome_str}: {memory.content}"

        if isinstance(memory, SemanticMemory):
            rel_str = ""
            if memory.relations:
                top_rels = memory.relations[:3]
                rel_str = " Related to: " + ", ".join(r.relation_type for r in top_rels) + "."
            return f"{memory.concept}: {memory.description}{rel_str}"

        if isinstance(memory, ProceduralMemory):
            perf = memory.performance
            return (
                f"Skill '{memory.skill_name}' (success rate: {perf.success_rate:.0%}): "
                f"{memory.description}"
            )

        if isinstance(memory, CausalMemory):
            cf_str = ""
            if memory.counterfactuals:
                cf = memory.counterfactuals[0]
                cf_str = f" Counterfactual: if {cf.intervention}, then {cf.predicted_outcome}."
            return f"Causal event: {memory.event_description}{cf_str}"

        if isinstance(memory, ReflectiveMemory):
            cap_str = ""
            if memory.capabilities:
                top = sorted(memory.capabilities, key=lambda c: c.confidence, reverse=True)[:2]
                cap_str = " Capabilities: " + ", ".join(
                    f"{c.capability} ({c.confidence:.0%})" for c in top
                ) + "."
            return f"Self-model: {memory.reflection_summary}{cap_str}"

        if isinstance(memory, ShortTermMemory):
            priority_str = f" [priority: {memory.priority:.1f}]" if memory.priority != 0.5 else ""
            return f"Active context{priority_str}: {memory.content}"

        if isinstance(memory, PreferenceMemory):
            strength_str = f"{memory.strength:.0%}"
            valence_str = memory.valence.upper()
            return (
                f"User preference [{valence_str}, strength: {strength_str}] — "
                f"{memory.subject}: {memory.preference_value}"
            )

        if isinstance(memory, MetaMemory):
            conf_str = f"{memory.confidence_score:.0%}"
            gap_str = ""
            if memory.known_gaps:
                gap_str = f" Known gaps: {'; '.join(memory.known_gaps[:2])}."
            return (
                f"Meta-knowledge [confidence: {conf_str}]: "
                f"{memory.known_about}{gap_str}"
            )

        return None

    @staticmethod
    def _get_causal_context(memory: AnyMemory) -> str | None:
        if isinstance(memory, EpisodicMemory) and memory.causal_parent_ids:
            return f"{len(memory.causal_parent_ids)} causal parent(s)"
        if isinstance(memory, CausalMemory) and memory.causal_parents:
            parent = memory.causal_parents[0]
            return f"caused by event {parent.target_event_id[:8]}..."
        return None
