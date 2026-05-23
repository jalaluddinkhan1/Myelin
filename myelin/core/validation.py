"""
Input validation and sanitization — enforced at every system boundary.

All public-facing writes (fabric.write, adapter.create) pass through here.
Raises ValueError with a descriptive message on any violation.
"""

from __future__ import annotations

import re
from typing import Any

from myelin.core.types import (
    AnyMemory,
    CQLQuery,
    CausalMemory,
    EpisodicMemory,
    MetaMemory,
    PreferenceMemory,
    ProceduralMemory,
    ReflectiveMemory,
    SemanticMemory,
    ShortTermMemory,
)

# Hard limits
MAX_TEXT_BYTES = 128 * 1024          # 128 KB per text field
MAX_CONTENT_BYTES = 512 * 1024       # 512 KB for full episode content
MAX_EMBEDDING_DIM = 4096             # largest known production model
MIN_EMBEDDING_DIM = 8
MAX_QUERY_TEXT_BYTES = 8 * 1024      # 8 KB query text
MAX_TAGS = 64
MAX_TAG_LEN = 128
MAX_METADATA_KEYS = 128
MAX_METADATA_VALUE_LEN = 4096
MAX_AGENT_ID_LEN = 256
MAX_SESSION_ID_LEN = 256
MAX_LIMIT = 1000

# Reject null bytes and C0/C1 control chars (except common whitespace)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def _check_str(value: str, field: str, max_bytes: int) -> None:
    encoded = value.encode("utf-8", errors="replace")
    if len(encoded) > max_bytes:
        raise ValueError(
            f"{field} exceeds {max_bytes // 1024}KB limit "
            f"(got {len(encoded)} bytes)"
        )
    if _CONTROL_RE.search(value):
        raise ValueError(f"{field} contains disallowed control characters")


def _check_agent_id(agent_id: str) -> None:
    if not agent_id or not agent_id.strip():
        raise ValueError("agent_id must be a non-empty string")
    if len(agent_id) > MAX_AGENT_ID_LEN:
        raise ValueError(f"agent_id exceeds {MAX_AGENT_ID_LEN} character limit")
    # Only allow alphanumeric, hyphens, underscores, dots
    if not re.match(r"^[\w\-\.]+$", agent_id):
        raise ValueError(
            "agent_id must contain only alphanumeric characters, hyphens, underscores, and dots"
        )


def _check_embedding(embedding: list[float] | None, field: str = "embedding") -> None:
    if embedding is None:
        return
    if not isinstance(embedding, list):
        raise ValueError(f"{field} must be a list of floats")
    dim = len(embedding)
    if dim < MIN_EMBEDDING_DIM or dim > MAX_EMBEDDING_DIM:
        raise ValueError(
            f"{field} dimension {dim} is outside allowed range "
            f"[{MIN_EMBEDDING_DIM}, {MAX_EMBEDDING_DIM}]"
        )
    for i, v in enumerate(embedding):
        if not isinstance(v, (int, float)):
            raise ValueError(f"{field}[{i}] is not a number: {type(v)}")


def _check_tags(tags: list[str]) -> None:
    if len(tags) > MAX_TAGS:
        raise ValueError(f"tags list exceeds {MAX_TAGS} entries")
    for tag in tags:
        if len(tag) > MAX_TAG_LEN:
            raise ValueError(f"tag '{tag[:32]}...' exceeds {MAX_TAG_LEN} character limit")
        if _CONTROL_RE.search(tag):
            raise ValueError(f"tag contains disallowed control characters")


def _check_metadata(metadata: dict[str, Any]) -> None:
    if len(metadata) > MAX_METADATA_KEYS:
        raise ValueError(f"metadata exceeds {MAX_METADATA_KEYS} keys")
    for k, v in metadata.items():
        if not isinstance(k, str):
            raise ValueError(f"metadata key {k!r} must be a string")
        str_v = str(v)
        if len(str_v) > MAX_METADATA_VALUE_LEN:
            raise ValueError(
                f"metadata value for key '{k}' exceeds {MAX_METADATA_VALUE_LEN} character limit"
            )


def sanitize_memory(memory: AnyMemory) -> None:
    """
    Validate and sanitize a memory object in-place before writing to the fabric.
    Raises ValueError on any violation.
    """
    _check_agent_id(memory.agent_id)
    _check_embedding(memory.embedding)
    _check_tags(memory.tags)
    _check_metadata(memory.metadata)

    if isinstance(memory, EpisodicMemory):
        _check_str(memory.content, "EpisodicMemory.content", MAX_CONTENT_BYTES)
        if memory.environment and memory.environment.session_id:
            if len(memory.environment.session_id) > MAX_SESSION_ID_LEN:
                raise ValueError("session_id exceeds maximum length")

    elif isinstance(memory, SemanticMemory):
        _check_str(memory.concept, "SemanticMemory.concept", MAX_TEXT_BYTES)
        _check_str(memory.description, "SemanticMemory.description", MAX_TEXT_BYTES)

    elif isinstance(memory, ProceduralMemory):
        _check_str(memory.skill_name, "ProceduralMemory.skill_name", MAX_TEXT_BYTES)
        _check_str(memory.description, "ProceduralMemory.description", MAX_TEXT_BYTES)

    elif isinstance(memory, CausalMemory):
        _check_str(memory.event_description, "CausalMemory.event_description", MAX_TEXT_BYTES)

    elif isinstance(memory, ReflectiveMemory):
        _check_str(
            memory.reflection_summary,
            "ReflectiveMemory.reflection_summary",
            MAX_TEXT_BYTES,
        )

    # Sanitize: strip leading/trailing whitespace from text fields in-place
    if isinstance(memory, EpisodicMemory):
        memory.content = memory.content.strip()
    elif isinstance(memory, SemanticMemory):
        memory.concept = memory.concept.strip()
        memory.description = memory.description.strip()
    elif isinstance(memory, ProceduralMemory):
        memory.skill_name = memory.skill_name.strip()
        memory.description = memory.description.strip()
    elif isinstance(memory, CausalMemory):
        memory.event_description = memory.event_description.strip()
    elif isinstance(memory, ReflectiveMemory):
        memory.reflection_summary = memory.reflection_summary.strip()
    elif isinstance(memory, ShortTermMemory):
        _check_str(memory.content, "ShortTermMemory.content", MAX_CONTENT_BYTES)
        memory.content = memory.content.strip()
    elif isinstance(memory, PreferenceMemory):
        _check_str(memory.subject, "PreferenceMemory.subject", MAX_TEXT_BYTES)
        _check_str(memory.preference_value, "PreferenceMemory.preference_value", MAX_TEXT_BYTES)
        memory.subject = memory.subject.strip()
        memory.preference_value = memory.preference_value.strip()
    elif isinstance(memory, MetaMemory):
        if memory.known_about:
            _check_str(memory.known_about, "MetaMemory.known_about", MAX_TEXT_BYTES)
            memory.known_about = memory.known_about.strip()


def sanitize_query(query: CQLQuery) -> None:
    """
    Validate a CQL query before executing it.
    Raises ValueError on any violation.
    """
    _check_agent_id(query.agent_id)

    if query.query_text:
        _check_str(query.query_text, "CQLQuery.query_text", MAX_QUERY_TEXT_BYTES)

    if query.query_embedding is not None:
        _check_embedding(query.query_embedding, "CQLQuery.query_embedding")

    if query.limit < 1 or query.limit > MAX_LIMIT:
        raise ValueError(f"CQLQuery.limit must be between 1 and {MAX_LIMIT}")

    if query.min_score < 0.0 or query.min_score > 1.0:
        raise ValueError("CQLQuery.min_score must be between 0.0 and 1.0")

    if query.time_window_hours is not None and query.time_window_hours <= 0:
        raise ValueError("CQLQuery.time_window_hours must be positive")


def sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Validate and sanitize a list of chat messages (OpenAI / Anthropic format).
    Returns sanitized copy.
    Raises ValueError on structural violations.
    """
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    if not messages:
        raise ValueError("messages must not be empty")
    if len(messages) > 4096:
        raise ValueError("messages list exceeds 4096 entries")

    valid_roles = {"system", "user", "assistant", "tool", "function"}
    sanitized: list[dict[str, Any]] = []

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{i}] must be a dict")
        role = msg.get("role")
        if role not in valid_roles:
            raise ValueError(f"messages[{i}].role '{role}' is not valid; must be one of {valid_roles}")

        content = msg.get("content", "")
        if isinstance(content, str):
            encoded = content.encode("utf-8", errors="replace")
            if len(encoded) > MAX_CONTENT_BYTES:
                raise ValueError(
                    f"messages[{i}].content exceeds {MAX_CONTENT_BYTES // 1024}KB limit"
                )
            # Strip null bytes
            content = _CONTROL_RE.sub("", content)
            sanitized.append({**msg, "content": content})
        elif isinstance(content, list):
            # multi-part content blocks
            sanitized.append(msg)
        else:
            sanitized.append(msg)

    return sanitized
