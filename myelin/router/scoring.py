"""
Scoring functions for the Memory Router.

Each function maps a memory and its context to a scalar in [0, 1].
The Router combines them using learned weights.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from myelin.core.types import AnyMemory, MemoryType


# ---------------------------------------------------------------------------
# Individual scoring components
# ---------------------------------------------------------------------------


def recency_score(memory_created_at: datetime, now: datetime | None = None) -> float:
    """
    Logarithmic recency decay. Mirrors biological memory recency curves.
    Returns 1.0 for brand-new memories, approaching 0 asymptotically.
    Half-life is ~7 days for episodic; semantic memories use a much slower curve.
    """
    if now is None:
        now = datetime.now(timezone.utc)

    age_hours = max(0.0, (now - memory_created_at).total_seconds() / 3600.0)
    half_life_hours = 168.0  # 7 days
    return math.exp(-0.693 * age_hours / half_life_hours)


def recency_score_typed(memory_created_at: datetime, memory_type: str, now: datetime | None = None) -> float:
    """Type-specific recency with different half-lives per memory type."""
    half_lives: dict[str, float] = {
        "episodic": 168.0,      # 7 days
        "semantic": 8760.0,     # 1 year
        "procedural": 4380.0,   # 6 months
        "causal": 2190.0,       # 3 months
        "reflective": 720.0,    # 30 days
        "predictive": 336.0,    # 14 days
    }
    if now is None:
        now = datetime.now(timezone.utc)

    age_hours = max(0.0, (now - memory_created_at).total_seconds() / 3600.0)
    hl = half_lives.get(memory_type, 168.0)
    return math.exp(-0.693 * age_hours / hl)


def utility_score(query_embedding: list[float] | None, memory_embedding: list[float] | None) -> float:
    """Cosine similarity between query and memory embedding."""
    if query_embedding is None or memory_embedding is None:
        return 0.5  # neutral when embeddings unavailable

    q = np.array(query_embedding, dtype=np.float32)
    m = np.array(memory_embedding, dtype=np.float32)

    q_norm = np.linalg.norm(q)
    m_norm = np.linalg.norm(m)
    if q_norm < 1e-9 or m_norm < 1e-9:
        return 0.0

    return float(np.dot(q / q_norm, m / m_norm))


def novelty_score(
    memory_embedding: list[float] | None,
    knowledge_base_embeddings: list[list[float]] | None,
) -> float:
    """
    Approximates information gain as average dissimilarity from existing knowledge.
    High novelty = this memory contains information not well represented elsewhere.
    """
    if memory_embedding is None or not knowledge_base_embeddings:
        return 0.5

    m = np.array(memory_embedding, dtype=np.float32)
    m_norm = np.linalg.norm(m)
    if m_norm < 1e-9:
        return 0.0

    m = m / m_norm
    similarities = []
    for kb_emb in knowledge_base_embeddings[:50]:  # cap at 50 for performance
        k = np.array(kb_emb, dtype=np.float32)
        k_norm = np.linalg.norm(k)
        if k_norm > 1e-9:
            similarities.append(float(np.dot(m, k / k_norm)))

    if not similarities:
        return 0.5

    avg_similarity = np.mean(similarities)
    return float(1.0 - avg_similarity)  # dissimilarity = novelty


def causal_centrality_score(
    memory_id: str,
    causal_parent_count: int,
    causal_child_count: int,
    max_connections: int = 20,
) -> float:
    """
    Normalized degree centrality in the causal graph.
    Memories that many other memories depend on or derive from score higher.
    """
    total = causal_parent_count + causal_child_count
    return min(1.0, total / max(1, max_connections))


def decay_penalty(
    last_accessed_at: datetime,
    access_count: int,
    memory_type: str,
    now: datetime | None = None,
) -> float:
    """
    Ebbinghaus-inspired decay. High penalty = should be evicted or compressed.
    Rehearsal (access_count) slows decay.
    """
    if now is None:
        now = datetime.now(timezone.utc)

    age_days = max(0.0, (now - last_accessed_at).total_seconds() / 86400.0)
    rehearsal_factor = math.log1p(access_count) / math.log1p(10)  # normalized to [0,1] at ~10 accesses

    base_decay_rates: dict[str, float] = {
        "episodic": 0.1,
        "semantic": 0.01,
        "procedural": 0.02,
        "causal": 0.03,
        "reflective": 0.05,
        "predictive": 0.08,
    }
    rate = base_decay_rates.get(memory_type, 0.1)
    raw_decay = 1.0 - math.exp(-rate * age_days)
    mitigated_decay = raw_decay * (1.0 - 0.5 * rehearsal_factor)
    return float(max(0.0, min(1.0, mitigated_decay)))


def goal_alignment_score(
    goal_embedding: list[float] | None,
    memory_embedding: list[float] | None,
) -> float:
    """Cosine similarity between active goal and memory — identical to utility but semantically distinct."""
    return utility_score(goal_embedding, memory_embedding)


def emotional_salience_score(raw_salience: float) -> float:
    """Pass-through with clamping — salience is stored per memory."""
    return float(max(0.0, min(1.0, raw_salience)))


def source_trust_score(raw_trust: float) -> float:
    """Pass-through with clamping."""
    return float(max(0.0, min(1.0, raw_trust)))


# ---------------------------------------------------------------------------
# Composite scorer
# ---------------------------------------------------------------------------


def compute_memory_score(
    memory: "AnyMemory",
    query_embedding: list[float] | None,
    goal_embedding: list[float] | None,
    knowledge_base_embeddings: list[list[float]] | None,
    causal_parent_count: int,
    causal_child_count: int,
    weights: "RouterWeights",  # type: ignore[name-defined]  # forward ref
    now: datetime | None = None,
) -> tuple[float, dict[str, float]]:
    """
    Compute the full weighted relevance score for a memory.

    Returns (total_score, component_scores_dict).
    """
    from myelin.core.types import RouterWeights  # avoid circular at module level

    if now is None:
        now = datetime.now(timezone.utc)

    components = {
        "recency": recency_score_typed(memory.created_at, memory.memory_type, now),
        "utility": utility_score(query_embedding, memory.embedding),
        "novelty": novelty_score(memory.embedding, knowledge_base_embeddings),
        "causal_centrality": causal_centrality_score(
            memory.id, causal_parent_count, causal_child_count
        ),
        "decay_penalty": decay_penalty(
            memory.last_accessed_at, memory.access_count, memory.memory_type, now
        ),
        "goal_alignment": goal_alignment_score(goal_embedding, memory.embedding),
        "emotional_salience": emotional_salience_score(memory.emotional_salience),
        "source_trust": source_trust_score(memory.source_trust),
    }

    total = (
        weights.alpha * components["recency"]
        + weights.beta * components["utility"]
        + weights.gamma * components["novelty"]
        + weights.delta * components["causal_centrality"]
        - weights.epsilon * components["decay_penalty"]
        + weights.zeta * components["goal_alignment"]
        + weights.eta * components["emotional_salience"]
        + weights.theta * components["source_trust"]
    )

    # Normalize to [0, 1] — weights sum can exceed 1 due to subtracting decay
    weight_sum = (
        weights.alpha + weights.beta + weights.gamma + weights.delta
        + weights.zeta + weights.eta + weights.theta
    )
    normalized = max(0.0, min(1.0, total / max(weight_sum, 1e-9)))

    return normalized, components
