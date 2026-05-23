"""Core data models for the Myelin cognitive memory system."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class MemoryType(StrEnum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    CAUSAL = "causal"
    REFLECTIVE = "reflective"
    PREDICTIVE = "predictive"
    SHORT_TERM = "short_term"
    PREFERENCE = "preference"
    META = "meta"


class MemoryTier(StrEnum):
    PRIVATE = "private"
    TEAM = "team"
    ORGANIZATION = "organization"
    PUBLIC = "public"


class RouterAction(StrEnum):
    ROUTE_TO = "route_to"
    COMPRESS = "compress"
    MERGE = "merge"
    EVICT = "evict"
    SIMULATE = "simulate"
    SHARE = "share"
    RETAIN = "retain"


class OutcomeLabel(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class RetrievalStrategy(StrEnum):
    SEMANTIC = "semantic"
    TEMPORAL = "temporal"
    CAUSAL = "causal"
    GOAL_ALIGNED = "goal_aligned"
    HYBRID = "hybrid"


# ---------------------------------------------------------------------------
# Base memory model
# ---------------------------------------------------------------------------


class MemoryBase(BaseModel):
    model_config = ConfigDict(frozen=False, validate_assignment=True)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    memory_type: MemoryType
    agent_id: str
    tier: MemoryTier = MemoryTier.PRIVATE

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    access_count: int = 0

    # Scoring metadata
    utility_score: float = Field(default=0.5, ge=0.0, le=1.0)
    surprise_score: float = Field(default=0.0, ge=0.0, le=1.0)
    emotional_salience: float = Field(default=0.0, ge=0.0, le=1.0)
    source_trust: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    embedding: list[float] | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def touch(self) -> None:
        self.last_accessed_at = datetime.now(timezone.utc)
        self.access_count += 1


# ---------------------------------------------------------------------------
# Episodic Memory
# ---------------------------------------------------------------------------


class EnvironmentState(BaseModel):
    model_config = ConfigDict(frozen=True)

    task: str | None = None
    context_summary: str | None = None
    active_goal: str | None = None
    session_id: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class EpisodeOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: OutcomeLabel
    goal_progress_delta: float = Field(default=0.0, ge=-1.0, le=1.0)
    surprise_score: float = Field(default=0.0, ge=0.0, le=1.0)
    error_message: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)


class EpisodicMemory(MemoryBase):
    memory_type: MemoryType = MemoryType.EPISODIC

    content: str
    duration_ms: int | None = None
    environment: EnvironmentState = Field(default_factory=EnvironmentState)
    outcome: EpisodeOutcome | None = None

    linked_episode_ids: list[str] = Field(default_factory=list)
    causal_parent_ids: list[str] = Field(default_factory=list)
    abstracted_to_node_id: str | None = None

    decay_value: float = Field(default=1.0, ge=0.0, le=1.0)
    surprise_score: float = Field(default=0.0, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Semantic Memory
# ---------------------------------------------------------------------------


class SemanticRelation(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_node_id: str
    relation_type: str
    weight: float = Field(default=1.0, ge=0.0, le=1.0)


class SemanticMemory(MemoryBase):
    memory_type: MemoryType = MemoryType.SEMANTIC

    concept: str
    description: str
    version: int = 1

    relations: list[SemanticRelation] = Field(default_factory=list)
    source_episode_ids: list[str] = Field(default_factory=list)
    abstracted_from_count: int = 0

    is_ground_truth: bool = False  # immutable anchor nodes
    ontology_class: str | None = None


# ---------------------------------------------------------------------------
# Procedural Memory
# ---------------------------------------------------------------------------


class SkillParameter(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    type: str
    default: Any = None
    description: str = ""


class SkillPerformance(BaseModel):
    model_config = ConfigDict(frozen=False)

    success_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    execution_count: int = 0
    avg_completion_ms: float = 0.0
    last_used_at: datetime | None = None
    failure_modes: list[str] = Field(default_factory=list)


class ProceduralMemory(MemoryBase):
    memory_type: MemoryType = MemoryType.PROCEDURAL

    skill_name: str
    description: str
    preconditions: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)          # human-readable step list
    action_sequence: list[dict[str, Any]] = Field(default_factory=list)
    parameters: list[SkillParameter] = Field(default_factory=list)
    performance: SkillPerformance = Field(default_factory=SkillPerformance)
    context_affinity: list[str] = Field(default_factory=list)
    source_episode_ids: list[str] = Field(default_factory=list)


# Alias so integration tests and user code can use the cleaner name
PerformanceMetrics = SkillPerformance


# ---------------------------------------------------------------------------
# Causal Memory
# ---------------------------------------------------------------------------


class CausalStrength(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_event_id: str
    strength: float = Field(ge=0.0, le=1.0)
    relation: str = "causes"


class Counterfactual(BaseModel):
    model_config = ConfigDict(frozen=True)

    intervention: str
    predicted_outcome: str
    confidence: float = Field(ge=0.0, le=1.0)
    validated: bool = False


class CausalMemory(MemoryBase):
    memory_type: MemoryType = MemoryType.CAUSAL

    event_description: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    causal_parents: list[CausalStrength] = Field(default_factory=list)
    causal_children: list[CausalStrength] = Field(default_factory=list)
    counterfactuals: list[Counterfactual] = Field(default_factory=list)

    centrality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    episode_id: str | None = None


# ---------------------------------------------------------------------------
# Reflective Memory (self-model)
# ---------------------------------------------------------------------------


class CapabilityEstimate(BaseModel):
    model_config = ConfigDict(frozen=False)

    capability: str
    confidence: float = Field(ge=0.0, le=1.0)
    last_validated_at: datetime | None = None
    failure_modes: list[str] = Field(default_factory=list)
    sample_count: int = 0


class BiasRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    bias_type: str
    magnitude: float = Field(ge=0.0, le=1.0)
    mitigation_strategy: str = ""


class ErrorAttribution(BaseModel):
    model_config = ConfigDict(frozen=True)

    episode_id: str
    attributed_cause: str
    confidence: float = Field(ge=0.0, le=1.0)
    lesson: str = ""


class ReflectiveMemory(MemoryBase):
    memory_type: MemoryType = MemoryType.REFLECTIVE

    reflection_summary: str
    capabilities: list[CapabilityEstimate] = Field(default_factory=list)
    known_biases: list[BiasRecord] = Field(default_factory=list)
    error_attributions: list[ErrorAttribution] = Field(default_factory=list)

    reflection_score: float = Field(default=0.0, ge=0.0, le=1.0)
    goal_deviation: float = Field(default=0.0, ge=0.0, le=1.0)
    strategy_deltas: list[str] = Field(default_factory=list)
    source_episode_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Predictive Memory
# ---------------------------------------------------------------------------


class OutcomeDistribution(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictiveMemory(MemoryBase):
    memory_type: MemoryType = MemoryType.PREDICTIVE

    scenario_description: str
    trigger_conditions: list[str] = Field(default_factory=list)
    predicted_outcomes: list[OutcomeDistribution] = Field(default_factory=list)

    world_model_snapshot: dict[str, Any] = Field(default_factory=dict)
    simulation_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reality_grounded: bool = False
    source_episode_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Short-Term Memory  (Redis, TTL-expiring)
# ---------------------------------------------------------------------------


class ShortTermMemory(MemoryBase):
    """
    Volatile memory for the current session / task context.
    Automatically expires after ttl_seconds. Lives in Redis.
    Equivalent to working memory overflow — things important NOW
    but not worth long-term storage unless promoted.
    """

    memory_type: MemoryType = MemoryType.SHORT_TERM

    content: str
    session_id: str
    ttl_seconds: int = Field(default=3600, ge=1)        # 1 hour default
    expires_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    promote_to: MemoryType | None = None                 # if set, auto-promote on TTL
    priority: float = Field(default=0.5, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Preference / Emotional Memory  (PostgreSQL)
# ---------------------------------------------------------------------------


class PreferenceValence(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class PreferenceSource(StrEnum):
    STATED = "stated"       # user explicitly said
    OBSERVED = "observed"   # inferred from behavior
    INFERRED = "inferred"   # derived from patterns


class PreferenceMemory(MemoryBase):
    """
    Stores emotional weights, user preferences, affinities, and aversions.
    Powers personalization, alignment, and adaptive interaction.
    Covers memory types: Emotional, Preference, Affinity.
    """

    memory_type: MemoryType = MemoryType.PREFERENCE

    subject: str                    # what this preference is about
    preference_value: str           # what the preference is
    valence: PreferenceValence = PreferenceValence.POSITIVE
    strength: float = Field(default=0.5, ge=0.0, le=1.0)

    source: PreferenceSource = PreferenceSource.OBSERVED
    context_tags: list[str] = Field(default_factory=list)

    # Emotional weighting — feeds into router's emotional_salience score
    emotional_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    arousal: float = Field(default=0.0, ge=0.0, le=1.0)  # activation level

    # Temporal decay — preferences can fade
    decay_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    last_reinforced_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


# ---------------------------------------------------------------------------
# Meta-Memory  (PostgreSQL)
# ---------------------------------------------------------------------------


class MetaMemoryKind(StrEnum):
    CONFIDENCE = "confidence"       # how sure the system is about a memory
    RELIABILITY = "reliability"     # how trustworthy the source is
    IMPORTANCE = "importance"       # how critical this memory is
    RECALLABILITY = "recallability" # how easy this memory is to retrieve
    GAP = "gap"                     # known unknown — something we know we don't know


class MetaMemory(MemoryBase):
    """
    Memory ABOUT memory. The system's awareness of its own knowledge state.
    Enables meta-cognition: knowing what you know, what you don't know,
    and how reliable your knowledge is.
    """

    memory_type: MemoryType = MemoryType.META

    target_memory_id: str
    target_memory_type: MemoryType
    kind: MetaMemoryKind = MetaMemoryKind.CONFIDENCE

    # Core meta scores
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    reliability_score: float = Field(default=1.0, ge=0.0, le=1.0)
    importance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    recallability_score: float = Field(default=1.0, ge=0.0, le=1.0)

    # What the system knows / doesn't know about this memory
    known_about: str = ""
    known_gaps: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)

    last_verified_at: datetime | None = None
    verification_count: int = 0


# ---------------------------------------------------------------------------
# Memory union type
# ---------------------------------------------------------------------------

AnyMemory = (
    EpisodicMemory
    | SemanticMemory
    | ProceduralMemory
    | CausalMemory
    | ReflectiveMemory
    | PredictiveMemory
    | ShortTermMemory
    | PreferenceMemory
    | MetaMemory
)


# ---------------------------------------------------------------------------
# Router types
# ---------------------------------------------------------------------------


class MemoryScore(BaseModel):
    model_config = ConfigDict(frozen=True)

    memory_id: str
    memory_type: MemoryType
    total_score: float
    recency_score: float
    utility_score: float
    novelty_score: float
    causal_centrality: float
    decay_penalty: float
    goal_alignment: float
    emotional_salience: float
    source_trust: float


class RouterDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    memory_id: str
    action: RouterAction
    target_type: MemoryType | None = None
    merge_with: str | None = None
    share_with_agents: list[str] = Field(default_factory=list)
    reason: str = ""


class RouterWeights(BaseModel):
    """Learnable scoring weights — updated via online RL."""

    model_config = ConfigDict(frozen=False)

    alpha: float = Field(default=0.20, ge=0.0, le=1.0)   # recency
    beta: float = Field(default=0.25, ge=0.0, le=1.0)    # utility
    gamma: float = Field(default=0.10, ge=0.0, le=1.0)   # novelty
    delta: float = Field(default=0.15, ge=0.0, le=1.0)   # causal centrality
    epsilon: float = Field(default=0.15, ge=0.0, le=1.0) # decay penalty
    zeta: float = Field(default=0.20, ge=0.0, le=1.0)    # goal alignment
    eta: float = Field(default=0.05, ge=0.0, le=1.0)     # emotional salience
    theta: float = Field(default=0.05, ge=0.0, le=1.0)   # source trust

    @field_validator("*", mode="before")
    @classmethod
    def clamp(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


# ---------------------------------------------------------------------------
# Query types (CQL)
# ---------------------------------------------------------------------------


class CQLQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    memory_types: list[MemoryType] = Field(default_factory=list)
    query_text: str | None = None
    query_embedding: list[float] | None = None
    active_goal: str | None = None
    session_id: str | None = None
    agent_id: str | None = None

    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    limit: int = Field(default=10, ge=1, le=100)
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID

    time_window_hours: float | None = None
    include_confidence_annotations: bool = True


class CQLResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    memory: AnyMemory
    score: MemoryScore
    retrieval_strategy_used: RetrievalStrategy


# ---------------------------------------------------------------------------
# Context assembly types
# ---------------------------------------------------------------------------


class ContextChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    memory_id: str
    memory_type: MemoryType
    content: str
    confidence: float
    temporal_context: str | None = None
    causal_context: str | None = None
    token_estimate: int = 0


class AssembledContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunks: list[ContextChunk]
    total_tokens: int
    query: CQLQuery
    assembly_latency_ms: float


# ---------------------------------------------------------------------------
# Interaction trace (post-execution)
# ---------------------------------------------------------------------------


class InteractionTrace(BaseModel):
    model_config = ConfigDict(frozen=False)

    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str
    session_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    input_text: str
    output_text: str
    assembled_context: AssembledContext | None = None

    outcome: OutcomeLabel = OutcomeLabel.UNKNOWN
    latency_ms: float = 0.0
    tokens_used: int = 0
    model_id: str = ""

    goal_progress_delta: float = 0.0
    surprise_score: float = 0.0
    error_message: str | None = None
