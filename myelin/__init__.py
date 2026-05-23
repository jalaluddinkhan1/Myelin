"""
Myelin — Universal Cognitive Memory Adapter

The single import surface for the entire library.

Quick start:
    from myelin import CognitiveAdapter, MyelinConfig

    config = MyelinConfig(agent_id="my-agent")
    async with CognitiveAdapter.session(config) as agent:
        client = agent.openai_client
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": "What did we work on last week?"}],
        )
"""

from myelin.core.config import MyelinConfig, get_config
from myelin.core.identity import IdentityCore
from myelin.core.budget import CognitiveBudget
from myelin.core.types import (
    AnyMemory,
    AssembledContext,
    CQLQuery,
    CQLResult,
    CausalMemory,
    EpisodeOutcome,
    EnvironmentState,
    EpisodicMemory,
    InteractionTrace,
    MemoryTier,
    MemoryType,
    MetaMemory,
    OutcomeLabel,
    PerformanceMetrics,
    PredictiveMemory,
    PreferenceMemory,
    ProceduralMemory,
    ReflectiveMemory,
    RouterWeights,
    SemanticMemory,
    ShortTermMemory,
)
from myelin.fabric.fabric import HybridMemoryFabric
from myelin.sdk.client import CognitiveAdapter
from myelin.adapters.openai import MyelinOpenAI
from myelin.adapters.anthropic import MyelinAnthropic
from myelin.sync.sync import MemorySyncLayer, SyncScope

__version__ = "0.1.0"

__all__ = [
    # ── Top-level entry points ──────────────────────────────────────────
    "CognitiveAdapter",
    "MyelinConfig",
    "get_config",
    # ── Adapters ────────────────────────────────────────────────────────
    "MyelinOpenAI",
    "MyelinAnthropic",
    # ── Fabric ──────────────────────────────────────────────────────────
    "HybridMemoryFabric",
    # ── Memory types ────────────────────────────────────────────────────
    "AnyMemory",
    "EpisodicMemory",
    "SemanticMemory",
    "ProceduralMemory",
    "CausalMemory",
    "ReflectiveMemory",
    "PredictiveMemory",
    "ShortTermMemory",
    "PreferenceMemory",
    "MetaMemory",
    # ── Supporting models ───────────────────────────────────────────────
    "EpisodeOutcome",
    "EnvironmentState",
    "PerformanceMetrics",
    "AssembledContext",
    "InteractionTrace",
    # ── Enumerations ────────────────────────────────────────────────────
    "MemoryType",
    "MemoryTier",
    "OutcomeLabel",
    # ── Query ───────────────────────────────────────────────────────────
    "CQLQuery",
    "CQLResult",
    # ── Router ──────────────────────────────────────────────────────────
    "RouterWeights",
    # ── Identity / Budget ───────────────────────────────────────────────
    "IdentityCore",
    "CognitiveBudget",
    # ── Cross-agent sync ────────────────────────────────────────────────
    "MemorySyncLayer",
    "SyncScope",
    # ── Version ─────────────────────────────────────────────────────────
    "__version__",
]
