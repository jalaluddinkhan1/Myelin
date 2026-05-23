# Changelog

All notable changes to Myelin are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] — 2025-05-24

### Added

**Core Memory System**
- `HybridMemoryFabric` — unified async interface over all 9 memory stores
- `EpisodicStore` — vector-search episodic memory via Qdrant HNSW
- `SemanticStore` — versioned concept graph via Neo4j
- `ProceduralStore` — skill memory with performance tracking via PostgreSQL
- `CausalStore` — cause-effect DAG with path tracing via Neo4j
- `ReflectiveStore` — self-model persistence via PostgreSQL
- `ShortTermStore` — TTL-expiring volatile memory via Redis
- `PreferenceStore` — emotional/preference memory via PostgreSQL
- `MetaMemoryStore` — meta-cognition (confidence, reliability, known gaps) via PostgreSQL

**Memory Router**
- `MemoryRouter` — 8-component differentiable relevance scoring
- `RouterWeights` — learnable Pydantic model with online RL-ready weight evolution
- `RouterWeightStore` — PostgreSQL persistence for learned weights across restarts
- `SymbolicSafetyLayer` — hard rules preventing eviction of ground-truth nodes

**Higher-Order Cognitive Modules**
- `ReflectionLayer` — adversarial self-evaluation, causal attribution, bias detection
- `AbstractionCompressionLayer` — Ebbinghaus decay + prototype clustering
- `DreamingLayer` — experience replay, counterfactual generation, pattern detection
- `AdaptiveCognitionEvolutionLayer` — weight evolution, drift detection
- `MemoryHealthMonitor` — continuous health checks with structured alerts
- `CognitiveOrchestrator` — unified post-interaction pipeline coordinator
- `DreamingScheduler` — APScheduler cron + one-shot triggered dreaming

**Adapters**
- `MyelinOpenAI` — drop-in replacement for `openai.AsyncOpenAI`
- `MyelinAnthropic` — drop-in replacement for `anthropic.AsyncAnthropic`
- Full streaming support for both adapters with post-execution logging
- `MyelinChatMemory` — LangChain `BaseMemory` drop-in with full cognitive pipeline

**Infrastructure**
- `IdentityCore` — ECDSA P-256 cryptographically signed agent identity
- `CognitiveBudget` — thread-safe resource governor
- `ContextInterceptor` — sub-5ms regex-based intent parsing
- `ContextAssembler` — token-budgeted memory context injection
- `MemorySyncLayer` — CRDT-based cross-agent sync via Redis pub/sub
- Input sanitization layer with text limits, encoding validation, control char rejection
- OpenTelemetry spans across all critical paths
- Alembic async migrations for all PostgreSQL tables
- Multi-stage Dockerfile with non-root user

**Developer Experience**
- Full test suite: unit tests (types, router, context, modules) + integration tests
- GitHub Actions CI (lint, type-check, test) and PyPI publish workflows
- `py.typed` PEP 561 marker for full type checking support
