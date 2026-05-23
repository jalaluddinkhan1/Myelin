"""Configuration management for Myelin — environment-aware, pydantic-validated."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class QdrantConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MYELIN_QDRANT_")

    url: str = "http://localhost:6333"
    api_key: SecretStr | None = None
    collection_prefix: str = "myelin"
    embedding_dim: int = 768
    grpc_port: int = 6334
    prefer_grpc: bool = True


class Neo4jConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MYELIN_NEO4J_")

    uri: str = "bolt://localhost:7687"
    username: str = "neo4j"
    password: SecretStr = SecretStr("myelin_dev_password")
    database: str = "neo4j"
    max_connection_pool_size: int = 50


class PostgresConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MYELIN_POSTGRES_")

    dsn: str = "postgresql+asyncpg://myelin:myelin_dev_password@localhost:5432/myelin"
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30


class RedisConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MYELIN_REDIS_")

    url: str = "redis://localhost:6379/0"
    max_connections: int = 20


class EmbeddingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MYELIN_EMBEDDING_")

    model_name: str = "all-MiniLM-L6-v2"
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    batch_size: int = 64
    normalize: bool = True


class CognitiveBudgetConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MYELIN_BUDGET_")

    max_active_memories: int = 500
    max_context_tokens: int = 4096
    compression_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    eviction_threshold: float = Field(default=0.1, ge=0.0, le=1.0)
    simulation_queue_size: int = 50
    max_retrieved_per_query: int = 20


class RouterConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MYELIN_ROUTER_")

    symbolic_safety_enabled: bool = True
    weight_update_enabled: bool = False  # Phase 2: enable online RL
    weight_update_lr: float = 0.001


class DreamingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MYELIN_DREAMING_")

    enabled: bool = True
    cron_schedule: str = "0 2 * * *"
    min_episodes_before_run: int = 10
    replay_batch_size: int = 32


class ReflectionConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MYELIN_REFLECTION_")

    enabled: bool = True
    trigger_on_failure: bool = True
    surprise_threshold: float = 0.7
    adversarial_reflection: bool = False  # Phase 2


class MyelinConfig(BaseSettings):
    """Root configuration object — one instance per deployment."""

    model_config = SettingsConfigDict(
        env_prefix="MYELIN_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    agent_id: str = "default-agent"
    session_id: str | None = None
    identity_core_path: str = "identity.json"
    memory_tier: str = "private"

    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    postgres: PostgresConfig = Field(default_factory=PostgresConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    budget: CognitiveBudgetConfig = Field(default_factory=CognitiveBudgetConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    dreaming: DreamingConfig = Field(default_factory=DreamingConfig)
    reflection: ReflectionConfig = Field(default_factory=ReflectionConfig)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    telemetry_enabled: bool = True
    telemetry_endpoint: str | None = None


@lru_cache(maxsize=1)
def get_config() -> MyelinConfig:
    return MyelinConfig()
