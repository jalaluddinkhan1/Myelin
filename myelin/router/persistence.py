"""
Router weight persistence — load weights from PostgreSQL on startup,
save after every flush_weight_updates() call.

This ensures the router's learned weights survive restarts.
"""

from __future__ import annotations

from datetime import datetime, timezone

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from myelin.core.config import PostgresConfig
from myelin.core.types import RouterWeights

logger = structlog.get_logger(__name__)


class RouterWeightStore:
    """Persists and loads RouterWeights per agent_id."""

    def __init__(self, config: PostgresConfig) -> None:
        self._config = config
        self._engine: AsyncEngine | None = None
        self._session_factory: sessionmaker | None = None  # type: ignore[type-arg]

    async def connect(self) -> None:
        self._engine = create_async_engine(self._config.dsn, echo=False)
        self._session_factory = sessionmaker(
            self._engine, class_=AsyncSession, expire_on_commit=False
        )

    async def disconnect(self) -> None:
        if self._engine:
            await self._engine.dispose()

    async def load(self, agent_id: str) -> RouterWeights:
        """Load persisted weights. Returns defaults if no record exists."""
        try:
            async with self._session() as session:
                result = await session.execute(
                    text("SELECT * FROM router_weights WHERE agent_id = :agent_id"),
                    {"agent_id": agent_id},
                )
                row = result.mappings().first()

            if not row:
                logger.info("router_weights.not_found_using_defaults", agent_id=agent_id)
                return RouterWeights()

            weights = RouterWeights(
                alpha=row["alpha"],
                beta=row["beta"],
                gamma=row["gamma"],
                delta=row["delta"],
                epsilon=row["epsilon"],
                zeta=row["zeta"],
                eta=row["eta"],
                theta=row["theta"],
            )
            logger.info(
                "router_weights.loaded",
                agent_id=agent_id,
                version=row["version"],
            )
            return weights
        except Exception as e:
            logger.warning("router_weights.load_failed", error=str(e), agent_id=agent_id)
            return RouterWeights()

    async def save(self, agent_id: str, weights: RouterWeights) -> None:
        """Upsert weights for an agent."""
        try:
            async with self._session() as session:
                await session.execute(
                    text("""
                        INSERT INTO router_weights
                            (agent_id, alpha, beta, gamma, delta, epsilon,
                             zeta, eta, theta, updated_at, version)
                        VALUES
                            (:agent_id, :alpha, :beta, :gamma, :delta, :epsilon,
                             :zeta, :eta, :theta, :now, 1)
                        ON CONFLICT (agent_id) DO UPDATE SET
                            alpha      = EXCLUDED.alpha,
                            beta       = EXCLUDED.beta,
                            gamma      = EXCLUDED.gamma,
                            delta      = EXCLUDED.delta,
                            epsilon    = EXCLUDED.epsilon,
                            zeta       = EXCLUDED.zeta,
                            eta        = EXCLUDED.eta,
                            theta      = EXCLUDED.theta,
                            updated_at = EXCLUDED.updated_at,
                            version    = router_weights.version + 1
                    """),
                    {
                        "agent_id": agent_id,
                        "alpha": weights.alpha,
                        "beta": weights.beta,
                        "gamma": weights.gamma,
                        "delta": weights.delta,
                        "epsilon": weights.epsilon,
                        "zeta": weights.zeta,
                        "eta": weights.eta,
                        "theta": weights.theta,
                        "now": datetime.now(timezone.utc),
                    },
                )
                await session.commit()
            logger.debug("router_weights.saved", agent_id=agent_id)
        except Exception as e:
            logger.warning("router_weights.save_failed", error=str(e), agent_id=agent_id)

    def _session(self) -> AsyncSession:
        if self._session_factory is None:
            raise RuntimeError("RouterWeightStore not connected.")
        return self._session_factory()  # type: ignore[return-value]
