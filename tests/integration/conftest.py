"""
Integration test fixtures.

Requires the docker-compose stack running:
    docker compose up -d

Set MYELIN_RUN_INTEGRATION=1 to opt-in; tests are skipped otherwise.
"""

from __future__ import annotations

import os
import pytest
import pytest_asyncio

from myelin.core.config import MyelinConfig, get_config
from myelin.fabric.fabric import HybridMemoryFabric

RUN_INTEGRATION = os.getenv("MYELIN_RUN_INTEGRATION", "").lower() in ("1", "true", "yes")

skip_if_no_integration = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="Set MYELIN_RUN_INTEGRATION=1 to run integration tests",
)


@pytest_asyncio.fixture(scope="session")
async def config() -> MyelinConfig:
    return get_config()


@pytest_asyncio.fixture(scope="session")
async def fabric(config: MyelinConfig) -> HybridMemoryFabric:  # type: ignore[misc]
    f = HybridMemoryFabric.from_config(config)
    await f.connect()
    yield f
    await f.disconnect()
