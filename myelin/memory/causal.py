"""
Causal Memory Store — Neo4j DAG.

Stores cause-effect chains as a directed acyclic graph.
Enables counterfactual queries: "what would have happened if X instead of Y?"
Enables root-cause analysis: "trace the chain that led to this outcome."
"""

from __future__ import annotations

import json
from typing import Any

import structlog
from neo4j import AsyncDriver, AsyncGraphDatabase

from myelin.core.config import Neo4jConfig
from myelin.core.types import (
    CQLQuery,
    CausalMemory,
    CausalStrength,
    Counterfactual,
    MemoryType,
)
from myelin.memory.base import MemoryStore

logger = structlog.get_logger(__name__)


class CausalStore(MemoryStore[CausalMemory]):
    memory_type = MemoryType.CAUSAL

    def __init__(self, config: Neo4jConfig) -> None:
        self._config = config
        self._driver: AsyncDriver | None = None

    async def connect(self) -> None:
        self._driver = AsyncGraphDatabase.driver(
            self._config.uri,
            auth=(self._config.username, self._config.password.get_secret_value()),
            max_connection_pool_size=self._config.max_connection_pool_size,
        )
        await self._run_migrations()
        logger.info("causal_store.connected")

    async def disconnect(self) -> None:
        if self._driver:
            await self._driver.close()

    async def health_check(self) -> bool:
        try:
            driver = self._driver_or_raise()
            async with driver.session(database=self._config.database) as session:
                await session.run("RETURN 1")
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def write(self, memory: CausalMemory) -> str:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            await session.execute_write(self._write_tx, memory)
        logger.debug("causal_store.written", memory_id=memory.id)
        return memory.id

    async def read(self, memory_id: str) -> CausalMemory | None:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            return await session.execute_read(self._read_tx, memory_id)

    async def update(self, memory: CausalMemory) -> None:
        await self.write(memory)

    async def delete(self, memory_id: str) -> None:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            await session.run(
                "MATCH (n:CausalEvent {id: $id}) DETACH DELETE n", id=memory_id
            )
        logger.info("causal_store.deleted", memory_id=memory_id)

    async def query(self, query: CQLQuery) -> list[CausalMemory]:
        driver = self._driver_or_raise()
        params: dict[str, Any] = {"limit": query.limit}
        filters = ["1=1"]

        if query.agent_id:
            filters.append("n.agent_id = $agent_id")
            params["agent_id"] = query.agent_id

        where = " AND ".join(filters)
        cypher = f"""
        MATCH (n:CausalEvent)
        WHERE {where}
        RETURN n
        ORDER BY n.centrality_score DESC
        LIMIT $limit
        """
        async with driver.session(database=self._config.database) as session:
            result = await session.run(cypher, **params)
            records = await result.data()

        return [self._node_to_memory(r["n"]) for r in records]

    async def count(self, agent_id: str) -> int:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            result = await session.run(
                "MATCH (n:CausalEvent {agent_id: $agent_id}) RETURN count(n) AS cnt",
                agent_id=agent_id,
            )
            record = await result.single()
            return record["cnt"] if record else 0

    # ------------------------------------------------------------------
    # Causal-specific queries
    # ------------------------------------------------------------------

    async def trace_causal_path(
        self,
        from_event_id: str,
        to_event_id: str,
        max_hops: int = 5,
    ) -> list[list[CausalMemory]]:
        """
        Find all causal paths from one event to another.
        Returns a list of paths, each path is an ordered list of CausalMemory nodes.
        """
        driver = self._driver_or_raise()
        cypher = f"""
        MATCH path = (start:CausalEvent {{id: $from_id}})
                      -[:CAUSES*1..{max_hops}]->
                      (end:CausalEvent {{id: $to_id}})
        RETURN [n IN nodes(path) | n] AS path_nodes
        LIMIT 10
        """
        async with driver.session(database=self._config.database) as session:
            result = await session.run(cypher, from_id=from_event_id, to_id=to_event_id)
            records = await result.data()

        paths = []
        for record in records:
            path = [self._node_to_memory(n) for n in record["path_nodes"]]
            paths.append(path)
        return paths

    async def get_counterfactuals(self, event_id: str) -> list[Counterfactual]:
        """Retrieve stored counterfactuals for an event."""
        memory = await self.read(event_id)
        if not memory:
            return []
        return memory.counterfactuals

    async def compute_centrality(self, agent_id: str) -> dict[str, float]:
        """
        Compute degree centrality for all causal events of an agent.
        Returns {event_id: centrality_score}.
        """
        driver = self._driver_or_raise()
        cypher = """
        MATCH (n:CausalEvent {agent_id: $agent_id})
        OPTIONAL MATCH (n)-[out:CAUSES]->()
        OPTIONAL MATCH ()-[inn:CAUSES]->(n)
        WITH n, count(DISTINCT out) AS out_degree, count(DISTINCT inn) AS in_degree
        RETURN n.id AS id, (out_degree + in_degree) AS degree
        """
        async with driver.session(database=self._config.database) as session:
            result = await session.run(cypher, agent_id=agent_id)
            records = await result.data()

        if not records:
            return {}

        max_degree = max((r["degree"] for r in records), default=1) or 1
        centrality = {r["id"]: r["degree"] / max_degree for r in records}

        # Write centrality back to nodes
        async with driver.session(database=self._config.database) as session:
            for event_id, score in centrality.items():
                await session.run(
                    "MATCH (n:CausalEvent {id: $id}) SET n.centrality_score = $score",
                    id=event_id,
                    score=score,
                )

        return centrality

    # ------------------------------------------------------------------
    # Transactions
    # ------------------------------------------------------------------

    @staticmethod
    async def _write_tx(tx: Any, memory: CausalMemory) -> None:
        counterfactuals_json = json.dumps([c.model_dump() for c in memory.counterfactuals])
        embedding_json = json.dumps(memory.embedding) if memory.embedding else "[]"

        await tx.run(
            """
            MERGE (n:CausalEvent {id: $id})
            SET n.event_description = $desc,
                n.agent_id = $agent_id,
                n.tier = $tier,
                n.timestamp = $timestamp,
                n.centrality_score = $centrality,
                n.confidence = $confidence,
                n.emotional_salience = $salience,
                n.episode_id = $episode_id,
                n.counterfactuals = $counterfactuals,
                n.embedding = $embedding,
                n.created_at = $created_at,
                n.updated_at = $updated_at,
                n.last_accessed_at = $last_accessed_at,
                n.access_count = $access_count
            """,
            id=memory.id,
            desc=memory.event_description,
            agent_id=memory.agent_id,
            tier=memory.tier,
            timestamp=memory.timestamp.isoformat(),
            centrality=memory.centrality_score,
            confidence=memory.confidence,
            salience=memory.emotional_salience,
            episode_id=memory.episode_id,
            counterfactuals=counterfactuals_json,
            embedding=embedding_json,
            created_at=memory.created_at.isoformat(),
            updated_at=memory.updated_at.isoformat(),
            last_accessed_at=memory.last_accessed_at.isoformat(),
            access_count=memory.access_count,
        )

        for parent_link in memory.causal_parents:
            await tx.run(
                """
                MATCH (parent:CausalEvent {id: $parent_id})
                MATCH (child:CausalEvent {id: $child_id})
                MERGE (parent)-[r:CAUSES]->(child)
                SET r.strength = $strength, r.relation = $relation
                """,
                parent_id=parent_link.target_event_id,
                child_id=memory.id,
                strength=parent_link.strength,
                relation=parent_link.relation,
            )

        for child_link in memory.causal_children:
            await tx.run(
                """
                MATCH (parent:CausalEvent {id: $parent_id})
                MATCH (child:CausalEvent {id: $child_id})
                MERGE (parent)-[r:CAUSES]->(child)
                SET r.strength = $strength, r.relation = $relation
                """,
                parent_id=memory.id,
                child_id=child_link.target_event_id,
                strength=child_link.strength,
                relation=child_link.relation,
            )

    @staticmethod
    async def _read_tx(tx: Any, memory_id: str) -> CausalMemory | None:
        result = await tx.run(
            """
            MATCH (n:CausalEvent {id: $id})
            OPTIONAL MATCH (parent)-[pin:CAUSES]->(n)
            OPTIONAL MATCH (n)-[pout:CAUSES]->(child)
            RETURN n,
                   collect(DISTINCT {id: parent.id, strength: pin.strength, rel: pin.relation}) AS parents,
                   collect(DISTINCT {id: child.id, strength: pout.strength, rel: pout.relation}) AS children
            """,
            id=memory_id,
        )
        record = await result.single()
        if not record:
            return None

        return CausalStore._record_to_memory(record)

    @staticmethod
    def _record_to_memory(record: Any) -> CausalMemory:
        node = record["n"]
        raw_parents = record.get("parents", [])
        raw_children = record.get("children", [])

        parents = [
            CausalStrength(target_event_id=p["id"], strength=p["strength"] or 1.0, relation=p["rel"] or "causes")
            for p in raw_parents if p.get("id")
        ]
        children = [
            CausalStrength(target_event_id=c["id"], strength=c["strength"] or 1.0, relation=c["rel"] or "causes")
            for c in raw_children if c.get("id")
        ]

        raw_cf = node.get("counterfactuals", "[]")
        counterfactuals = [Counterfactual(**cf) for cf in json.loads(raw_cf if isinstance(raw_cf, str) else "[]")]
        embedding_raw = node.get("embedding", "[]")
        embedding = json.loads(embedding_raw) if isinstance(embedding_raw, str) else embedding_raw

        from datetime import datetime
        def _dt(v: Any) -> datetime:
            return datetime.fromisoformat(str(v)) if v else datetime.now()

        return CausalMemory(
            id=node["id"],
            agent_id=node["agent_id"],
            tier=node.get("tier", "private"),
            event_description=node["event_description"],
            timestamp=_dt(node.get("timestamp")),
            centrality_score=node.get("centrality_score", 0.0),
            confidence=node.get("confidence", 1.0),
            emotional_salience=node.get("emotional_salience", 0.0),
            episode_id=node.get("episode_id"),
            causal_parents=parents,
            causal_children=children,
            counterfactuals=counterfactuals,
            embedding=embedding or None,
            created_at=_dt(node.get("created_at")),
            updated_at=_dt(node.get("updated_at")),
            last_accessed_at=_dt(node.get("last_accessed_at")),
            access_count=node.get("access_count", 0),
        )

    @staticmethod
    def _node_to_memory(node: Any) -> CausalMemory:
        class _Rec:
            def __init__(self, n: Any) -> None:
                self.n = n
                self.parents: list[Any] = []
                self.children: list[Any] = []

            def get(self, key: str, default: Any = None) -> Any:
                if key == "n":
                    return self.n
                if key == "parents":
                    return self.parents
                if key == "children":
                    return self.children
                return default

        return CausalStore._record_to_memory(_Rec(node))

    def _driver_or_raise(self) -> AsyncDriver:
        if self._driver is None:
            raise RuntimeError("CausalStore not connected.")
        return self._driver

    async def _run_migrations(self) -> None:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            await session.run(
                "CREATE CONSTRAINT causal_id IF NOT EXISTS "
                "FOR (n:CausalEvent) REQUIRE n.id IS UNIQUE"
            )
            await session.run(
                "CREATE INDEX causal_agent IF NOT EXISTS "
                "FOR (n:CausalEvent) ON (n.agent_id)"
            )
        logger.info("causal_store.migrations_complete")
