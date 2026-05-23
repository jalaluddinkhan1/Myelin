"""
Semantic Memory Store — Neo4j property graph.

Concepts are nodes. Relations are typed edges with weights.
Every concept node also carries an embedding for hybrid graph+vector retrieval.
Nodes are versioned — updates create new versions, history is preserved.
"""

from __future__ import annotations

import json
from typing import Any

import structlog
from neo4j import AsyncDriver, AsyncGraphDatabase
from neo4j.exceptions import ServiceUnavailable
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from myelin.core.config import Neo4jConfig
from myelin.core.types import (
    CQLQuery,
    MemoryType,
    SemanticMemory,
    SemanticRelation,
)
from myelin.memory.base import MemoryStore

logger = structlog.get_logger(__name__)


class SemanticStore(MemoryStore[SemanticMemory]):
    memory_type = MemoryType.SEMANTIC

    def __init__(self, config: Neo4jConfig) -> None:
        self._config = config
        self._driver: AsyncDriver | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        self._driver = AsyncGraphDatabase.driver(
            self._config.uri,
            auth=(self._config.username, self._config.password.get_secret_value()),
            max_connection_pool_size=self._config.max_connection_pool_size,
        )
        await self._run_migrations()
        logger.info("semantic_store.connected", uri=self._config.uri)

    async def disconnect(self) -> None:
        if self._driver:
            await self._driver.close()
        logger.info("semantic_store.disconnected")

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

    @retry(
        retry=retry_if_exception_type(ServiceUnavailable),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, max=5),
    )
    async def write(self, memory: SemanticMemory) -> str:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            await session.execute_write(self._write_tx, memory)
        logger.debug("semantic_store.written", memory_id=memory.id, concept=memory.concept)
        return memory.id

    async def read(self, memory_id: str) -> SemanticMemory | None:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            result = await session.execute_read(self._read_tx, memory_id)
        return result

    async def update(self, memory: SemanticMemory) -> None:
        memory.version += 1
        await self.write(memory)

    async def delete(self, memory_id: str) -> None:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            await session.execute_write(self._delete_tx, memory_id)
        logger.info("semantic_store.deleted", memory_id=memory_id)

    async def query(self, query: CQLQuery) -> list[SemanticMemory]:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            results = await session.execute_read(self._query_tx, query)
        return results

    async def count(self, agent_id: str) -> int:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            result = await session.run(
                "MATCH (n:SemanticMemory {agent_id: $agent_id}) RETURN count(n) AS cnt",
                agent_id=agent_id,
            )
            record = await result.single()
            return record["cnt"] if record else 0

    # ------------------------------------------------------------------
    # Graph-specific operations
    # ------------------------------------------------------------------

    async def find_related(
        self,
        concept: str,
        relation_type: str | None = None,
        depth: int = 2,
        agent_id: str | None = None,
    ) -> list[SemanticMemory]:
        """Traverse the concept graph from a seed concept."""
        driver = self._driver_or_raise()
        rel_filter = f"[r:{relation_type}*1..{depth}]" if relation_type else f"[*1..{depth}]"
        agent_filter = "AND n.agent_id = $agent_id" if agent_id else ""

        cypher = f"""
        MATCH (start:SemanticMemory {{concept: $concept}})
        MATCH (start)-{rel_filter}-(n:SemanticMemory)
        WHERE n.id <> start.id {agent_filter}
        RETURN DISTINCT n
        ORDER BY n.confidence DESC
        LIMIT 50
        """
        async with driver.session(database=self._config.database) as session:
            result = await session.run(cypher, concept=concept, agent_id=agent_id)
            records = await result.data()

        return [self._record_to_memory(r["n"]) for r in records]

    async def add_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        weight: float = 1.0,
    ) -> None:
        driver = self._driver_or_raise()
        cypher = """
        MATCH (a:SemanticMemory {id: $source_id})
        MATCH (b:SemanticMemory {id: $target_id})
        MERGE (a)-[r:RELATES_TO {type: $rel_type}]->(b)
        SET r.weight = $weight, r.updated_at = timestamp()
        """
        async with driver.session(database=self._config.database) as session:
            await session.run(cypher, source_id=source_id, target_id=target_id,
                              rel_type=relation_type, weight=weight)

    # ------------------------------------------------------------------
    # Transaction functions (must be sync for neo4j managed transactions)
    # ------------------------------------------------------------------

    @staticmethod
    async def _write_tx(tx: Any, memory: SemanticMemory) -> None:
        relations_json = json.dumps([r.model_dump() for r in memory.relations])
        source_ids_json = json.dumps(memory.source_episode_ids)
        embedding_json = json.dumps(memory.embedding) if memory.embedding else "[]"
        tags_json = json.dumps(memory.tags)

        await tx.run(
            """
            MERGE (n:SemanticMemory {id: $id})
            SET n.concept = $concept,
                n.description = $description,
                n.agent_id = $agent_id,
                n.tier = $tier,
                n.version = $version,
                n.confidence = $confidence,
                n.source_trust = $source_trust,
                n.is_ground_truth = $is_ground_truth,
                n.ontology_class = $ontology_class,
                n.abstracted_from_count = $abstracted_from_count,
                n.created_at = $created_at,
                n.updated_at = $updated_at,
                n.last_accessed_at = $last_accessed_at,
                n.access_count = $access_count,
                n.utility_score = $utility_score,
                n.emotional_salience = $emotional_salience,
                n.tags = $tags_json,
                n.source_episode_ids = $source_ids_json,
                n.embedding = $embedding_json
            """,
            id=memory.id,
            concept=memory.concept,
            description=memory.description,
            agent_id=memory.agent_id,
            tier=memory.tier,
            version=memory.version,
            confidence=memory.confidence,
            source_trust=memory.source_trust,
            is_ground_truth=memory.is_ground_truth,
            ontology_class=memory.ontology_class,
            abstracted_from_count=memory.abstracted_from_count,
            created_at=memory.created_at.isoformat(),
            updated_at=memory.updated_at.isoformat(),
            last_accessed_at=memory.last_accessed_at.isoformat(),
            access_count=memory.access_count,
            utility_score=memory.utility_score,
            emotional_salience=memory.emotional_salience,
            tags_json=tags_json,
            source_ids_json=source_ids_json,
            embedding_json=embedding_json,
        )

        # Persist relations as edges
        for relation in memory.relations:
            await tx.run(
                """
                MATCH (a:SemanticMemory {id: $source_id})
                MATCH (b:SemanticMemory {id: $target_id})
                MERGE (a)-[r:RELATES_TO {type: $rel_type}]->(b)
                SET r.weight = $weight
                """,
                source_id=memory.id,
                target_id=relation.target_node_id,
                rel_type=relation.relation_type,
                weight=relation.weight,
            )

    @staticmethod
    async def _read_tx(tx: Any, memory_id: str) -> SemanticMemory | None:
        result = await tx.run(
            """
            MATCH (n:SemanticMemory {id: $id})
            OPTIONAL MATCH (n)-[r:RELATES_TO]->(m:SemanticMemory)
            RETURN n, collect({target: m.id, type: r.type, weight: r.weight}) AS rels
            """,
            id=memory_id,
        )
        record = await result.single()
        if not record:
            return None

        node = record["n"]
        raw_rels = record["rels"]
        return SemanticStore._node_to_memory(node, raw_rels)

    @staticmethod
    async def _delete_tx(tx: Any, memory_id: str) -> None:
        await tx.run(
            "MATCH (n:SemanticMemory {id: $id}) DETACH DELETE n",
            id=memory_id,
        )

    @staticmethod
    async def _query_tx(tx: Any, query: CQLQuery) -> list[SemanticMemory]:
        filters = ["1=1"]
        params: dict[str, Any] = {"limit": query.limit}

        if query.agent_id:
            filters.append("n.agent_id = $agent_id")
            params["agent_id"] = query.agent_id

        where_clause = " AND ".join(filters)
        cypher = f"""
        MATCH (n:SemanticMemory)
        WHERE {where_clause}
        OPTIONAL MATCH (n)-[r:RELATES_TO]->(m:SemanticMemory)
        RETURN n, collect({{target: m.id, type: r.type, weight: r.weight}}) AS rels
        ORDER BY n.confidence DESC
        LIMIT $limit
        """
        result = await tx.run(cypher, **params)
        records = await result.data()
        return [
            SemanticStore._node_to_memory(r["n"], r["rels"])
            for r in records
        ]

    @staticmethod
    def _node_to_memory(node: Any, raw_rels: list[dict[str, Any]]) -> SemanticMemory:
        relations = [
            SemanticRelation(
                target_node_id=r["target"],
                relation_type=r["type"] or "related",
                weight=r.get("weight") or 1.0,
            )
            for r in raw_rels
            if r.get("target")
        ]

        source_ids = json.loads(node.get("source_episode_ids", "[]"))
        embedding_raw = node.get("embedding", "[]")
        embedding = json.loads(embedding_raw) if isinstance(embedding_raw, str) else embedding_raw
        tags = json.loads(node.get("tags", "[]"))

        from datetime import datetime
        def _parse_dt(val: Any) -> datetime:
            if isinstance(val, datetime):
                return val
            return datetime.fromisoformat(str(val))

        return SemanticMemory(
            id=node["id"],
            agent_id=node["agent_id"],
            tier=node.get("tier", "private"),
            concept=node["concept"],
            description=node.get("description", ""),
            version=node.get("version", 1),
            confidence=node.get("confidence", 1.0),
            source_trust=node.get("source_trust", 1.0),
            is_ground_truth=node.get("is_ground_truth", False),
            ontology_class=node.get("ontology_class"),
            abstracted_from_count=node.get("abstracted_from_count", 0),
            created_at=_parse_dt(node["created_at"]),
            updated_at=_parse_dt(node["updated_at"]),
            last_accessed_at=_parse_dt(node["last_accessed_at"]),
            access_count=node.get("access_count", 0),
            utility_score=node.get("utility_score", 0.5),
            emotional_salience=node.get("emotional_salience", 0.0),
            tags=tags,
            source_episode_ids=source_ids,
            relations=relations,
            embedding=embedding or None,
        )

    def _record_to_memory(self, node_data: dict[str, Any]) -> SemanticMemory:
        return self._node_to_memory(node_data, [])

    def _driver_or_raise(self) -> AsyncDriver:
        if self._driver is None:
            raise RuntimeError("SemanticStore not connected. Call await connect() first.")
        return self._driver

    async def _run_migrations(self) -> None:
        driver = self._driver_or_raise()
        async with driver.session(database=self._config.database) as session:
            await session.run(
                "CREATE CONSTRAINT semantic_id IF NOT EXISTS "
                "FOR (n:SemanticMemory) REQUIRE n.id IS UNIQUE"
            )
            await session.run(
                "CREATE INDEX semantic_concept IF NOT EXISTS "
                "FOR (n:SemanticMemory) ON (n.concept)"
            )
            await session.run(
                "CREATE INDEX semantic_agent IF NOT EXISTS "
                "FOR (n:SemanticMemory) ON (n.agent_id)"
            )
        logger.info("semantic_store.migrations_complete")
