"""Postgres + pgvector long-term (semantic) memory — vector similarity search."""

from __future__ import annotations

import json

import asyncpg
import numpy as np
import structlog

logger = structlog.get_logger()

ENSURE_TABLE_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS semantic_memory (
    id          BIGSERIAL PRIMARY KEY,
    agent_id    TEXT NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector(1536) NOT NULL,
    metadata    JSONB DEFAULT '{}',
    source_key  TEXT,
    created_at  TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_semantic_embedding
    ON semantic_memory USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 10);
CREATE INDEX IF NOT EXISTS idx_semantic_agent_id
    ON semantic_memory USING btree (agent_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_semantic_agent_source_key
    ON semantic_memory (agent_id, source_key) WHERE source_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_semantic_agent_created
    ON semantic_memory USING btree (agent_id, created_at DESC);
"""

UPSERT_SQL = """
INSERT INTO semantic_memory (agent_id, content, embedding, metadata, source_key)
VALUES ($1, $2, $3, $4, $5)
ON CONFLICT (agent_id, source_key) WHERE source_key IS NOT NULL
DO UPDATE SET content = EXCLUDED.content,
              embedding = EXCLUDED.embedding,
              metadata = EXCLUDED.metadata,
              created_at = now()
"""

INSERT_SQL = """
INSERT INTO semantic_memory (agent_id, content, embedding, metadata)
VALUES ($1, $2, $3, $4)
"""

SEARCH_SQL = """
SELECT content, metadata, 1 - (embedding <=> $1::vector) AS similarity
FROM semantic_memory
WHERE agent_id = $2
ORDER BY embedding <=> $1::vector
LIMIT $3
"""

RECENT_SQL = """
SELECT content, embedding::text, metadata, created_at
FROM semantic_memory
WHERE agent_id = $1
ORDER BY created_at DESC
LIMIT $2
"""


class SemanticMemory:
    """Stores and retrieves long-term memories via pgvector similarity search."""

    def __init__(
        self,
        dsn: str = "postgresql://harbor:harbor@localhost:5432/harbor",
        pool: asyncpg.Pool | None = None,
    ):
        self._dsn = dsn
        self._pool: asyncpg.Pool | None = pool

    async def init_pool(self, min_size: int = 2, max_size: int = 10) -> None:
        """Create the asyncpg connection pool if not already initialized."""
        if self._pool is None:
            self._pool = await asyncpg.create_pool(self._dsn, min_size=min_size, max_size=max_size)
            logger.info("semantic.pool_created", min_size=min_size, max_size=max_size)

    async def _acquire(self):
        """Acquire a connection from the pool, initializing if needed."""
        if self._pool is None:
            await self.init_pool()
        return self._pool.acquire()

    async def ensure_table(self) -> None:
        """Create the semantic_memory table and indexes if they don't exist."""
        async with await self._acquire() as conn:
            await conn.execute(ENSURE_TABLE_SQL)
            logger.info("semantic.table_ensured")

    async def upsert(
        self,
        agent_id: str,
        text: str,
        embedding: list[float],
        metadata: dict | None = None,
        source_key: str | None = None,
    ) -> None:
        """Insert or upsert a memory entry.

        If source_key is provided, an existing row with the same (agent_id, source_key)
        will be replaced. Otherwise, a new row is always inserted.
        """
        vec_str = "[" + ",".join(str(v) for v in embedding) + "]"
        meta_json = json.dumps(metadata or {})
        async with await self._acquire() as conn:
            if source_key is not None:
                await conn.execute(UPSERT_SQL, agent_id, text, vec_str, meta_json, source_key)
            else:
                await conn.execute(INSERT_SQL, agent_id, text, vec_str, meta_json)
            logger.debug("semantic.upsert", agent_id=agent_id, source_key=source_key)

    async def search(
        self, agent_id: str, query_embedding: list[float], top_k: int = 5
    ) -> list[dict]:
        """Find the most similar memories by cosine distance."""
        vec_str = "[" + ",".join(str(v) for v in query_embedding) + "]"
        async with await self._acquire() as conn:
            rows = await conn.fetch(SEARCH_SQL, vec_str, agent_id, top_k)
            results = []
            for r in rows:
                meta = r["metadata"]
                if isinstance(meta, str):
                    meta = json.loads(meta)
                results.append(
                    {
                        "content": r["content"],
                        "similarity": float(r["similarity"]),
                        "metadata": meta,
                    }
                )
            return results

    async def get_recent(self, agent_id: str, n: int = 2) -> list[dict]:
        """Return the n most recently created entries (for drift detection)."""
        async with await self._acquire() as conn:
            rows = await conn.fetch(RECENT_SQL, agent_id, n)
            results = []
            for r in rows:
                meta = r["metadata"]
                if isinstance(meta, str):
                    meta = json.loads(meta)
                # Parse embedding from Postgres vector text format "[0.1,0.2,...]"
                emb_str = r["embedding"]
                embedding = [float(x) for x in emb_str.strip("[]").split(",")]
                results.append(
                    {
                        "content": r["content"],
                        "embedding": embedding,
                        "metadata": meta,
                        "created_at": str(r["created_at"]),
                    }
                )
            return results

    async def compact_and_store(
        self,
        agent_id: str,
        summary_text: str,
        embedding: list[float],
        step_range: str,
    ) -> None:
        """Store a compaction summary, replacing any previous summary for the same step range."""
        await self.upsert(
            agent_id=agent_id,
            text=summary_text,
            embedding=embedding,
            metadata={"type": "compaction", "step_range": step_range},
            source_key=f"compact_{step_range}",
        )
        logger.info("semantic.compacted", agent_id=agent_id, step_range=step_range)

    async def close(self) -> None:
        """Close the connection pool."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @staticmethod
    def zero_embedding(dim: int = 1536) -> list[float]:
        """Return a zero vector — useful as a placeholder."""
        return np.zeros(dim).tolist()
