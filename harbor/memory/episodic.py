"""Redis Streams-backed short-term (episodic) memory — one stream per agent."""

from __future__ import annotations

import redis.asyncio as redis
import structlog

logger = structlog.get_logger()

_DEFAULT_TTL = 30 * 24 * 60 * 60  # 30 days in seconds


class EpisodicMemory:
    """Stores per-agent step history in Redis Streams."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        pool: redis.ConnectionPool | None = None,
        ttl_seconds: int = _DEFAULT_TTL,
    ):
        self._redis_url = redis_url
        self._pool = pool or redis.ConnectionPool.from_url(redis_url, decode_responses=True)
        self._ttl = ttl_seconds

    @staticmethod
    def _key(agent_id: str) -> str:
        return f"harbor:episodic:{agent_id}"

    def _client(self) -> redis.Redis:
        return redis.Redis(connection_pool=self._pool)

    async def append(self, agent_id: str, step: int, action: str, result: str) -> str:
        """Append a step record to the agent's episodic memory stream.

        Returns the stream entry ID.
        """
        key = self._key(agent_id)
        client = self._client()
        try:
            entry_id = await client.xadd(
                key,
                {"step": str(step), "action": action, "result": result},
            )
            await client.expire(key, self._ttl)
            logger.debug("episodic.append", agent_id=agent_id, step=step, entry_id=entry_id)
            return entry_id
        finally:
            await client.aclose()

    async def get_recent(self, agent_id: str, n: int = 20) -> list[dict]:
        """Return the most recent n step records for an agent (newest first)."""
        client = self._client()
        try:
            entries = await client.xrevrange(self._key(agent_id), count=n)
            return [
                {
                    "id": entry_id,
                    "step": int(fields["step"]),
                    "action": fields["action"],
                    "result": fields["result"],
                }
                for entry_id, fields in entries
            ]
        finally:
            await client.aclose()

    async def get_window(self, agent_id: str, start: str = "-", end: str = "+") -> list[dict]:
        """Return step records within a stream ID range (oldest first)."""
        client = self._client()
        try:
            entries = await client.xrange(self._key(agent_id), min=start, max=end)
            return [
                {
                    "id": entry_id,
                    "step": int(fields["step"]),
                    "action": fields["action"],
                    "result": fields["result"],
                }
                for entry_id, fields in entries
            ]
        finally:
            await client.aclose()

    async def clear(self, agent_id: str) -> None:
        """Delete all episodic memory for an agent."""
        client = self._client()
        try:
            await client.delete(self._key(agent_id))
        finally:
            await client.aclose()

    async def close(self) -> None:
        """Close the connection pool."""
        await self._pool.aclose()
