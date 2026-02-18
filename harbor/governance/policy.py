"""Policy enforcement — async checks for spend, tool allowlists, and PII blocking."""

from __future__ import annotations

import re

import asyncpg
import structlog

from harbor.models import PolicyConfig, PolicyResult

logger = structlog.get_logger()

# PII patterns: email, SSN, phone, credit card (Visa, MC, Amex)
_PII_PATTERNS = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13})\b"),
]

ENSURE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS agent_spend (
    agent_id    TEXT PRIMARY KEY,
    total_usd   DOUBLE PRECISION DEFAULT 0,
    updated_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS agent_policy_violations (
    id              BIGSERIAL PRIMARY KEY,
    agent_id        TEXT NOT NULL,
    step            INT,
    rule_violated   TEXT NOT NULL,
    action_text     TEXT,
    timestamp       TIMESTAMPTZ DEFAULT now()
);
"""

SPEND_UPSERT_SQL = """
INSERT INTO agent_spend (agent_id, total_usd, updated_at)
VALUES ($1, $2, now())
ON CONFLICT (agent_id) DO UPDATE
    SET total_usd = agent_spend.total_usd + $2,
        updated_at = now()
RETURNING total_usd
"""

SPEND_ROLLBACK_SQL = """
UPDATE agent_spend
SET total_usd = agent_spend.total_usd - $2, updated_at = now()
WHERE agent_id = $1
"""

VIOLATION_INSERT_SQL = """
INSERT INTO agent_policy_violations (agent_id, step, rule_violated, action_text)
VALUES ($1, $2, $3, $4)
"""


class PolicyEnforcer:
    """Async policy enforcer backed by Postgres for spend tracking."""

    def __init__(self, config: PolicyConfig, db_pool: asyncpg.Pool):
        self._config = config
        self._pool = db_pool

    @classmethod
    async def ensure_tables(cls, pool: asyncpg.Pool) -> None:
        """Create agent_spend and agent_policy_violations tables."""
        async with pool.acquire() as conn:
            await conn.execute(ENSURE_TABLES_SQL)
            logger.info("policy.tables_ensured")

    async def check(
        self,
        agent_id: str,
        action: str,
        tool: str | None,
        cost_usd: float,
        text: str,
        step: int = 0,
    ) -> PolicyResult:
        """Run all policy checks and return a PolicyResult."""
        flagged: list[str] = []

        # 1. Tool allowlist check
        if tool and self._config.allowed_tools and tool not in self._config.allowed_tools:
            flagged.append("tool_not_allowed")

        # 2. PII check
        if self._config.block_pii and text:
            for pattern in _PII_PATTERNS:
                if pattern.search(text):
                    flagged.append("pii_detected")
                    break

        # 3. Budget check (atomic Postgres upsert)
        if cost_usd > 0:
            async with self._pool.acquire() as conn:
                new_total = await conn.fetchval(SPEND_UPSERT_SQL, agent_id, cost_usd)
                if new_total > self._config.max_spend_usd:
                    # Roll back the increment
                    await conn.execute(SPEND_ROLLBACK_SQL, agent_id, cost_usd)
                    flagged.append("budget_exceeded")

        if flagged:
            reason = "; ".join(flagged)
            # Log violation to Postgres
            try:
                async with self._pool.acquire() as conn:
                    await conn.execute(VIOLATION_INSERT_SQL, agent_id, step, reason, text[:500])
            except Exception:
                logger.warning("policy.violation_log_failed", agent_id=agent_id)
            return PolicyResult(allowed=False, reason=reason, flagged_rules=flagged)

        return PolicyResult(allowed=True)


class PolicyViolation(Exception):
    """Raised when a policy check fails."""
