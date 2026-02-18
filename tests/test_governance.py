"""Governance unit tests — PII, budget, tool allowlist, signing, serialization.

All tests use mocks for Postgres — no Docker/testcontainers needed.
"""

from __future__ import annotations

import tempfile
import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from harbor.governance.policy import PolicyEnforcer
from harbor.governance.signing import ActionSigner
from harbor.models import ActionReceipt, PolicyConfig, PolicyResult


class _MockAcquireContext:
    """Mimics asyncpg PoolAcquireContext — acquire() returns this directly (not a coroutine)."""

    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *args):
        return False


def _make_mock_pool():
    """Create a mock asyncpg pool that supports async context manager."""
    pool = MagicMock()
    conn = AsyncMock()
    pool.acquire.return_value = _MockAcquireContext(conn)
    return pool, conn


@pytest.mark.asyncio
async def test_pii_detection():
    """PolicyEnforcer.check() detects email, phone, SSN, and credit card patterns."""
    pool, conn = _make_mock_pool()
    config = PolicyConfig(max_spend_usd=100.0, block_pii=True)
    enforcer = PolicyEnforcer(config=config, db_pool=pool)

    # Email
    result = await enforcer.check("agent-1", "act", None, 0.0, "contact me at user@example.com")
    assert not result.allowed
    assert "pii_detected" in result.flagged_rules

    # SSN
    result = await enforcer.check("agent-1", "act", None, 0.0, "my SSN is 123-45-6789")
    assert not result.allowed
    assert "pii_detected" in result.flagged_rules

    # Phone
    result = await enforcer.check("agent-1", "act", None, 0.0, "call me at 555-123-4567")
    assert not result.allowed
    assert "pii_detected" in result.flagged_rules

    # Credit card (Visa)
    result = await enforcer.check("agent-1", "act", None, 0.0, "card number 4111111111111111")
    assert not result.allowed
    assert "pii_detected" in result.flagged_rules

    # Clean text — no PII
    result = await enforcer.check("agent-1", "act", None, 0.0, "the weather is sunny")
    assert result.allowed


@pytest.mark.asyncio
async def test_budget_enforcement():
    """Mock db_pool to simulate spend tracking, verify rejection when over budget."""
    pool, conn = _make_mock_pool()
    config = PolicyConfig(max_spend_usd=5.0, block_pii=False)
    enforcer = PolicyEnforcer(config=config, db_pool=pool)

    # First call: under budget — fetchval returns 3.0
    conn.fetchval = AsyncMock(return_value=3.0)
    result = await enforcer.check("agent-1", "act", None, 3.0, "")
    assert result.allowed

    # Second call: over budget — fetchval returns 8.0 (over 5.0 limit)
    conn.fetchval = AsyncMock(return_value=8.0)
    conn.execute = AsyncMock()  # for rollback
    result = await enforcer.check("agent-1", "act", None, 5.0, "")
    assert not result.allowed
    assert "budget_exceeded" in result.flagged_rules


@pytest.mark.asyncio
async def test_tool_allowlist():
    """Tool not in allowed_tools is rejected; empty allowed_tools allows everything."""
    pool, conn = _make_mock_pool()

    # With allowlist
    config = PolicyConfig(allowed_tools=["web_search", "calculator"], block_pii=False)
    enforcer = PolicyEnforcer(config=config, db_pool=pool)

    result = await enforcer.check("agent-1", "act", "web_search", 0.0, "")
    assert result.allowed

    result = await enforcer.check("agent-1", "act", "shell_exec", 0.0, "")
    assert not result.allowed
    assert "tool_not_allowed" in result.flagged_rules

    # Empty allowlist — everything allowed
    config2 = PolicyConfig(allowed_tools=[], block_pii=False)
    enforcer2 = PolicyEnforcer(config=config2, db_pool=pool)
    result = await enforcer2.check("agent-1", "act", "shell_exec", 0.0, "")
    assert result.allowed


def test_ed25519_sign_verify():
    """ActionSigner: sign a receipt, verify it, mutate receipt, verify fails."""
    with tempfile.TemporaryDirectory() as tmpdir:
        key_path = f"{tmpdir}/test.key"
        signer = ActionSigner(key_path)

        receipt = ActionReceipt(
            receipt_id=str(uuid.uuid4()),
            agent_id="test-agent",
            step=1,
            action="think",
            result="some result",
            timestamp=datetime.now(UTC),
            signature="",
        )

        sig = signer.sign(receipt)
        assert isinstance(sig, str)
        assert len(sig) > 0

        # Verify valid signature
        assert signer.verify(receipt, sig)

        # Mutate receipt — verification should fail
        mutated = receipt.model_copy(update={"result": "tampered"})
        assert not signer.verify(mutated, sig)

        # Public key export
        pub_key = signer.export_public_key()
        assert isinstance(pub_key, str)
        assert len(pub_key) > 0


def test_policy_result_serializable():
    """PolicyResult round-trips through model_dump() / model_validate()."""
    original = PolicyResult(
        allowed=False,
        reason="pii_detected; budget_exceeded",
        flagged_rules=["pii_detected", "budget_exceeded"],
    )
    dumped = original.model_dump()
    restored = PolicyResult.model_validate(dumped)

    assert restored.allowed == original.allowed
    assert restored.reason == original.reason
    assert restored.flagged_rules == original.flagged_rules
    assert dumped == restored.model_dump()
