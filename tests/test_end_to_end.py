"""End-to-end integration test — real Redis + Postgres + Temporal test server.

Requires Docker. Run with: pytest --run-integration -v tests/test_end_to_end.py
"""

from __future__ import annotations

import tempfile

import pytest
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

TASK_QUEUE = "test-e2e"


@pytest.mark.integration
@pytest.mark.timeout(120)
async def test_full_workflow_with_receipts_and_memory(redis_url, postgres_dsn):
    """Full 5-step AgentWorkflow with real Redis, Postgres, and Temporal.

    Verifies:
    - 5 receipts in Postgres with valid Ed25519 signatures
    - 5 episodic entries in Redis
    - >= 1 compaction in semantic_memory
    - Correct step type sequence: think, act, observe, think, synthesize
    """
    import asyncpg
    import redis.asyncio as aioredis

    from harbor.governance.signing import ActionSigner
    from harbor.memory.episodic import EpisodicMemory
    from harbor.memory.semantic import SemanticMemory
    from harbor.models import ActionReceipt
    from harbor.temporal import activities
    from harbor.temporal.activities import (
        agent_step,
        check_policy,
        compact_memory,
        detect_drift,
        embed_text,
        load_episodic,
        query_semantic,
        sign_and_store_receipt,
        store_episodic,
    )
    from harbor.temporal.workflows import AgentWorkflow

    # Setup real connections
    redis_pool = aioredis.ConnectionPool.from_url(redis_url, decode_responses=True)
    episodic = EpisodicMemory(redis_url, pool=redis_pool)

    pg_pool = await asyncpg.create_pool(postgres_dsn, min_size=1, max_size=3)
    semantic = SemanticMemory(postgres_dsn, pool=pg_pool)
    await semantic.ensure_table()

    # Create signing key in temp dir
    with tempfile.TemporaryDirectory() as tmpdir:
        signer = ActionSigner(f"{tmpdir}/test.key")

        # Ensure governance tables
        await ActionSigner.ensure_table(pg_pool)
        from harbor.governance.policy import PolicyEnforcer

        await PolicyEnforcer.ensure_tables(pg_pool)

        # Configure activities with real stores
        activities.configure(
            openai_client=None,  # mock fallback
            redis_url=redis_url,
            postgres_dsn=postgres_dsn,
            action_signer=signer,
            redis_pool=redis_pool,
            postgres_pool=pg_pool,
        )

        agent_id = "e2e-test-agent"
        await episodic.clear(agent_id)

        # Clean up any prior receipts
        async with pg_pool.acquire() as conn:
            await conn.execute("DELETE FROM action_receipts WHERE agent_id = $1", agent_id)

        # Run workflow
        async with await WorkflowEnvironment.start_time_skipping() as env:
            async with Worker(
                env.client,
                task_queue=TASK_QUEUE,
                workflows=[AgentWorkflow],
                activities=[
                    agent_step,
                    store_episodic,
                    load_episodic,
                    query_semantic,
                    compact_memory,
                    embed_text,
                    check_policy,
                    sign_and_store_receipt,
                    detect_drift,
                ],
            ):
                result = await env.client.execute_workflow(
                    AgentWorkflow.run,
                    {
                        "agent_name": agent_id,
                        "model": "gpt-4o-mini",
                        "query": "Explain the water cycle",
                        "max_steps": 5,
                        "checkpoint_every_n_steps": 3,
                        "policy_config": {"max_spend_usd": 10.0, "block_pii": True},
                    },
                    id=f"{agent_id}-e2e-1",
                    task_queue=TASK_QUEUE,
                )

        # --- Assertions ---

        # 1. 5 steps completed with correct types
        assert result["steps_executed"] == 5
        step_types = [h["step_type"] for h in result["history"]]
        assert step_types == ["think", "act", "observe", "think", "synthesize"]

        # 2. 5 receipts in Postgres with valid signatures
        async with pg_pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT receipt_id, agent_id, step, action, result, timestamp, signature "
                "FROM action_receipts WHERE agent_id = $1 ORDER BY step",
                agent_id,
            )
        assert len(rows) == 5, f"Expected 5 receipts, got {len(rows)}"

        for row in rows:
            receipt = ActionReceipt(
                receipt_id=row["receipt_id"],
                agent_id=row["agent_id"],
                step=row["step"],
                action=row["action"],
                result=row["result"],
                timestamp=row["timestamp"],
                signature=row["signature"],
            )
            step = row["step"]
            assert signer.verify(receipt, row["signature"]), f"Invalid sig for step {step}"

        # 3. 5 episodic entries in Redis
        entries = await episodic.get_recent(agent_id, n=50)
        assert len(entries) == 5, f"Expected 5 episodic entries, got {len(entries)}"

        # 4. >= 1 compaction in semantic_memory (checkpoint at step 3)
        search_results = await semantic.search(
            agent_id=agent_id,
            query_embedding=SemanticMemory.zero_embedding(1536),
            top_k=10,
        )
        compaction_entries = [
            r for r in search_results if r.get("metadata", {}).get("type") == "compaction"
        ]
        assert len(compaction_entries) >= 1, "Expected at least 1 compaction entry"

        # 5. Signature is present
        assert result["signature"]
        assert len(result["signature"]) > 0

    # Cleanup
    await episodic.clear(agent_id)
    await episodic.close()
    await pg_pool.close()
