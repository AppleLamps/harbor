"""Integration tests — full workflow run with real Redis and Postgres via testcontainers.

Requires Docker to be running. Uses Temporal's in-process time-skipping test server.
"""

from __future__ import annotations

import pytest
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

# ---------------------------------------------------------------------------
# Testcontainers fixtures — real Redis 7 and pgvector Postgres 16
# ---------------------------------------------------------------------------

try:
    from testcontainers.postgres import PostgresContainer
    from testcontainers.redis import RedisContainer

    HAS_TESTCONTAINERS = True
except ImportError:
    HAS_TESTCONTAINERS = False

skip_no_docker = pytest.mark.skipif(
    not HAS_TESTCONTAINERS,
    reason="testcontainers not installed or Docker not available",
)


@pytest.fixture(scope="module")
def redis_container():
    with RedisContainer("redis:7") as container:
        yield container


@pytest.fixture(scope="module")
def postgres_container():
    with PostgresContainer(
        "pgvector/pgvector:pg16",
        username="harbor",
        password="harbor",
        dbname="harbor",
    ) as container:
        yield container


@pytest.fixture(scope="module")
def redis_url(redis_container):
    host = redis_container.get_container_host_ip()
    port = redis_container.get_exposed_port(6379)
    return f"redis://{host}:{port}"


@pytest.fixture(scope="module")
def postgres_dsn(postgres_container):
    url = postgres_container.get_connection_url()
    return url.replace("psycopg2", "asyncpg", 1).replace("+asyncpg", "")


# ---------------------------------------------------------------------------
# Test: Full 5-step workflow
# ---------------------------------------------------------------------------

TASK_QUEUE = "test-full-run"


@pytest.mark.integration
@skip_no_docker
@pytest.mark.timeout(120)
async def test_full_5_step_workflow(redis_url, postgres_dsn):
    """Run AgentWorkflow with max_steps=5 and checkpoint_every_n_steps=3.

    Asserts:
    - 5 steps completed with correct step types
    - Episodic memory has 5 entries
    - Semantic memory has >= 1 compaction entry
    - Signature is present
    """
    import redis.asyncio as aioredis

    from harbor.memory.episodic import EpisodicMemory
    from harbor.memory.semantic import SemanticMemory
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

    redis_pool = aioredis.ConnectionPool.from_url(redis_url, decode_responses=True)
    episodic = EpisodicMemory(redis_url, pool=redis_pool)
    semantic = SemanticMemory(postgres_dsn)
    await semantic.init_pool(min_size=1, max_size=3)
    await semantic.ensure_table()

    # Configure activities with real Redis + Postgres, no OpenAI (mock fallback)
    activities.configure(
        openai_client=None,
        redis_url=redis_url,
        postgres_dsn=postgres_dsn,
        redis_pool=redis_pool,
        postgres_pool=semantic._pool,
    )

    agent_id = "test-agent-full"

    # Clear any leftover data
    await episodic.clear(agent_id)

    async with await WorkflowEnvironment.start_time_skipping() as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[AgentWorkflow],
            activities=[
                agent_step,
                check_policy,
                compact_memory,
                detect_drift,
                embed_text,
                load_episodic,
                query_semantic,
                sign_and_store_receipt,
                store_episodic,
            ],
        ):
            result = await env.client.execute_workflow(
                AgentWorkflow.run,
                {
                    "agent_name": agent_id,
                    "model": "gpt-4o-mini",
                    "query": "Explain quantum computing",
                    "max_steps": 5,
                    "checkpoint_every_n_steps": 3,
                    "policy_config": {},
                },
                id=f"{agent_id}-test-1",
                task_queue=TASK_QUEUE,
            )

    # Assert: 5 steps completed
    assert result["steps_executed"] == 5

    # Assert: correct step types
    step_types = [h["step_type"] for h in result["history"]]
    assert step_types == ["think", "act", "observe", "think", "synthesize"]

    # Assert: episodic memory has 5 entries
    entries = await episodic.get_recent(agent_id, n=50)
    assert len(entries) == 5

    # Assert: semantic memory has >= 1 compaction entry (checkpoint at step 3)
    from harbor.memory.semantic import SemanticMemory as SM

    search_results = await semantic.search(
        agent_id=agent_id,
        query_embedding=SM.zero_embedding(1536),
        top_k=10,
    )
    compaction_entries = [
        r for r in search_results if r.get("metadata", {}).get("type") == "compaction"
    ]
    assert len(compaction_entries) >= 1

    # Assert: signature is present
    assert result["signature"]
    assert len(result["signature"]) > 0

    # Cleanup
    await episodic.clear(agent_id)
    await episodic.close()
    await semantic.close()


# ---------------------------------------------------------------------------
# Test: Episodic stream operations
# ---------------------------------------------------------------------------


@pytest.mark.integration
@skip_no_docker
@pytest.mark.timeout(30)
async def test_episodic_stream_operations(redis_url):
    """Direct EpisodicMemory unit test with real Redis."""
    from harbor.memory.episodic import EpisodicMemory

    mem = EpisodicMemory(redis_url)
    agent_id = "test-episodic-ops"

    # Clear first
    await mem.clear(agent_id)

    # Append entries
    id1 = await mem.append(agent_id, 0, "think", "Analyzing the problem")
    id2 = await mem.append(agent_id, 1, "act", "Taking action")
    id3 = await mem.append(agent_id, 2, "observe", "Observing results")

    assert id1 and id2 and id3

    # get_recent returns newest first
    recent = await mem.get_recent(agent_id, n=2)
    assert len(recent) == 2
    assert recent[0]["step"] == 2  # newest
    assert recent[1]["step"] == 1

    # get_window returns oldest first (full range)
    window = await mem.get_window(agent_id)
    assert len(window) == 3
    assert window[0]["step"] == 0  # oldest
    assert window[2]["step"] == 2

    # Verify field types
    assert window[0]["action"] == "think"
    assert window[0]["result"] == "Analyzing the problem"
    assert isinstance(window[0]["id"], str)

    # Clear
    await mem.clear(agent_id)
    after_clear = await mem.get_recent(agent_id, n=10)
    assert len(after_clear) == 0

    await mem.close()


# ---------------------------------------------------------------------------
# Test: Semantic upsert and search
# ---------------------------------------------------------------------------


@pytest.mark.integration
@skip_no_docker
@pytest.mark.timeout(30)
async def test_semantic_upsert_and_search(postgres_dsn):
    """Direct SemanticMemory unit test with real Postgres."""
    from harbor.memory.semantic import SemanticMemory

    mem = SemanticMemory(postgres_dsn)
    await mem.init_pool(min_size=1, max_size=3)
    await mem.ensure_table()

    agent_id = "test-semantic-ops"

    # Create a non-zero embedding for testing
    import numpy as np

    rng = np.random.default_rng(42)
    emb1 = rng.standard_normal(1536).tolist()
    emb2 = rng.standard_normal(1536).tolist()

    # Upsert without source_key (always inserts)
    await mem.upsert(agent_id, "First memory", emb1, metadata={"step": 1})
    await mem.upsert(agent_id, "Second memory", emb2, metadata={"step": 2})

    # Search
    results = await mem.search(agent_id, query_embedding=emb1, top_k=5)
    assert len(results) >= 1
    # First result should be the most similar to emb1
    assert results[0]["content"] == "First memory"
    assert results[0]["similarity"] > 0.9  # Should be very similar to itself
    assert results[0]["metadata"]["step"] == 1

    # compact_and_store with source_key (idempotent)
    zero = SemanticMemory.zero_embedding(1536)
    await mem.compact_and_store(agent_id, "Summary 0-2", zero, "0-2")
    await mem.compact_and_store(agent_id, "Updated summary 0-2", zero, "0-2")

    # Should only have one compaction entry for "0-2" (upserted, not duplicated)
    all_results = await mem.search(agent_id, query_embedding=zero, top_k=20)
    compaction_entries = [
        r
        for r in all_results
        if r.get("metadata", {}).get("type") == "compaction"
        and r.get("metadata", {}).get("step_range") == "0-2"
    ]
    assert len(compaction_entries) == 1
    assert compaction_entries[0]["content"] == "Updated summary 0-2"

    await mem.close()
