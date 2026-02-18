"""Memory compaction and drift detection tests — unit tests for compaction and cosine similarity.

No Docker needed — uses Temporal time-skipping test server and mocks.
"""

from __future__ import annotations

import pytest
from temporalio import activity
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from harbor.temporal.activities import _cosine_similarity
from harbor.temporal.workflows import AgentWorkflow

_WORKFLOW_RUNNER = SandboxedWorkflowRunner(
    restrictions=SandboxRestrictions.default.with_passthrough_all_modules()
)

TASK_QUEUE = "test-compaction"

_compact_calls: list[dict] = []


# ---------------------------------------------------------------------------
# Mock activities for compaction tests
# ---------------------------------------------------------------------------


@activity.defn(name="load_episodic")
async def mock_load_episodic(input: dict) -> list[dict]:
    n = input.get("n", 20)
    # Return fake entries
    return [
        {"id": f"id-{i}", "step": str(i), "action": "think", "result": f"Step {i} result"}
        for i in range(min(n, 5))
    ]


@activity.defn(name="agent_step")
async def mock_agent_step(input: dict) -> dict:
    step_type = input["step_type"]
    return {"step_type": step_type, "content": f"[{step_type}] Mock response"}


@activity.defn(name="store_episodic")
async def mock_store_episodic(input: dict) -> str:
    return f"mock-id-{input['step']}"


@activity.defn(name="check_policy")
async def mock_check_policy(input: dict) -> dict:
    return {"allowed": True, "reason": None, "flagged_rules": []}


@activity.defn(name="sign_and_store_receipt")
async def mock_sign_receipt(input: dict) -> dict:
    return {"receipt_id": f"rcpt-{input['step']}", "signature": "mock-sig"}


@activity.defn(name="compact_memory")
async def mock_compact_memory(input: dict) -> dict:
    _compact_calls.append(input)
    return {
        "agent_id": input["agent_id"],
        "step_range": "0-2",
        "summary_length": len(str(input.get("steps", []))),
    }


@activity.defn(name="detect_drift")
async def mock_detect_drift(input: dict) -> dict:
    return {"drifted": False, "similarity": 0.95}


@activity.defn(name="query_semantic")
async def mock_query_semantic(input: dict) -> list[dict]:
    return []


@activity.defn(name="embed_text")
async def mock_embed_text(input: dict) -> list[float]:
    return [0.0] * 1536


@pytest.fixture(autouse=True)
def _reset():
    _compact_calls.clear()


ALL_ACTIVITIES = [
    mock_load_episodic,
    mock_agent_step,
    mock_store_episodic,
    mock_check_policy,
    mock_sign_receipt,
    mock_compact_memory,
    mock_detect_drift,
    mock_query_semantic,
    mock_embed_text,
]


# ---------------------------------------------------------------------------
# Test 1: Compaction triggered at checkpoint
# ---------------------------------------------------------------------------


@pytest.mark.timeout(60)
async def test_compaction_triggered_at_checkpoint():
    """With max_steps=5 and checkpoint_every=3, compact_memory is called once at step 3."""
    async with await WorkflowEnvironment.start_time_skipping() as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[AgentWorkflow],
            activities=ALL_ACTIVITIES,
            workflow_runner=_WORKFLOW_RUNNER,
        ):
            result = await env.client.execute_workflow(
                AgentWorkflow.run,
                {
                    "agent_name": "compact-test",
                    "model": "gpt-4o-mini",
                    "query": "Test compaction",
                    "max_steps": 5,
                    "checkpoint_every_n_steps": 3,
                    "policy_config": {},
                },
                id="test-compact-1",
                task_queue=TASK_QUEUE,
            )

    assert result["steps_executed"] == 5
    # Compaction should be triggered at step index 2 (step 3, index 0-based)
    assert len(_compact_calls) == 1
    assert _compact_calls[0]["agent_id"] == "compact-test"


# ---------------------------------------------------------------------------
# Test 2: Extractive summary stored
# ---------------------------------------------------------------------------


@pytest.mark.timeout(60)
async def test_extractive_summary_stored():
    """compact_memory activity receives correct agent_id and step data."""
    async with await WorkflowEnvironment.start_time_skipping() as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[AgentWorkflow],
            activities=ALL_ACTIVITIES,
            workflow_runner=_WORKFLOW_RUNNER,
        ):
            await env.client.execute_workflow(
                AgentWorkflow.run,
                {
                    "agent_name": "summary-test",
                    "model": "gpt-4o-mini",
                    "query": "Test summary storage",
                    "max_steps": 4,
                    "checkpoint_every_n_steps": 3,
                    "policy_config": {},
                },
                id="test-summary-1",
                task_queue=TASK_QUEUE,
            )

    assert len(_compact_calls) == 1
    call = _compact_calls[0]
    assert call["agent_id"] == "summary-test"
    assert "steps" in call
    assert len(call["steps"]) > 0


# ---------------------------------------------------------------------------
# Test 3: Drift detection — low similarity
# ---------------------------------------------------------------------------


def test_drift_detection_low_similarity():
    """Zero embedding vs random embedding gives cosine similarity ~ 0.0."""
    zero_emb = [0.0] * 100
    # Non-zero random-like embedding
    import random

    random.seed(42)
    rand_emb = [random.gauss(0, 1) for _ in range(100)]

    similarity = _cosine_similarity(zero_emb, rand_emb)
    assert similarity == 0.0, f"Expected 0.0, got {similarity}"


# ---------------------------------------------------------------------------
# Test 4: Drift detection — high similarity
# ---------------------------------------------------------------------------


def test_drift_detection_high_similarity():
    """Same embedding should give cosine similarity of 1.0."""
    emb = [0.1 * i for i in range(100)]
    similarity = _cosine_similarity(emb, emb)
    assert similarity > 0.99, f"Expected ~1.0, got {similarity}"


# ---------------------------------------------------------------------------
# Test 5: Cosine similarity unit tests
# ---------------------------------------------------------------------------


def test_cosine_similarity_unit():
    """Pure math tests on _cosine_similarity."""
    # Identical vectors -> 1.0
    a = [1.0, 2.0, 3.0]
    assert abs(_cosine_similarity(a, a) - 1.0) < 1e-9

    # Orthogonal vectors -> 0.0
    x = [1.0, 0.0]
    y = [0.0, 1.0]
    assert abs(_cosine_similarity(x, y)) < 1e-9

    # Zero vector -> 0.0
    z = [0.0, 0.0, 0.0]
    assert _cosine_similarity(z, a) == 0.0
    assert _cosine_similarity(a, z) == 0.0
    assert _cosine_similarity(z, z) == 0.0

    # Opposite vectors -> -1.0
    neg_a = [-1.0, -2.0, -3.0]
    assert abs(_cosine_similarity(a, neg_a) - (-1.0)) < 1e-9
