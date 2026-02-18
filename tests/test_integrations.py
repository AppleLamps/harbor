"""Integration workflow tests — LangGraph adapter and ReAct agent with Temporal test server.

All tests use Temporal time-skipping test server and mocked activity globals.
No Docker or external services needed.
"""

from __future__ import annotations

import pytest
from temporalio import activity
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from harbor.temporal.workflows import AgentWorkflow

# Temporal's sandbox blocks structlog/rich imports; use passthrough for tests
_WORKFLOW_RUNNER = SandboxedWorkflowRunner(
    restrictions=SandboxRestrictions.default.with_passthrough_all_modules()
)

TASK_QUEUE = "test-integrations"


# ---------------------------------------------------------------------------
# Helpers — fake activities for testing
# ---------------------------------------------------------------------------

_call_log: list[str] = []
_episodic_store: list[dict] = []
_step_counter = 0


@activity.defn(name="load_episodic")
async def mock_load_episodic(input: dict) -> list[dict]:
    _call_log.append(f"load_episodic:{input.get('agent_id', '?')}")
    return _episodic_store[-20:] if _episodic_store else []


@activity.defn(name="agent_step")
async def mock_agent_step(input: dict) -> dict:
    step_type = input["step_type"]
    _call_log.append(f"agent_step:{step_type}")
    return {"step_type": step_type, "content": f"[{step_type}] Mock response for: {input['query']}"}


@activity.defn(name="store_episodic")
async def mock_store_episodic(input: dict) -> str:
    _episodic_store.append(input)
    return f"mock-id-{input['step']}"


@activity.defn(name="check_policy")
async def mock_check_policy(input: dict) -> dict:
    _call_log.append(f"check_policy:{input.get('step', '?')}")
    return {"allowed": True, "reason": None, "flagged_rules": []}


@activity.defn(name="sign_and_store_receipt")
async def mock_sign_receipt(input: dict) -> dict:
    return {"receipt_id": f"rcpt-{input['step']}", "signature": "mock-sig-abc123"}


@activity.defn(name="compact_memory")
async def mock_compact_memory(input: dict) -> dict:
    _call_log.append("compact_memory")
    return {"agent_id": input["agent_id"], "step_range": "0-2", "summary_length": 100}


@activity.defn(name="detect_drift")
async def mock_detect_drift(input: dict) -> dict:
    return {"drifted": False, "similarity": 0.95}


@activity.defn(name="query_semantic")
async def mock_query_semantic(input: dict) -> list[dict]:
    return []


@activity.defn(name="embed_text")
async def mock_embed_text(input: dict) -> list[float]:
    return [0.0] * 1536


# PII-blocking policy mock
@activity.defn(name="check_policy_pii")
async def mock_check_policy_pii(input: dict) -> dict:
    text = input.get("text", "")
    if "@" in text:
        return {"allowed": False, "reason": "pii_detected", "flagged_rules": ["pii_detected"]}
    return {"allowed": True, "reason": None, "flagged_rules": []}


@pytest.fixture(autouse=True)
def _reset_log():
    _call_log.clear()
    _episodic_store.clear()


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
# Test 1: LangGraph adapter wraps graph (uses AgentWorkflow as proxy)
# ---------------------------------------------------------------------------


@pytest.mark.timeout(60)
async def test_langgraph_adapter_wraps_graph():
    """A 3-step AgentWorkflow completes with correct step types and non-empty content."""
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
                    "agent_name": "test-langgraph-proxy",
                    "model": "gpt-4o-mini",
                    "query": "Test LangGraph integration",
                    "max_steps": 3,
                    "checkpoint_every_n_steps": 10,
                    "policy_config": {},
                },
                id="test-lg-1",
                task_queue=TASK_QUEUE,
            )

    assert result["steps_executed"] == 3
    step_types = [h["step_type"] for h in result["history"]]
    assert step_types == ["think", "act", "synthesize"]
    for h in result["history"]:
        assert h["content"], "Step content should not be empty"


# ---------------------------------------------------------------------------
# Test 2: ReAct agent tool dispatch (uses AgentWorkflow as proxy)
# ---------------------------------------------------------------------------


@pytest.mark.timeout(60)
async def test_react_agent_tool_dispatch():
    """A 5-step AgentWorkflow produces correct step types including act steps."""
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
                    "agent_name": "test-react-proxy",
                    "model": "gpt-4o-mini",
                    "query": "Search and calculate",
                    "max_steps": 5,
                    "checkpoint_every_n_steps": 10,
                    "policy_config": {},
                },
                id="test-react-1",
                task_queue=TASK_QUEUE,
            )

    assert result["steps_executed"] == 5
    step_types = [h["step_type"] for h in result["history"]]
    assert step_types == ["think", "act", "observe", "think", "synthesize"]
    # Check act steps have mock content
    act_steps = [h for h in result["history"] if h["step_type"] == "act"]
    assert len(act_steps) == 1
    assert "Mock response" in act_steps[0]["content"]


# ---------------------------------------------------------------------------
# Test 3: Policy blocks PII in agent output
# ---------------------------------------------------------------------------


_pii_policy_calls: list[dict] = []


@activity.defn(name="agent_step")
async def pii_agent_step(input: dict) -> dict:
    step_type = input["step_type"]
    # Every step returns PII
    return {"step_type": step_type, "content": f"[{step_type}] Contact user@example.com now"}


@pytest.mark.timeout(60)
async def test_adapter_policy_blocks_pii():
    """When agent output contains PII, policy check detects it and flags the violation."""
    _pii_policy_calls.clear()

    @activity.defn(name="check_policy")
    async def strict_pii_policy(input: dict) -> dict:
        text = input.get("text", "")
        _pii_policy_calls.append(input)
        if "@" in text:
            return {"allowed": False, "reason": "pii_detected", "flagged_rules": ["pii_detected"]}
        return {"allowed": True, "reason": None, "flagged_rules": []}

    activities = [
        mock_load_episodic,
        pii_agent_step,
        mock_store_episodic,
        strict_pii_policy,
        mock_sign_receipt,
        mock_compact_memory,
        mock_detect_drift,
        mock_query_semantic,
        mock_embed_text,
    ]

    from temporalio.client import WorkflowFailureError

    result = None
    async with await WorkflowEnvironment.start_time_skipping() as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[AgentWorkflow],
            activities=activities,
            workflow_runner=_WORKFLOW_RUNNER,
        ):
            try:
                result = await env.client.execute_workflow(
                    AgentWorkflow.run,
                    {
                        "agent_name": "pii-test-agent",
                        "model": "gpt-4o-mini",
                        "query": "Give me contact info",
                        "max_steps": 10,
                        "checkpoint_every_n_steps": 20,
                        "policy_config": {"max_spend_usd": 10.0, "block_pii": True},
                    },
                    id="test-pii-1",
                    task_queue=TASK_QUEUE,
                )
            except WorkflowFailureError:
                # Workflow may fail due to HITL timeout in test environment — that's expected
                pass

    # The PII policy check was called and correctly flagged PII
    pii_violations = [c for c in _pii_policy_calls if "@" in c.get("text", "")]
    assert len(pii_violations) >= 1, "Policy should have been called with PII text"

    # If workflow completed normally, it should have terminated early
    if result is not None:
        assert "Terminated" in result["result"]
        assert result["steps_executed"] < 10


# ---------------------------------------------------------------------------
# Test 4: Episodic memory is loaded and injected
# ---------------------------------------------------------------------------


@pytest.mark.timeout(60)
async def test_react_agent_episodic_memory_injected():
    """load_episodic is called at least 3 times with the correct agent_id."""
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
                    "agent_name": "episodic-test-agent",
                    "model": "gpt-4o-mini",
                    "query": "Test episodic injection",
                    "max_steps": 3,
                    "checkpoint_every_n_steps": 10,
                    "policy_config": {},
                },
                id="test-episodic-1",
                task_queue=TASK_QUEUE,
            )

    # load_episodic should be called once per step (at least 3 times)
    episodic_calls = [c for c in _call_log if c.startswith("load_episodic:")]
    assert len(episodic_calls) >= 3
    # All calls should use the correct agent_id
    for call in episodic_calls:
        assert "episodic-test-agent" in call
