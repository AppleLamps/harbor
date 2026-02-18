"""Test that workflows survive failures — proving Temporal's durable execution.

Uses Temporal's in-process test server — no Docker needed.
Proves the core value proposition: workflow state is durable across activity failures,
which is the same mechanism that makes workflows survive worker crashes and restarts.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

# --- Track activity call counts and execution order ---
call_log: list[str] = []
step_2_call_count = 0

TASK_QUEUE = "test-restart-survival"


# --- Test-specific activities ---


@activity.defn(name="step_1")
async def step_1_activity() -> str:
    call_log.append("step_1")
    return "step_1_done"


@activity.defn(name="step_2_flaky")
async def step_2_flaky_activity() -> str:
    """Simulates a worker crash: fails on first attempt, succeeds on retry.

    This models what happens when a worker dies mid-activity:
    Temporal detects the failure (via timeout or error) and retries
    on any available worker. The key insight is that step_1's result
    is NOT re-executed — Temporal has it cached in the workflow history.
    """
    global step_2_call_count
    step_2_call_count += 1
    call_log.append(f"step_2_attempt_{step_2_call_count}")
    if step_2_call_count == 1:
        raise RuntimeError("Simulated worker crash during step 2")
    return "step_2_done"


@activity.defn(name="step_3")
async def step_3_activity() -> str:
    call_log.append("step_3")
    return "step_3_done"


# --- Test workflow that runs 3 steps sequentially ---


@workflow.defn(name="TestRestartWorkflow")
class TestRestartWorkflow:
    @workflow.run
    async def run(self) -> dict:
        results = []

        r1 = await workflow.execute_activity(
            step_1_activity,
            start_to_close_timeout=timedelta(seconds=10),
        )
        results.append(r1)

        r2 = await workflow.execute_activity(
            step_2_flaky_activity,
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=RetryPolicy(
                maximum_attempts=5,
                initial_interval=timedelta(seconds=1),
            ),
        )
        results.append(r2)

        r3 = await workflow.execute_activity(
            step_3_activity,
            start_to_close_timeout=timedelta(seconds=10),
        )
        results.append(r3)

        return {"results": results, "steps_executed": len(results)}


@pytest.fixture(autouse=True)
def reset_counters():
    """Reset all global counters before each test."""
    global step_2_call_count
    step_2_call_count = 0
    call_log.clear()


@pytest.mark.timeout(60)
async def test_workflow_retries_failed_activity():
    """Temporal retries a failed activity automatically.

    This is the core mechanism that makes workflows survive worker crashes:
    when a worker dies, the activity times out and Temporal retries it
    on any available worker.
    """
    async with await WorkflowEnvironment.start_time_skipping() as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[TestRestartWorkflow],
            activities=[step_1_activity, step_2_flaky_activity, step_3_activity],
        ):
            result = await env.client.execute_workflow(
                TestRestartWorkflow.run,
                id="test-retry-wf-1",
                task_queue=TASK_QUEUE,
            )

        # All 3 steps completed successfully despite step_2 failing once
        assert result["results"] == ["step_1_done", "step_2_done", "step_3_done"]
        assert result["steps_executed"] == 3

        # step_2 was attempted twice (failed once, then succeeded)
        assert step_2_call_count == 2, f"Expected 2, got {step_2_call_count}"


@pytest.mark.timeout(60)
async def test_completed_steps_not_reexecuted():
    """Completed activities are NOT re-executed on retry.

    When step_2 fails and Temporal retries it, step_1 is NOT called again.
    This proves that Temporal caches completed activity results in the
    workflow history — the same mechanism that makes restart survival work.
    """
    async with await WorkflowEnvironment.start_time_skipping() as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[TestRestartWorkflow],
            activities=[step_1_activity, step_2_flaky_activity, step_3_activity],
        ):
            result = await env.client.execute_workflow(
                TestRestartWorkflow.run,
                id="test-no-reexec-wf-1",
                task_queue=TASK_QUEUE,
            )

        # Verify execution order: step_1 once, step_2 twice, step_3 once
        assert call_log == [
            "step_1",  # Executed once
            "step_2_attempt_1",  # First attempt (fails)
            "step_2_attempt_2",  # Retry (succeeds)
            "step_3",  # Executed once
        ], f"Unexpected execution order: {call_log}"

        # step_1 was called exactly once — NOT re-executed after step_2 failure
        assert call_log.count("step_1") == 1, "step_1 should NOT be re-executed"

        # Final result is correct
        assert result["results"] == ["step_1_done", "step_2_done", "step_3_done"]


@pytest.mark.timeout(60)
async def test_workflow_returns_correct_structure():
    """The workflow returns the expected result structure."""
    # Use a simple workflow where nothing fails
    global step_2_call_count
    step_2_call_count = 1  # Skip the failure path

    async with await WorkflowEnvironment.start_time_skipping() as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[TestRestartWorkflow],
            activities=[step_1_activity, step_2_flaky_activity, step_3_activity],
        ):
            result = await env.client.execute_workflow(
                TestRestartWorkflow.run,
                id="test-structure-wf-1",
                task_queue=TASK_QUEUE,
            )

        assert "results" in result
        assert "steps_executed" in result
        assert result["steps_executed"] == 3
        assert len(result["results"]) == 3
