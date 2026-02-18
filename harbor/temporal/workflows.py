"""Temporal workflow — deterministic ReAct loop with governance, HITL, and drift detection."""

from __future__ import annotations

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from harbor.temporal.activities import (
        agent_step,
        check_policy,
        compact_memory,
        detect_drift,
        load_episodic,
        sign_and_store_receipt,
        store_episodic,
    )

    # Integration activities — imported conditionally
    try:
        from harbor.integrations._activities import (
            agent_step_with_tools,
            dispatch_tool,
            execute_langgraph_node,
        )

        _HAS_INTEGRATIONS = True
    except ImportError:
        _HAS_INTEGRATIONS = False

_STEP_CYCLE = ["think", "act", "observe"]


def _step_type(step_idx: int, max_steps: int) -> str:
    """Determine the step type for a given step index.

    Last step is always 'synthesize'; others cycle through think -> act -> observe.
    """
    if step_idx == max_steps - 1:
        return "synthesize"
    return _STEP_CYCLE[step_idx % len(_STEP_CYCLE)]


@workflow.defn
class AgentWorkflow:
    """Orchestrates a variable-length ReAct loop with governance, HITL, and drift detection.

    Step sequence for max_steps=5:
      think(0) -> act(1) -> observe(2) -> think(3) -> synthesize(4)
    """

    def __init__(self) -> None:
        self._paused = False
        self._hitl_pending: bool = False
        self._hitl_decision: str | None = None  # "approved" or "rejected"
        self._violation_count: int = 0
        self._drift_count: int = 0

    @workflow.signal
    async def pause(self) -> None:
        self._paused = True

    @workflow.signal
    async def resume(self) -> None:
        self._paused = False

    @workflow.signal
    async def hitl_approve(self) -> None:
        self._hitl_decision = "approved"
        self._hitl_pending = False

    @workflow.signal
    async def hitl_reject(self) -> None:
        self._hitl_decision = "rejected"
        self._hitl_pending = False

    async def _enter_hitl(self) -> None:
        """Pause for human-in-the-loop review. Waits up to 24h."""
        self._hitl_pending = True
        self._hitl_decision = None
        timed_out = not await workflow.wait_condition(
            lambda: not self._hitl_pending, timeout=timedelta(hours=24)
        )
        if timed_out:
            self._hitl_decision = "rejected"

    @workflow.run
    async def run(self, input: dict) -> dict:
        """Execute the agent workflow.

        input: {agent_name, model, query, max_steps, checkpoint_every_n_steps, policy_config}
        returns: {agent_name, result, steps_executed, history, signature}
        """
        agent_name = input["agent_name"]
        model = input.get("model", "gpt-4o-mini")
        query = input["query"]
        max_steps = input.get("max_steps", 5)
        checkpoint_every = input.get("checkpoint_every_n_steps", 10)
        policy_config = input.get("policy_config", {})

        history: list[dict] = []
        last_signature: str = ""

        retry = RetryPolicy(
            maximum_attempts=3,
            initial_interval=timedelta(seconds=1),
        )

        for step_idx in range(max_steps):
            # Honor pause signal
            await workflow.wait_condition(lambda: not self._paused)

            step_type = _step_type(step_idx, max_steps)

            # Load recent episodic context
            episodic_context = await workflow.execute_activity(
                load_episodic,
                {"agent_id": agent_name, "n": 20},
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )

            # Run the LLM step
            step_result = await workflow.execute_activity(
                agent_step,
                {
                    "agent_name": agent_name,
                    "model": model,
                    "step_type": step_type,
                    "query": query,
                    "history": history,
                    "episodic_context": episodic_context,
                },
                start_to_close_timeout=timedelta(seconds=120),
                retry_policy=retry,
            )

            history.append(step_result)

            # Persist to episodic memory
            await workflow.execute_activity(
                store_episodic,
                {
                    "agent_id": agent_name,
                    "step": step_idx,
                    "action": step_type,
                    "result": step_result["content"],
                },
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )

            # --- Governance: policy check ---
            policy_result = await workflow.execute_activity(
                check_policy,
                {
                    "agent_id": agent_name,
                    "step": step_idx,
                    "action": step_type,
                    "tool": None,
                    "cost_usd": 0.0,
                    "text": step_result["content"],
                    "policy_config": policy_config,
                },
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )

            if not policy_result["allowed"]:
                self._violation_count += 1
                if self._violation_count >= 3:
                    return {
                        "agent_name": agent_name,
                        "result": f"Terminated: policy violations ({policy_result['reason']})",
                        "steps_executed": len(history),
                        "history": history,
                        "signature": last_signature,
                    }
                # Enter HITL
                await self._enter_hitl()
                if self._hitl_decision != "approved":
                    return {
                        "agent_name": agent_name,
                        "result": f"Terminated: HITL rejected ({policy_result['reason']})",
                        "steps_executed": len(history),
                        "history": history,
                        "signature": last_signature,
                    }

            # --- Governance: sign and store receipt ---
            receipt = await workflow.execute_activity(
                sign_and_store_receipt,
                {
                    "agent_id": agent_name,
                    "step": step_idx,
                    "action": step_type,
                    "result": step_result["content"],
                },
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )
            last_signature = receipt["signature"]

            # Checkpoint: compact episodic memory into semantic memory
            is_checkpoint = (step_idx + 1) % checkpoint_every == 0
            is_last_step = step_idx == max_steps - 1
            if is_checkpoint and not is_last_step:
                recent = await workflow.execute_activity(
                    load_episodic,
                    {"agent_id": agent_name, "n": checkpoint_every},
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=retry,
                )
                await workflow.execute_activity(
                    compact_memory,
                    {"agent_id": agent_name, "steps": recent},
                    start_to_close_timeout=timedelta(seconds=30),
                    retry_policy=retry,
                )

                # --- Governance: drift detection at checkpoints ---
                drift = await workflow.execute_activity(
                    detect_drift,
                    {"agent_id": agent_name, "goal_text": query},
                    start_to_close_timeout=timedelta(seconds=30),
                    retry_policy=retry,
                )
                if drift["drifted"]:
                    self._drift_count += 1
                    if self._drift_count >= 2:
                        await self._enter_hitl()
                        if self._hitl_decision != "approved":
                            return {
                                "agent_name": agent_name,
                                "result": "Terminated: drift detected, HITL rejected or timed out",
                                "steps_executed": len(history),
                                "history": history,
                                "signature": last_signature,
                            }
                else:
                    self._drift_count = 0  # reset on non-drift

        return {
            "agent_name": agent_name,
            "result": history[-1]["content"],
            "steps_executed": len(history),
            "history": history,
            "signature": last_signature,
        }


# ---------------------------------------------------------------------------
# LangGraph Workflow — DAG traversal with governance
# ---------------------------------------------------------------------------


def _find_start_node(edges: list[dict]) -> str | None:
    """Find the first node after __start__ in the edge list."""
    for edge in edges:
        if edge.get("from") == "__start__":
            return edge["to"]
    return None


def _next_node(
    current: str,
    edges: list[dict],
    conditional_edges: list[dict],
    state: dict,
) -> str | None:
    """Determine the next node in the graph traversal.

    For conditional edges, uses state["__next__"] to resolve the target.
    Returns None or "__end__" to stop traversal.
    """
    # Check if state specifies the next node explicitly
    explicit_next = state.get("__next__")
    if explicit_next:
        return explicit_next

    # Check conditional edges first
    for ce in conditional_edges:
        if ce["from"] == current and ce.get("targets"):
            # Default to first target
            return ce["targets"][0]

    # Then check regular edges
    for edge in edges:
        if edge["from"] == current:
            return edge["to"]

    return "__end__"


@workflow.defn
class LangGraphWorkflow:
    """Orchestrates a LangGraph DAG with governance, HITL, and drift detection.

    Each graph node is executed as a Temporal activity via execute_langgraph_node.
    """

    def __init__(self) -> None:
        self._paused = False
        self._hitl_pending: bool = False
        self._hitl_decision: str | None = None
        self._violation_count: int = 0
        self._drift_count: int = 0

    @workflow.signal
    async def pause(self) -> None:
        self._paused = True

    @workflow.signal
    async def resume(self) -> None:
        self._paused = False

    @workflow.signal
    async def hitl_approve(self) -> None:
        self._hitl_decision = "approved"
        self._hitl_pending = False

    @workflow.signal
    async def hitl_reject(self) -> None:
        self._hitl_decision = "rejected"
        self._hitl_pending = False

    async def _enter_hitl(self) -> None:
        self._hitl_pending = True
        self._hitl_decision = None
        timed_out = not await workflow.wait_condition(
            lambda: not self._hitl_pending, timeout=timedelta(hours=24)
        )
        if timed_out:
            self._hitl_decision = "rejected"

    @workflow.run
    async def run(self, input: dict) -> dict:
        """Execute a LangGraph DAG with governance.

        input: {agent_name, task, initial_state, graph_structure, ...}
        returns: {agent_name, result, nodes_executed, history, signature, final_state}
        """
        agent_name = input["agent_name"]
        task = input.get("task", "")
        state = dict(input.get("initial_state", {}))
        graph = input.get("graph_structure", {})
        checkpoint_every = input.get("checkpoint_every_n_steps", 10)
        policy_config = input.get("policy_config", {})

        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])
        conditional_edges = graph.get("conditional_edges", [])

        history: list[dict] = []
        last_signature: str = ""
        nodes_executed: list[str] = []

        retry = RetryPolicy(
            maximum_attempts=3,
            initial_interval=timedelta(seconds=1),
        )

        # Find starting node
        current_node = _find_start_node(edges)
        if current_node is None and nodes:
            current_node = nodes[0]

        step_idx = 0
        max_nodes = len(nodes) * 3  # safety limit

        while current_node and current_node != "__end__" and step_idx < max_nodes:
            await workflow.wait_condition(lambda: not self._paused)

            # 1. Load episodic context
            await workflow.execute_activity(
                load_episodic,
                {"agent_id": agent_name, "n": 20},
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )

            # 2. Policy check before node execution
            policy_result = await workflow.execute_activity(
                check_policy,
                {
                    "agent_id": agent_name,
                    "step": step_idx,
                    "action": current_node,
                    "tool": None,
                    "cost_usd": 0.0,
                    "text": str(state),
                    "policy_config": policy_config,
                },
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )

            if not policy_result["allowed"]:
                self._violation_count += 1
                if self._violation_count >= 3:
                    return {
                        "agent_name": agent_name,
                        "result": f"Terminated: policy violations ({policy_result['reason']})",
                        "nodes_executed": nodes_executed,
                        "history": history,
                        "signature": last_signature,
                        "final_state": state,
                    }
                await self._enter_hitl()
                if self._hitl_decision != "approved":
                    return {
                        "agent_name": agent_name,
                        "result": f"Terminated: HITL rejected ({policy_result['reason']})",
                        "nodes_executed": nodes_executed,
                        "history": history,
                        "signature": last_signature,
                        "final_state": state,
                    }

            # 3. Execute the node
            node_result = await workflow.execute_activity(
                execute_langgraph_node,
                {"node_name": current_node, "state": state},
                start_to_close_timeout=timedelta(seconds=120),
                retry_policy=retry,
            )

            # 4. Merge state update
            state_update = node_result.get("state_update", {})
            state.update(state_update)
            nodes_executed.append(current_node)
            history.append(
                {
                    "node": current_node,
                    "state_update": state_update,
                    "step_idx": step_idx,
                }
            )

            # 5. Store in episodic memory
            await workflow.execute_activity(
                store_episodic,
                {
                    "agent_id": agent_name,
                    "step": step_idx,
                    "action": current_node,
                    "result": str(state_update),
                },
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )

            # 6. Sign and store receipt
            receipt = await workflow.execute_activity(
                sign_and_store_receipt,
                {
                    "agent_id": agent_name,
                    "step": step_idx,
                    "action": current_node,
                    "result": str(state_update),
                },
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )
            last_signature = receipt["signature"]

            # 7. Checkpoint at interval
            is_checkpoint = (step_idx + 1) % checkpoint_every == 0
            if is_checkpoint:
                recent = await workflow.execute_activity(
                    load_episodic,
                    {"agent_id": agent_name, "n": checkpoint_every},
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=retry,
                )
                await workflow.execute_activity(
                    compact_memory,
                    {"agent_id": agent_name, "steps": recent},
                    start_to_close_timeout=timedelta(seconds=30),
                    retry_policy=retry,
                )
                drift = await workflow.execute_activity(
                    detect_drift,
                    {"agent_id": agent_name, "goal_text": task},
                    start_to_close_timeout=timedelta(seconds=30),
                    retry_policy=retry,
                )
                if drift["drifted"]:
                    self._drift_count += 1
                    if self._drift_count >= 2:
                        await self._enter_hitl()
                        if self._hitl_decision != "approved":
                            return {
                                "agent_name": agent_name,
                                "result": "Terminated: drift detected",
                                "nodes_executed": nodes_executed,
                                "history": history,
                                "signature": last_signature,
                                "final_state": state,
                            }
                else:
                    self._drift_count = 0

            # 8. Find next node
            current_node = _next_node(current_node, edges, conditional_edges, state)
            # Clear __next__ after consuming it
            state.pop("__next__", None)
            step_idx += 1

        # Build result from final state
        result_text = state.get("summary") or state.get("result") or str(state)

        return {
            "agent_name": agent_name,
            "result": result_text,
            "nodes_executed": nodes_executed,
            "history": history,
            "signature": last_signature,
            "final_state": state,
        }


# ---------------------------------------------------------------------------
# ReAct Tool Workflow — OpenAI function-calling loop with governance
# ---------------------------------------------------------------------------


@workflow.defn
class ReActToolWorkflow:
    """Orchestrates an OpenAI ReAct agent with function-calling tool dispatch.

    Each iteration:
    1. Call LLM with tools
    2. If no tool_calls -> final answer -> done
    3. For each tool_call -> policy check -> dispatch -> store
    """

    def __init__(self) -> None:
        self._paused = False
        self._hitl_pending: bool = False
        self._hitl_decision: str | None = None
        self._violation_count: int = 0
        self._drift_count: int = 0

    @workflow.signal
    async def pause(self) -> None:
        self._paused = True

    @workflow.signal
    async def resume(self) -> None:
        self._paused = False

    @workflow.signal
    async def hitl_approve(self) -> None:
        self._hitl_decision = "approved"
        self._hitl_pending = False

    @workflow.signal
    async def hitl_reject(self) -> None:
        self._hitl_decision = "rejected"
        self._hitl_pending = False

    async def _enter_hitl(self) -> None:
        self._hitl_pending = True
        self._hitl_decision = None
        timed_out = not await workflow.wait_condition(
            lambda: not self._hitl_pending, timeout=timedelta(hours=24)
        )
        if timed_out:
            self._hitl_decision = "rejected"

    @workflow.run
    async def run(self, input: dict) -> dict:
        """Execute the ReAct tool-use loop.

        input: {agent_name, task, system_prompt, tools, model, max_iterations,
                checkpoint_every_n_steps, policy_config}
        returns: {agent_name, result, steps_executed, history, signature}
        """
        agent_name = input["agent_name"]
        task = input.get("task", "")
        system_prompt = input.get("system_prompt", "You are a helpful assistant.")
        tools = input.get("tools", [])
        model = input.get("model", "gpt-4o-mini")
        max_iterations = input.get("max_iterations", 30)
        checkpoint_every = input.get("checkpoint_every_n_steps", 10)
        policy_config = input.get("policy_config", {})

        history: list[dict] = []
        messages: list[dict] = [{"role": "user", "content": task}]
        last_signature: str = ""
        step_idx = 0

        retry = RetryPolicy(
            maximum_attempts=3,
            initial_interval=timedelta(seconds=1),
        )

        for iteration in range(max_iterations):
            await workflow.wait_condition(lambda: not self._paused)

            # 1. Load episodic context
            await workflow.execute_activity(
                load_episodic,
                {"agent_id": agent_name, "n": 20},
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )

            # 2. Call LLM with tools
            llm_result = await workflow.execute_activity(
                agent_step_with_tools,
                {
                    "agent_name": agent_name,
                    "model": model,
                    "system_prompt": system_prompt,
                    "messages": messages,
                    "tools": tools,
                },
                start_to_close_timeout=timedelta(seconds=120),
                retry_policy=retry,
            )

            # 3. Store LLM response in episodic memory
            await workflow.execute_activity(
                store_episodic,
                {
                    "agent_id": agent_name,
                    "step": step_idx,
                    "action": llm_result["step_type"],
                    "result": llm_result["content"],
                },
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=retry,
            )

            history.append(llm_result)
            tool_calls = llm_result.get("tool_calls", [])

            # 4. If no tool_calls -> final answer
            if not tool_calls:
                # Policy check on final answer
                policy_result = await workflow.execute_activity(
                    check_policy,
                    {
                        "agent_id": agent_name,
                        "step": step_idx,
                        "action": "final_answer",
                        "tool": None,
                        "cost_usd": 0.0,
                        "text": llm_result["content"],
                        "policy_config": policy_config,
                    },
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=retry,
                )

                if not policy_result["allowed"]:
                    self._violation_count += 1
                    if self._violation_count >= 3:
                        return {
                            "agent_name": agent_name,
                            "result": f"Terminated: policy violations ({policy_result['reason']})",
                            "steps_executed": len(history),
                            "history": history,
                            "signature": last_signature,
                        }

                # Sign final receipt
                receipt = await workflow.execute_activity(
                    sign_and_store_receipt,
                    {
                        "agent_id": agent_name,
                        "step": step_idx,
                        "action": "final_answer",
                        "result": llm_result["content"],
                    },
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=retry,
                )
                last_signature = receipt["signature"]
                break

            # 5. Process each tool call
            messages.append(
                {
                    "role": "assistant",
                    "content": llm_result["content"],
                    "tool_calls": tool_calls,
                }
            )

            for tc in tool_calls:
                step_idx += 1
                func_name = tc["function"]["name"]
                func_args_raw = tc["function"]["arguments"]

                # Parse arguments
                import json as _json

                try:
                    if isinstance(func_args_raw, str):
                        func_args = _json.loads(func_args_raw)
                    else:
                        func_args = func_args_raw
                except (ValueError, TypeError):
                    func_args = {}

                # Policy check on tool call
                policy_result = await workflow.execute_activity(
                    check_policy,
                    {
                        "agent_id": agent_name,
                        "step": step_idx,
                        "action": "tool_call",
                        "tool": func_name,
                        "cost_usd": 0.0,
                        "text": str(func_args),
                        "policy_config": policy_config,
                    },
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=retry,
                )

                if not policy_result["allowed"]:
                    self._violation_count += 1
                    tool_result_str = f"Tool blocked by policy: {policy_result['reason']}"
                else:
                    # Dispatch tool
                    tool_result = await workflow.execute_activity(
                        dispatch_tool,
                        {"tool_name": func_name, "arguments": func_args},
                        start_to_close_timeout=timedelta(seconds=60),
                        retry_policy=retry,
                    )
                    tool_result_str = tool_result["result"]

                # Store tool observation in episodic memory
                await workflow.execute_activity(
                    store_episodic,
                    {
                        "agent_id": agent_name,
                        "step": step_idx,
                        "action": f"tool:{func_name}",
                        "result": tool_result_str,
                    },
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=retry,
                )

                # Sign and store receipt for tool call
                receipt = await workflow.execute_activity(
                    sign_and_store_receipt,
                    {
                        "agent_id": agent_name,
                        "step": step_idx,
                        "action": f"tool:{func_name}",
                        "result": tool_result_str,
                    },
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=retry,
                )
                last_signature = receipt["signature"]

                # Add tool result to messages for next LLM call
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": tool_result_str,
                    }
                )

                history.append(
                    {
                        "step_type": f"tool:{func_name}",
                        "content": tool_result_str,
                    }
                )

            step_idx += 1

            # Checkpoint at interval
            is_checkpoint = (step_idx) % checkpoint_every == 0
            if is_checkpoint:
                recent = await workflow.execute_activity(
                    load_episodic,
                    {"agent_id": agent_name, "n": checkpoint_every},
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=retry,
                )
                await workflow.execute_activity(
                    compact_memory,
                    {"agent_id": agent_name, "steps": recent},
                    start_to_close_timeout=timedelta(seconds=30),
                    retry_policy=retry,
                )

        return {
            "agent_name": agent_name,
            "result": history[-1]["content"] if history else "",
            "steps_executed": len(history),
            "history": history,
            "signature": last_signature,
        }
