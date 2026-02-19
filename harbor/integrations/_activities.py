"""Integration-specific Temporal activities.

LangGraph node execution, tool dispatch, and ReAct steps.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import structlog
from opentelemetry import trace
from temporalio import activity

logger = structlog.get_logger()
_tracer = trace.get_tracer("harbor.integrations")

# Module-level registries — populated by adapters before workflow starts
_node_registry: dict[str, Callable] = {}
_tool_registry: dict[str, Callable] = {}
_openai_client = None


def configure_integrations(
    openai_client=None,
    node_registry: dict[str, Callable] | None = None,
    tool_registry: dict[str, Callable] | None = None,
) -> None:
    """Called by Runtime to inject dependencies before the worker starts."""
    global _openai_client, _node_registry, _tool_registry
    if openai_client is not None:
        _openai_client = openai_client
    if node_registry is not None:
        _node_registry.update(node_registry)
    if tool_registry is not None:
        _tool_registry.update(tool_registry)


def register_graph(compiled_graph) -> None:
    """Populate _node_registry from a compiled LangGraph graph's nodes.

    Each node function is registered by its name so the Temporal activity
    can look it up at execution time (functions can't be serialized).
    """
    global _node_registry
    try:
        nodes = compiled_graph.nodes
        for name, node in nodes.items():
            if name not in ("__start__", "__end__"):
                _node_registry[name] = node
        logger.info("integrations.graph_registered", node_count=len(_node_registry))
    except AttributeError:
        # Fallback for graph-like objects without .nodes
        logger.warning("integrations.register_graph_fallback", msg="Graph has no .nodes attribute")


def register_tools(tool_impls: dict[str, Callable]) -> None:
    """Populate _tool_registry with tool name -> implementation mappings."""
    global _tool_registry
    _tool_registry.update(tool_impls)
    logger.info("integrations.tools_registered", tool_count=len(_tool_registry))


@activity.defn
async def execute_langgraph_node(input: dict) -> dict:
    """Execute a registered LangGraph node by name.

    input: {node_name, state}
    returns: {node_name, state_update}
    """
    node_name = input["node_name"]
    state = input.get("state", {})

    with _tracer.start_as_current_span(
        "execute_langgraph_node",
        attributes={"node_name": node_name},
    ):
        node_fn = _node_registry.get(node_name)
        if node_fn is None:
            available = list(_node_registry.keys())
            raise ValueError(f"Node '{node_name}' not found in registry. Available: {available}")

        activity.logger.info(f"Executing LangGraph node: {node_name}")

        if asyncio.iscoroutinefunction(node_fn):
            state_update = await node_fn(state)
        else:
            state_update = node_fn(state)

        # Ensure state_update is a dict
        if not isinstance(state_update, dict):
            state_update = {"result": str(state_update)}

        return {"node_name": node_name, "state_update": state_update}


@activity.defn
async def dispatch_tool(input: dict) -> dict:
    """Execute a registered tool by name.

    input: {tool_name, arguments}
    returns: {tool_name, result}
    """
    tool_name = input["tool_name"]
    arguments = input.get("arguments", {})

    with _tracer.start_as_current_span(
        "dispatch_tool",
        attributes={"tool_name": tool_name},
    ):
        tool_fn = _tool_registry.get(tool_name)
        if tool_fn is None:
            available = list(_tool_registry.keys())
            raise ValueError(f"Tool '{tool_name}' not found in registry. Available: {available}")

        activity.logger.info(f"Dispatching tool: {tool_name}")

        if asyncio.iscoroutinefunction(tool_fn):
            result = await tool_fn(**arguments)
        else:
            result = tool_fn(**arguments)

        return {"tool_name": tool_name, "result": str(result)}


@activity.defn
async def agent_step_with_tools(input: dict) -> dict:
    """OpenAI chat completion with function calling (tools= param).

    input: {agent_name, model, system_prompt, messages, tools, history}
    returns: {step_type, content, tool_calls}
    """
    model = input.get("model", "gpt-4o-mini")
    system_prompt = input.get("system_prompt", "You are a helpful assistant.")
    messages = input.get("messages", [])
    tools = input.get("tools", [])
    agent_name = input.get("agent_name", "react-agent")

    with _tracer.start_as_current_span(
        "agent_step_with_tools",
        attributes={
            "agent_id": agent_name,
            "model": model,
            "tool_count": len(tools),
        },
    ):
        activity.logger.info(f"agent_step_with_tools for {agent_name}")

        if _openai_client is None:
            # Mock fallback for testing
            return {
                "step_type": "assistant",
                "content": f"[mock] Response for {agent_name}",
                "tool_calls": [],
            }

        api_messages = [{"role": "system", "content": system_prompt}] + messages

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": api_messages,
            "max_tokens": 1024,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await _openai_client.chat.completions.create(**kwargs)
        message = response.choices[0].message

        tool_calls_out = []
        if message.tool_calls:
            for tc in message.tool_calls:
                tool_calls_out.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                )

        return {
            "step_type": "assistant" if not tool_calls_out else "tool_use",
            "content": message.content or "",
            "tool_calls": tool_calls_out,
        }
