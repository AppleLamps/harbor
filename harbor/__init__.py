"""Harbor — durable execution, hybrid memory, governance, and audit trails for LLM agents."""

from harbor.decorator import agent
from harbor.models import ActionReceipt, AgentConfig, PolicyConfig, RunHandle
from harbor.runtime import Runtime

__all__ = [
    "agent",
    "Runtime",
    "AgentConfig",
    "PolicyConfig",
    "ActionReceipt",
    "RunHandle",
    # Lazy-loaded integration exports
    "langgraph",
    "HarborReActAgent",
    "HarborLangGraphAdapter",
    "react_agent",
]


def react_agent(
    system_prompt: str,
    tools: list[dict],
    tool_implementations: dict | None = None,
    **kwargs,
):
    """Convenience constructor for HarborReActAgent."""
    from harbor.integrations.openai_react import HarborReActAgent

    return HarborReActAgent(
        system_prompt=system_prompt,
        tools=tools,
        tool_implementations=tool_implementations or {},
        **kwargs,
    )


def __getattr__(name: str):
    """Lazy imports for optional integration types."""
    if name == "langgraph":
        from harbor.decorator import langgraph

        return langgraph
    if name == "HarborReActAgent":
        from harbor.integrations.openai_react import HarborReActAgent

        return HarborReActAgent
    if name == "HarborLangGraphAdapter":
        from harbor.integrations.langgraph import HarborLangGraphAdapter

        return HarborLangGraphAdapter
    raise AttributeError(f"module 'harbor' has no attribute {name!r}")
