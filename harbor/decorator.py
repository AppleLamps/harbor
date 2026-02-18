"""@harbor.agent and @harbor.langgraph decorators — capture agent configuration declaratively."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from harbor.models import AgentConfig, PolicyConfig

# LangGraphSpec imported lazily to avoid hard dependency on langgraph
_LangGraphSpec = None


class AgentSpec:
    """Holds the declarative specification captured by @harbor.agent."""

    def __init__(
        self,
        func: Callable,
        name: str | None = None,
        model: str = "gpt-4o-mini",
        max_steps: int = 5,
        checkpoint_every_n_steps: int = 10,
        policy: PolicyConfig | None = None,
    ):
        self.func = func
        self.name = name or func.__name__
        self.model = model
        self.max_steps = max_steps
        self.checkpoint_every_n_steps = checkpoint_every_n_steps
        self.policy = policy or PolicyConfig()
        self.config = AgentConfig(
            agent_id=self.name,
            model=model,
            checkpoint_every_n_steps=checkpoint_every_n_steps,
        )
        functools.update_wrapper(self, func)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # The function body is declarative — it's not executed directly.
        # The Runtime reads self.config and self.policy to start workflows.
        return self.func(*args, **kwargs)


def agent(
    func: Callable | None = None,
    *,
    name: str | None = None,
    model: str = "gpt-4o-mini",
    max_steps: int = 5,
    checkpoint_every_n_steps: int = 10,
    policy: PolicyConfig | None = None,
) -> AgentSpec | Callable[..., AgentSpec]:
    """Decorator that marks a function as a Harbor agent.

    Supports both @agent and @agent(name=...) syntax.
    """
    if func is not None:
        # @agent without parentheses
        return AgentSpec(
            func,
            name=name,
            model=model,
            max_steps=max_steps,
            checkpoint_every_n_steps=checkpoint_every_n_steps,
            policy=policy,
        )

    # @agent(...) with arguments
    def wrapper(fn: Callable) -> AgentSpec:
        return AgentSpec(
            fn,
            name=name,
            model=model,
            max_steps=max_steps,
            checkpoint_every_n_steps=checkpoint_every_n_steps,
            policy=policy,
        )

    return wrapper


def langgraph(
    func: Callable | None = None,
    *,
    name: str | None = None,
    config: AgentConfig | None = None,
    policy: PolicyConfig | None = None,
):
    """Decorator that marks a function as a LangGraph-based Harbor agent.

    The decorated function should return a LangGraph StateGraph (or builder).
    Supports both @langgraph and @langgraph(name=...) syntax.

    Usage::

        @harbor.langgraph(name="my-graph", config=AgentConfig(...))
        def build_graph():
            builder = StateGraph(MyState)
            builder.add_node("research", research_fn)
            builder.add_edge(START, "research")
            ...
            return builder
    """
    from harbor.integrations.langgraph import LangGraphSpec

    def _wrap(fn: Callable):
        resolved_name = name or fn.__name__
        resolved_config = config or AgentConfig(agent_id=resolved_name)
        if resolved_config.agent_id != resolved_name and config is None:
            resolved_config = AgentConfig(agent_id=resolved_name)
        spec = LangGraphSpec(
            builder_func=fn,
            name=resolved_name,
            config=resolved_config,
            policy=policy,
        )
        functools.update_wrapper(spec, fn)
        return spec

    if func is not None:
        return _wrap(func)
    return _wrap
