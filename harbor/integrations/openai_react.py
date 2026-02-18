"""OpenAI ReAct integration — wrap OpenAI function-calling agents with Harbor governance."""

from __future__ import annotations

import uuid
from collections.abc import Callable

import structlog

from harbor.models import AgentConfig, PolicyConfig

logger = structlog.get_logger()


class HarborReActAgent:
    """An OpenAI-powered ReAct agent wrapped with Harbor's durable execution and governance.

    Uses OpenAI's function calling (tools= parameter) for the think-act-observe loop,
    with each tool dispatch governed by Harbor policies and signed receipts.
    """

    def __init__(
        self,
        system_prompt: str,
        tools: list[dict],
        config: AgentConfig | None = None,
        policy: PolicyConfig | None = None,
        model: str = "gpt-4o-mini",
        tool_implementations: dict[str, Callable] | None = None,
        runtime=None,
    ):
        self.system_prompt = system_prompt
        self.tools = tools  # OpenAI tool schemas
        self.config = config or AgentConfig(agent_id="react-agent")
        self.policy = policy or PolicyConfig()
        self.model = model
        self.tool_implementations = tool_implementations or {}
        self._runtime = runtime

    def bind_runtime(self, runtime) -> HarborReActAgent:
        """Attach a Harbor Runtime for workflow execution."""
        self._runtime = runtime
        return self

    async def run(self, task: str):
        """Start the ReActToolWorkflow via Temporal and return a RunHandle.

        1. Registers tool implementations in the integration activities module
        2. Starts ReActToolWorkflow via Temporal
        3. Returns RunHandle
        """
        if self._runtime is None:
            raise RuntimeError(
                "No runtime bound. Call bind_runtime(runtime) or pass runtime= to constructor."
            )

        from harbor.integrations._activities import register_tools

        register_tools(self.tool_implementations)

        workflow_id = f"{self.config.agent_id}-react-{uuid.uuid4().hex[:8]}"

        client = await self._runtime.connect()

        from harbor.temporal.workflows import ReActToolWorkflow

        handle = await client.start_workflow(
            ReActToolWorkflow.run,
            {
                "agent_name": self.config.agent_id,
                "task": task,
                "system_prompt": self.system_prompt,
                "tools": self.tools,
                "model": self.model,
                "max_iterations": self.config.checkpoint_every_n_steps * 3,
                "checkpoint_every_n_steps": self.config.checkpoint_every_n_steps,
                "policy_config": self.policy.model_dump(),
            },
            id=workflow_id,
            task_queue="harbor-agents",
        )

        from harbor.models import RunHandle

        return RunHandle(
            workflow_handle=handle,
            workflow_id=workflow_id,
            agent_id=self.config.agent_id,
            episodic=self._runtime._episodic,
        )
