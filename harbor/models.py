"""Pydantic v2 models for Harbor."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class AgentConfig(BaseModel):
    model_config = ConfigDict(strict=True)

    agent_id: str
    max_duration_seconds: int = 604800  # 7 days
    checkpoint_every_n_steps: int = 10
    model: str = "gpt-4o-mini"


class PolicyConfig(BaseModel):
    model_config = ConfigDict(strict=True)

    max_spend_usd: float = 10.0
    allowed_tools: list[str] = []
    block_pii: bool = True


class ActionReceipt(BaseModel):
    model_config = ConfigDict(strict=True)

    receipt_id: str
    agent_id: str
    step: int
    action: str
    result: str
    timestamp: datetime
    signature: str  # Ed25519, populated by signing.py


class PolicyResult(BaseModel):
    model_config = ConfigDict(strict=True)
    allowed: bool
    reason: str | None = None
    flagged_rules: list[str] = []


class DriftResult(BaseModel):
    model_config = ConfigDict(strict=True)
    drifted: bool
    similarity: float


class WorkflowInput(BaseModel):
    """Typed input for AgentWorkflow.run()."""

    model_config = ConfigDict(strict=True)

    agent_name: str
    model: str = "gpt-4o-mini"
    query: str
    max_steps: int = 5
    checkpoint_every_n_steps: int = 10
    policy_config: dict = {}


class RunHandle:
    """Handle returned by Runtime.run()/start() for a running/completed workflow."""

    def __init__(self, workflow_handle, workflow_id: str, agent_id: str, episodic):
        self._handle = workflow_handle
        self.workflow_id = workflow_id
        self.agent_id = agent_id
        self._episodic = episodic
        self._result: dict | None = None

    async def status(self) -> str:
        """Return the current workflow status."""
        desc = await self._handle.describe()
        return desc.status.name

    async def result(self) -> dict:
        """Await and return the workflow result. Cached after first call."""
        if self._result is None:
            self._result = await self._handle.result()
        return self._result

    async def pause(self) -> None:
        """Send a pause signal to the workflow."""
        await self._handle.signal("pause")

    async def resume(self) -> None:
        """Send a resume signal to the workflow."""
        await self._handle.signal("resume")

    async def logs(self, n: int = 20) -> list[dict]:
        """Return recent episodic memory entries for this agent."""
        return await self._episodic.get_recent(self.agent_id, n)
