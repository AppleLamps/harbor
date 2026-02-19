"""Runtime — wires Temporal, Redis, Postgres together and runs workflows."""

from __future__ import annotations

import os
import uuid

import asyncpg
import redis.asyncio as redis
import structlog
from temporalio.client import Client
from temporalio.worker import Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
from tenacity import retry, stop_after_attempt, wait_exponential

from harbor.decorator import AgentSpec
from harbor.governance.policy import PolicyEnforcer
from harbor.governance.signing import ActionSigner
from harbor.memory.episodic import EpisodicMemory
from harbor.memory.semantic import SemanticMemory
from harbor.models import RunHandle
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

# Optional integration imports
try:
    from harbor.integrations._activities import (
        agent_step_with_tools,
        configure_integrations,
        dispatch_tool,
        execute_langgraph_node,
    )
    from harbor.temporal.workflows import LangGraphWorkflow, ReActToolWorkflow

    _HAS_INTEGRATIONS = True
except ImportError:
    _HAS_INTEGRATIONS = False

logger = structlog.get_logger()

TASK_QUEUE = "harbor-agents"


class Runtime:
    """Connects to infrastructure and orchestrates agent workflows."""

    def __init__(
        self,
        temporal_address: str = "localhost:7233",
        redis_url: str = "redis://localhost:6379",
        postgres_dsn: str = "postgresql://harbor:harbor@localhost:5432/harbor",
        openai_api_key: str | None = None,
        signing_key_path: str | None = None,
    ):
        self._temporal_address = temporal_address
        self._redis_url = redis_url
        self._postgres_dsn = postgres_dsn
        self._openai_api_key = openai_api_key
        self._signing_key_path = signing_key_path
        self._client: Client | None = None
        self._redis_pool: redis.ConnectionPool | None = None
        self._pg_pool: asyncpg.Pool | None = None
        self._episodic: EpisodicMemory | None = None
        self._semantic: SemanticMemory | None = None

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def _connect_temporal(self) -> Client:
        return await Client.connect(self._temporal_address)

    async def connect(self) -> Client:
        """Connect to Temporal, Redis, and Postgres."""
        from harbor.telemetry import setup_telemetry

        setup_telemetry("harbor-runtime", os.environ.get("HARBOR_OTLP_ENDPOINT"))

        if self._client is None:
            self._client = await self._connect_temporal()
            logger.info("runtime.temporal_connected", address=self._temporal_address)

        if self._redis_pool is None:
            self._redis_pool = redis.ConnectionPool.from_url(self._redis_url, decode_responses=True)
            self._episodic = EpisodicMemory(self._redis_url, pool=self._redis_pool)
            logger.info("runtime.redis_pool_created")

        if self._pg_pool is None:
            self._pg_pool = await asyncpg.create_pool(self._postgres_dsn, min_size=2, max_size=10)
            self._semantic = SemanticMemory(self._postgres_dsn, pool=self._pg_pool)
            await self._semantic.ensure_table()
            # Ensure governance tables
            await ActionSigner.ensure_table(self._pg_pool)
            await PolicyEnforcer.ensure_tables(self._pg_pool)
            logger.info("runtime.postgres_pool_created")

        return self._client

    def _configure_activities(self) -> None:
        """Inject dependencies into activity module."""
        openai_client = None
        if self._openai_api_key:
            import openai

            openai_client = openai.AsyncOpenAI(api_key=self._openai_api_key)

        activities.configure(
            openai_client=openai_client,
            redis_url=self._redis_url,
            postgres_dsn=self._postgres_dsn,
            action_signer=ActionSigner(self._signing_key_path),
            redis_pool=self._redis_pool,
            postgres_pool=self._pg_pool,
        )

        # Configure integration activities if available
        if _HAS_INTEGRATIONS:
            configure_integrations(openai_client=openai_client)

    async def start(self, agent_spec: AgentSpec, query: str) -> RunHandle:
        """Start a workflow for the given agent (non-blocking). Returns a RunHandle."""
        client = await self.connect()
        workflow_id = f"{agent_spec.name}-{uuid.uuid4().hex[:8]}"

        handle = await client.start_workflow(
            AgentWorkflow.run,
            {
                "agent_name": agent_spec.name,
                "model": agent_spec.model,
                "query": query,
                "max_steps": agent_spec.max_steps,
                "checkpoint_every_n_steps": agent_spec.config.checkpoint_every_n_steps,
                "policy_config": agent_spec.policy.model_dump(),
            },
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        logger.info("runtime.workflow_started", workflow_id=workflow_id)
        return RunHandle(
            workflow_handle=handle,
            workflow_id=workflow_id,
            agent_id=agent_spec.name,
            episodic=self._episodic,
        )

    async def run(self, agent_spec: AgentSpec, query: str) -> RunHandle:
        """Start a workflow and wait for the result. Returns a RunHandle with cached result."""
        handle = await self.start(agent_spec, query)
        await handle.result()
        return handle

    async def start_langgraph(self, spec, initial_state: dict, task: str) -> RunHandle:
        """Start a LangGraphWorkflow for the given LangGraphSpec or HarborLangGraphAdapter."""
        if not _HAS_INTEGRATIONS:
            raise ImportError("Integration modules not available. Install harbor[langgraph].")

        from harbor.integrations.langgraph import HarborLangGraphAdapter, LangGraphSpec

        if isinstance(spec, LangGraphSpec):
            compiled = spec.compile()
            adapter = HarborLangGraphAdapter(
                graph=compiled,
                config=spec.config,
                policy=spec.policy,
                runtime=self,
            )
        elif isinstance(spec, HarborLangGraphAdapter):
            adapter = spec.bind_runtime(self)
        else:
            raise TypeError(f"Expected LangGraphSpec or HarborLangGraphAdapter, got {type(spec)}")

        return await adapter.run(initial_state, task)

    async def start_react(self, agent, task: str) -> RunHandle:
        """Start a ReActToolWorkflow for the given HarborReActAgent."""
        if not _HAS_INTEGRATIONS:
            raise ImportError("Integration modules not available.")

        agent.bind_runtime(self)
        return await agent.run(task)

    async def start_worker(
        self,
        extra_workflows: list | None = None,
        extra_activities: list | None = None,
    ) -> Worker:
        """Create and return a Temporal worker (caller must run it)."""
        client = await self.connect()
        self._configure_activities()

        workflows = [AgentWorkflow]
        activity_list = [
            agent_step,
            store_episodic,
            load_episodic,
            query_semantic,
            compact_memory,
            embed_text,
            check_policy,
            sign_and_store_receipt,
            detect_drift,
        ]

        # Auto-detect and register integration workflows/activities
        if _HAS_INTEGRATIONS:
            workflows.extend([LangGraphWorkflow, ReActToolWorkflow])
            activity_list.extend([execute_langgraph_node, dispatch_tool, agent_step_with_tools])
            logger.info("runtime.integrations_registered")

        if extra_workflows:
            workflows.extend(extra_workflows)
        if extra_activities:
            activity_list.extend(extra_activities)

        worker = Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=workflows,
            activities=activity_list,
            workflow_runner=SandboxedWorkflowRunner(
                restrictions=SandboxRestrictions.default.with_passthrough_modules(
                    "tenacity",
                    "tornado",
                    "opentelemetry",
                    "structlog",
                    "rich",
                    "numpy",
                    "asyncpg",
                    "pgvector",
                )
            ),
        )
        logger.info("runtime.worker_created", task_queue=TASK_QUEUE)
        return worker

    async def run_worker(self) -> None:
        """Start a worker and run it until cancelled."""
        worker = await self.start_worker()
        logger.info("runtime.worker_running", task_queue=TASK_QUEUE)
        await worker.run()
