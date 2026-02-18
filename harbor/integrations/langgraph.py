"""LangGraph integration — wrap any LangGraph DAG with Harbor's durable execution and governance."""

from __future__ import annotations

import uuid
from collections.abc import Callable

import structlog

from harbor.models import AgentConfig, PolicyConfig

logger = structlog.get_logger()

try:
    import langgraph  # noqa: F401

    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


class LangGraphSpec:
    """Declarative specification for a LangGraph-based agent, captured by @harbor.langgraph."""

    def __init__(
        self,
        builder_func: Callable,
        name: str,
        config: AgentConfig | None = None,
        policy: PolicyConfig | None = None,
    ):
        self.builder_func = builder_func
        self.name = name
        self.config = config or AgentConfig(agent_id=name)
        self.policy = policy or PolicyConfig()
        self._compiled = None

    def compile(self):
        """Build and compile the graph by calling the builder function."""
        if self._compiled is None:
            graph = self.builder_func()
            if hasattr(graph, "compile"):
                self._compiled = graph.compile()
            else:
                self._compiled = graph
        return self._compiled

    @property
    def node_names(self) -> list[str]:
        """Return names of all non-special nodes in the graph."""
        compiled = self.compile()
        try:
            return [n for n in compiled.nodes if n not in ("__start__", "__end__")]
        except AttributeError:
            return []


class HarborLangGraphAdapter:
    """Wraps a compiled LangGraph graph with Harbor's durable execution, governance, and audit."""

    def __init__(
        self,
        graph,
        config: AgentConfig | None = None,
        policy: PolicyConfig | None = None,
        runtime=None,
    ):
        self._graph = graph
        self.config = config or AgentConfig(agent_id="langgraph-agent")
        self.policy = policy or PolicyConfig()
        self._runtime = runtime

    def bind_runtime(self, runtime) -> HarborLangGraphAdapter:
        """Attach a Harbor Runtime for workflow execution."""
        self._runtime = runtime
        return self

    def _extract_graph_structure(self) -> dict:
        """Extract graph topology as plain dicts for serialization into workflow input."""
        nodes = []
        edges = []
        conditional_edges = []

        try:
            for name in self._graph.nodes:
                if name not in ("__start__", "__end__"):
                    nodes.append(name)
        except AttributeError:
            pass

        try:
            for edge in self._graph.edges:
                if isinstance(edge, tuple) and len(edge) == 2:
                    edges.append({"from": edge[0], "to": edge[1]})
        except AttributeError:
            pass

        # Conditional edges are harder — they're functions, so we store node names
        # and let the workflow resolve them via state["__next__"]
        try:
            if hasattr(self._graph, "_conditional_edges"):
                for source, mapping in self._graph._conditional_edges.items():
                    conditional_edges.append(
                        {
                            "from": source,
                            "targets": list(mapping.values()) if isinstance(mapping, dict) else [],
                        }
                    )
        except (AttributeError, TypeError):
            pass

        return {"nodes": nodes, "edges": edges, "conditional_edges": conditional_edges}

    async def run(self, initial_state: dict, task: str):
        """Start the LangGraphWorkflow via Temporal and return a RunHandle.

        1. Registers graph nodes in the integration activities module
        2. Extracts graph structure as plain dicts
        3. Starts LangGraphWorkflow via Temporal
        4. Returns RunHandle
        """
        if self._runtime is None:
            raise RuntimeError(
                "No runtime bound. Call bind_runtime(runtime) or pass runtime= to constructor."
            )

        from harbor.integrations._activities import register_graph

        register_graph(self._graph)

        graph_structure = self._extract_graph_structure()
        workflow_id = f"{self.config.agent_id}-lg-{uuid.uuid4().hex[:8]}"

        client = await self._runtime.connect()

        from harbor.temporal.workflows import LangGraphWorkflow

        handle = await client.start_workflow(
            LangGraphWorkflow.run,
            {
                "agent_name": self.config.agent_id,
                "task": task,
                "initial_state": initial_state,
                "graph_structure": graph_structure,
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
