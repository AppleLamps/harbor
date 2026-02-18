# LangGraph Integration

Harbor wraps LangGraph DAGs with durable execution, governance, and audit trails.

## Overview

The `@harbor.langgraph` decorator captures a LangGraph `StateGraph` builder function and wraps it with:

- **Durable execution** -- Each node runs as a Temporal activity; the graph survives crashes
- **Policy enforcement** -- PII blocking, spend limits, tool allowlists checked at each node
- **Signed receipts** -- Every node execution is signed with Ed25519
- **Memory compaction** -- Episodic memory is periodically compacted into semantic memory

## Installation

```bash
pip install harbor[langgraph]
```

## Usage

### Define a Graph

```python
import harbor
from harbor.models import AgentConfig, PolicyConfig
from langgraph.graph import END, START, StateGraph
from typing import TypedDict

class ResearchState(TypedDict, total=False):
    query: str
    research_results: str
    analysis: str
    summary: str

def research_node(state: dict) -> dict:
    return {"research_results": f"Research on '{state['query']}'..."}

def analyze_node(state: dict) -> dict:
    return {"analysis": f"Analysis of {state['research_results'][:50]}..."}

def summarize_node(state: dict) -> dict:
    return {"summary": f"Summary: {state['analysis'][:50]}..."}

@harbor.langgraph(
    name="research-pipeline",
    config=AgentConfig(agent_id="research-pipeline", checkpoint_every_n_steps=3),
    policy=PolicyConfig(max_spend_usd=2.0, block_pii=True),
)
def build_research_graph():
    builder = StateGraph(ResearchState)
    builder.add_node("research", research_node)
    builder.add_node("analyze", analyze_node)
    builder.add_node("summarize", summarize_node)
    builder.add_edge(START, "research")
    builder.add_edge("research", "analyze")
    builder.add_edge("analyze", "summarize")
    builder.add_edge("summarize", END)
    return builder
```

### Run the Graph

```python
from harbor.runtime import Runtime

runtime = Runtime(openai_api_key="sk-...")
handle = await runtime.start_langgraph(
    build_research_graph,
    initial_state={"query": "quantum computing advances"},
    task="Research quantum computing",
)
result = await handle.result()
print(result["nodes_executed"])  # ['research', 'analyze', 'summarize']
```

### Using HarborLangGraphAdapter Directly

```python
from harbor.integrations.langgraph import HarborLangGraphAdapter

compiled = build_research_graph.compile()
adapter = HarborLangGraphAdapter(
    graph=compiled,
    config=AgentConfig(agent_id="my-graph"),
    policy=PolicyConfig(block_pii=True),
)
adapter.bind_runtime(runtime)
handle = await adapter.run(
    initial_state={"query": "AI safety"},
    task="Research AI safety",
)
```

## How It Works

1. The decorator captures the builder function and creates a `LangGraphSpec`
2. At runtime, `compile()` builds the graph and extracts its structure (nodes, edges)
3. Node functions are registered in a module-level registry (functions can't be serialized)
4. A `LangGraphWorkflow` traverses the graph, executing each node as a Temporal activity
5. At each node: load episodic memory -> check policy -> execute node -> store memory -> sign receipt

## Conditional Edges

For conditional routing, set `state["__next__"]` in your node function:

```python
def router_node(state: dict) -> dict:
    if "error" in state.get("analysis", ""):
        return {"__next__": "retry"}
    return {"__next__": "summarize"}
```
