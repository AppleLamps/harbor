# Architecture

## Overview

Harbor wraps LLM agents with infrastructure for durability, memory, governance, and auditability.

```
┌────────────────────────────────────────────────────────┐
│  @harbor.agent / @harbor.langgraph / HarborReActAgent  │
│  ┌──────────┐  ┌──────────┐  ┌───────────────────┐    │
│  │  Policy   │  │  Memory  │  │ Audit (Ed25519)   │    │
│  │ Enforcer  │  │ (hybrid) │  │ Signed Receipts   │    │
│  └─────┬─────┘  └─────┬────┘  └────────┬──────────┘    │
│        └───────────────┼────────────────┘              │
│              ┌─────────▼──────────┐                    │
│              │  Temporal Workflow  │                    │
│              │  (durable state)   │                    │
│              └─────────┬──────────┘                    │
│       ┌────────────────┼────────────────┐              │
│    ┌──▼───┐     ┌──────▼────┐     ┌─────▼──┐          │
│    │Redis │     │ Postgres  │     │ OpenAI │          │
│    │(STM) │     │ pgvector  │     │  LLM   │          │
│    └──────┘     └───────────┘     └────────┘          │
│                                                        │
│  Integrations: LangGraph | OpenAI ReAct | Custom       │
└────────────────────────────────────────────────────────┘

Observability: OpenTelemetry + Jaeger | CLI | HTMX Dashboard
```

## Workflow Types

### AgentWorkflow (ReAct Loop)

The default workflow orchestrates a fixed ReAct cycle:

1. **Think** -- Analyze the query, break down the problem
2. **Act** -- Take action, provide a concrete answer
3. **Observe** -- Review results, note refinements needed
4. Repeat until final step...
5. **Synthesize** -- Combine thinking and action into a final response

Step sequence for max_steps=5: `think(0) -> act(1) -> observe(2) -> think(3) -> synthesize(4)`

### LangGraphWorkflow (DAG Traversal)

For LangGraph integrations, traverses an arbitrary DAG:

1. Find start node from edge list
2. For each node: load memory -> check policy -> execute node -> store memory -> sign receipt
3. Resolve next node via edges or `state["__next__"]` for conditional routing
4. Stop at `__end__` or when no next node found

### ReActToolWorkflow (Function Calling)

For OpenAI function-calling agents:

1. Call LLM with conversation history and tool schemas
2. If tool_calls returned: policy check each tool -> dispatch -> store observation
3. If text returned: policy check final answer -> sign receipt -> done
4. Repeat until final answer or max iterations

## Key Constraint

All I/O (LLM calls, Redis writes, Postgres queries, signing) lives in **activities**. Workflows contain only deterministic orchestration logic. This enables Temporal's replay mechanism to recover workflows after crashes.

## Memory System

| Layer | Store | Purpose |
|-------|-------|---------|
| Episodic (STM) | Redis Streams | Per-workflow step history, fast append/read |
| Semantic (LTM) | Postgres + pgvector | Vector similarity search across agent memories |

At checkpoint intervals, episodic memory is compacted into semantic memory to prevent unbounded growth while preserving long-term context.

## Governance

- **Budget enforcement** -- Track cumulative spend, reject over-budget calls
- **Tool allowlist** -- Only permit explicitly allowed tools
- **PII blocking** -- Regex-based detection of emails, SSNs, phone numbers, credit cards
- **Drift detection** -- Cosine similarity between goal and recent work; HITL on drift
- **HITL** -- Pause workflow for human review (24-hour timeout)

## Observability

- **OpenTelemetry** -- Distributed traces and metrics for every activity
- **Jaeger** -- Trace visualization at `http://localhost:16686`
- **CLI** -- `harbor status`, `harbor logs`, `harbor audit`, `harbor cost`
- **Dashboard** -- FastAPI + HTMX web UI at `http://localhost:3000`

## Integration Architecture

Integrations follow a registry pattern:

1. Node/tool functions are registered in module-level dicts (functions can't be serialized into Temporal inputs)
2. Integration-specific activities look up functions by name at execution time
3. `configure_integrations()` is called by Runtime alongside `activities.configure()`
4. New workflow types are auto-detected and registered in `start_worker()`
