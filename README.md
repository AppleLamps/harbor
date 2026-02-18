# Harbor

**Wrap any AI agent. Make it durable, governed, and auditable.**

LLM agents crash mid-task, lose their memory between runs, blow through budgets with no controls, and produce outputs that nobody can audit. Harbor fixes all of that with a single decorator.

## What Harbor Does

- **Durable Execution** — Temporal workflows survive crashes, restarts, and infrastructure failures. Your agent picks up exactly where it left off.
- **Hybrid Memory** — Redis for fast short-term recall, Postgres+pgvector for semantic long-term memory with automatic compaction.
- **Governance** — Policy enforcement (spend limits, PII blocking, tool allowlists), drift detection, and human-in-the-loop approval flows.
- **Cryptographic Audit Trail** — Every agent step is signed with Ed25519 and stored in Postgres. Tamper-evident by default.

## Quick Demo

```python
import harbor
from harbor.models import PolicyConfig

@harbor.agent(
    name="my-agent",
    model="gpt-4o-mini",
    max_steps=5,
    policy=PolicyConfig(max_spend_usd=1.0, block_pii=True),
)
def my_agent():
    """Declarative spec — Harbor handles the rest."""

# Start and run
runtime = harbor.Runtime()
handle = await runtime.run(my_agent, "Explain quantum computing")
result = await handle.result()
```

```bash
$ harbor run "Explain quantum computing" --sync
workflow_id: my-agent-a3f8c1d2
Step 0 [think] Analyzing the query...
Step 1 [act] Quantum computing uses qubits...
Step 2 [observe] Reviewing the explanation...
Step 3 [think] Refining the response...
Step 4 [synthesize] Final answer: Quantum computing...

Result: Quantum computing leverages quantum mechanical phenomena...
Steps: 5 | Signature: YmFzZTY0dXJs...
```

## Architecture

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

## Getting Started

```bash
# 1. Clone and install
git clone https://github.com/harbor-ai/harbor.git
cd harbor
pip install -e ".[dev]"

# 2. Start infrastructure
docker compose -f docker/docker-compose.yml up -d

# 3. Run the example
harbor worker &                              # Terminal 1
harbor run "Why is the sky blue?" --sync     # Terminal 2
```

## Examples

| Example | What it shows | How to run |
|---------|--------------|------------|
| [`hello_agent`](examples/hello_agent/) | Basic ReAct loop with governance | `python -m examples.hello_agent.main` |
| [`langgraph_agent`](examples/langgraph_agent/) | LangGraph DAG with durable execution | `python -m examples.langgraph_agent.main` |
| [`react_agent`](examples/react_agent/) | OpenAI function-calling with tool dispatch | `python -m examples.react_agent.main` |

## Integrations

### LangGraph

```python
@harbor.langgraph(name="my-graph", policy=PolicyConfig(block_pii=True))
def build_graph():
    builder = StateGraph(MyState)
    builder.add_node("research", research_fn)
    builder.add_node("analyze", analyze_fn)
    builder.add_edge(START, "research")
    builder.add_edge("research", "analyze")
    builder.add_edge("analyze", END)
    return builder
```

### OpenAI ReAct

```python
agent = harbor.HarborReActAgent(
    system_prompt="You are a research assistant.",
    tools=[...],  # OpenAI tool schemas
    tool_implementations={"web_search": web_search_fn},
    policy=PolicyConfig(allowed_tools=["web_search"]),
)
agent.bind_runtime(runtime)
handle = await agent.run("Find recent AI papers")
```

## Feature Matrix

| Feature | Harbor | DIY |
|---------|--------|-----|
| Crash recovery | Automatic (Temporal) | Manual checkpoint code |
| Memory across runs | Built-in (Redis + pgvector) | Custom implementation |
| Spend limits | Declarative policy | Manual tracking |
| PII blocking | Regex + policy engine | Custom middleware |
| Audit trail | Ed25519 signed receipts | Not typically done |
| Tool governance | Allowlists + HITL | Ad-hoc checks |
| Drift detection | Cosine similarity + HITL | Not typically done |
| Observability | OpenTelemetry + Jaeger | Custom instrumentation |

## CLI Commands

```bash
harbor worker              # Start worker
harbor run "task" --sync   # Run agent
harbor status              # List workflows
harbor logs <agent-id>     # View step history
harbor audit <agent-id>    # View signed receipts
harbor cost <agent-id>     # View cost breakdown
harbor agents              # List all agents
harbor approve <wf-id>     # HITL approval
harbor reject <wf-id>      # HITL rejection
harbor dashboard           # Launch web UI
```

## Roadmap

- **v1.1** — Multi-agent orchestration, streaming output, webhook notifications
- **v1.2** — Custom policy plugins, cost estimation, agent templates
- **v2.0** — Distributed agent swarms, federated memory, enterprise SSO

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, testing, and PR guidelines.

## License

MIT — see [LICENSE](LICENSE) for details.
