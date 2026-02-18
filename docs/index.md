# Harbor

**Wrap any AI agent. Make it durable, governed, and auditable.**

LLM agents crash mid-task, lose their memory between runs, blow through budgets with no controls, and produce outputs that nobody can audit. Harbor fixes all of that.

## What Harbor Does

- **Durable Execution** -- Temporal workflows survive crashes, restarts, and infrastructure failures
- **Hybrid Memory** -- Redis for fast short-term recall, Postgres+pgvector for semantic long-term memory
- **Governance** -- Policy enforcement (spend limits, PII blocking, tool allowlists), drift detection, HITL
- **Cryptographic Audit Trail** -- Every agent step is signed with Ed25519

## Getting Started

See the [Quickstart Guide](quickstart.md) to go from zero to a running agent in 5 minutes.

## Integrations

Harbor wraps any agent framework:

- [LangGraph Integration](integrations/langgraph.md) -- Wrap LangGraph DAGs with durable execution
- [OpenAI ReAct Integration](integrations/openai-react.md) -- Function-calling agents with governance

## Documentation

- [Architecture](architecture.md) -- System design and component overview
- [Governance](governance.md) -- Policy engine, PII detection, audit trail, HITL
- [Memory](memory.md) -- Episodic vs semantic memory, compaction, retrieval
- [CLI Reference](cli.md) -- All CLI commands with examples
- [API Reference](api-reference.md) -- Core types and configuration
