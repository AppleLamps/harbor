# Harbor Examples

| Example | What it shows | How to run | Expected output |
|---------|--------------|------------|-----------------|
| `hello_agent/` | Basic ReAct loop with checkpointing and governance | `python -m examples.hello_agent.main --steps 5` | 5-step think/act/observe/synthesize loop with signed receipts |
| `langgraph_agent/` | LangGraph DAG (research->analyze->summarize) with durable execution | `python -m examples.langgraph_agent.main` | 3-node pipeline with governance and audit trail |
| `react_agent/` | OpenAI function-calling agent with tool dispatch | `python -m examples.react_agent.main` | Multi-step tool use (web_search, calculator) with policy enforcement |
| `research_agent/` | Full system demo: episodic memory, semantic compaction, policy enforcement, Ed25519 audit | `python examples/research_agent/main.py "quantum computing"` | Live step stream, final report, audit receipt table, system verification checklist |

## Prerequisites

```bash
# Start infrastructure
docker compose -f docker/docker-compose.yml up -d

# Install Harbor
pip install -e ".[dev]"

# Start a worker (Terminal 1)
harbor worker

# Run any example (Terminal 2)
python -m examples.hello_agent.main -q "Explain photosynthesis"
```

## Environment Variables

- `OPENAI_API_KEY` — Required for real LLM calls (mock fallback works without it)
- `HARBOR_TEMPORAL_URL` — Temporal server (default: `localhost:7233`)
- `HARBOR_REDIS_URL` — Redis (default: `redis://localhost:6379`)
- `HARBOR_POSTGRES_URL` — Postgres (default: `postgresql://harbor:harbor@localhost:5432/harbor`)
