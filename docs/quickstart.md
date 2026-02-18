# Quickstart

Go from zero to a running Harbor agent in 5 minutes.

## Prerequisites

- Python 3.12+
- Docker and Docker Compose
- (Optional) OpenAI API key for real LLM calls

## Step 1: Install

```bash
git clone https://github.com/harbor-ai/harbor.git
cd harbor
pip install -e ".[dev]"
```

## Step 2: Start Infrastructure

```bash
docker compose -f docker/docker-compose.yml up -d
```

This starts 7 services:

| Service | Port | Purpose |
|---------|------|---------|
| Temporal Server | 7233 | Workflow orchestration |
| Temporal UI | 8080 | Workflow visualization |
| Redis | 6379 | Episodic memory (short-term) |
| Postgres + pgvector | 5432 | Semantic memory + governance + audit |
| Jaeger | 16686 | Distributed tracing |
| Harbor Dashboard | 3000 | Web UI for agents and workflows |

## Step 3: Run an Agent

```bash
# Terminal 1: Start the worker
harbor worker

# Terminal 2: Run the hello agent
harbor run "Why is the sky blue?" --sync
```

You should see output like:

```
workflow_id: default-agent-a3f8c1d2
Result: The sky appears blue because of Rayleigh scattering...
Steps: 5 | Signature: YmFzZTY0...
```

## Step 4: Explore

```bash
# View workflows in Temporal UI
open http://localhost:8080

# View traces in Jaeger
open http://localhost:16686

# Launch the Harbor dashboard
harbor dashboard --port 3000
open http://localhost:3000

# Check agent status
harbor status
harbor agents
harbor audit default-agent
```

## Next Steps

- [Architecture](architecture.md) -- Understand how Harbor works
- [Governance](governance.md) -- Configure policies and audit trails
- [Integrations](integrations/langgraph.md) -- Wrap LangGraph or OpenAI agents
