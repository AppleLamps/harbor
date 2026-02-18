# Contributing to Harbor

Thank you for your interest in contributing to Harbor! This guide will help you get set up.

## Development Environment

### Prerequisites

- Python 3.12+
- Docker and Docker Compose
- Git

### Setup

```bash
# Clone the repository
git clone https://github.com/harbor-ai/harbor.git
cd harbor

# Start infrastructure
docker compose -f docker/docker-compose.yml up -d

# Install in development mode
pip install -e ".[dev]"
```

### Verify Setup

```bash
# Run unit tests (no Docker needed)
pytest tests/ -v --timeout=120 -m "not integration"

# Run integration tests (Docker required)
pytest tests/ --run-integration -v --timeout=180

# Lint
ruff check harbor/ tests/
ruff format --check harbor/ tests/
```

## Running Tests

```bash
# All unit tests (~30s)
pytest tests/ -v --timeout=120

# Specific test file
pytest tests/test_governance.py -v

# Integration tests (requires Docker)
pytest tests/ --run-integration -v --timeout=180

# With coverage
pytest tests/ -v --timeout=120 --cov=harbor
```

## Code Style

- **Formatter**: `ruff format`
- **Linter**: `ruff check`
- **Type checking**: `mypy harbor/` (best effort, `ignore_missing_imports = true`)
- **Line length**: 100 characters
- **Python version**: 3.11+

## PR Guidelines

1. **Conventional commits**: Use prefixes like `feat:`, `fix:`, `docs:`, `test:`, `refactor:`
2. **One feature per PR**: Keep PRs focused and reviewable
3. **Tests required**: New features and bug fixes should include tests
4. **No breaking changes** without discussion in an issue first

### Commit Examples

```
feat: add LangGraph integration adapter
fix: handle empty episodic memory in drift detection
docs: add governance configuration guide
test: add memory compaction checkpoint test
refactor: extract policy check into shared helper
```

## Architecture Overview

```
harbor/
├── __init__.py          # Exports: agent, Runtime, lazy integration imports
├── runtime.py           # Wires Temporal, Redis, Postgres together
├── decorator.py         # @harbor.agent and @harbor.langgraph decorators
├── models.py            # Pydantic v2 models (AgentConfig, PolicyConfig, etc.)
├── telemetry.py         # OpenTelemetry setup
├── temporal/
│   ├── workflows.py     # AgentWorkflow, LangGraphWorkflow, ReActToolWorkflow
│   └── activities.py    # All I/O (LLM, Redis, Postgres, signing)
├── memory/
│   ├── episodic.py      # Redis Streams short-term memory
│   └── semantic.py      # Postgres + pgvector long-term memory
├── governance/
│   ├── policy.py        # Policy enforcement (budget, PII, tools)
│   └── signing.py       # Ed25519 signing & verification
├── integrations/
│   ├── _activities.py   # Integration-specific activities
│   ├── langgraph.py     # LangGraph adapter
│   └── openai_react.py  # OpenAI ReAct wrapper
├── cli/
│   └── main.py          # Typer CLI
└── dashboard/
    └── app.py           # FastAPI + HTMX dashboard
```

### Key Principles

- **All I/O in activities**: Workflows are pure deterministic orchestration
- **Registry pattern**: Node/tool functions registered by name (not serialized)
- **Optional dependencies**: Integrations guarded by `try/except ImportError`
- **Module-level globals**: Configured by Runtime before worker starts

## Questions?

Open an issue on GitHub or start a discussion.
