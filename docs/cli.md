# CLI Reference

Harbor provides a Typer-based CLI for managing agents, workflows, and infrastructure.

## Commands

### `harbor worker`

Start a Temporal worker that polls for agent tasks.

```bash
harbor worker
```

### `harbor run`

Run an agent workflow.

```bash
harbor run "Why is the sky blue?"                    # Default agent
harbor run "Explain AI" -m examples.hello_agent.main  # From module
harbor run "Task" --steps 3 --sync                    # Override steps, wait for result
harbor run "Task" --follow                            # Stream logs in real time
harbor run "Task" --policy '{"max_spend_usd": 0.5}'  # Custom policy
harbor run "Task" --policy @policy.json               # Policy from file
```

**Options:**

| Flag | Description |
|------|-------------|
| `-m, --module` | Python module containing a `@harbor.agent` spec |
| `-f, --follow` | Stream logs in real time |
| `--steps` | Override max_steps |
| `--sync` | Wait for result before exiting |
| `--policy` | Policy JSON or `@path/to/file.json` |

### `harbor status`

Show workflow status.

```bash
harbor status                      # List recent workflows
harbor status <workflow-id>        # Details of specific workflow
```

### `harbor logs`

View episodic memory (step history) for an agent.

```bash
harbor logs my-agent               # Last 20 entries
harbor logs my-agent -n 50         # Last 50 entries
harbor logs my-agent --follow      # Stream in real time
```

### `harbor audit`

Show signed action receipts.

```bash
harbor audit my-agent              # View receipts table
harbor audit my-agent --export     # Export to audit_my-agent.json
```

### `harbor agents`

List all agents with run counts and spend.

```bash
harbor agents
```

### `harbor cost`

Show cost breakdown for an agent.

```bash
harbor cost my-agent
```

### `harbor approve` / `harbor reject`

Send HITL signals to paused workflows.

```bash
harbor approve <workflow-id>
harbor reject <workflow-id>
```

### `harbor pause` / `harbor resume`

Pause or resume a running workflow.

```bash
harbor pause <workflow-id>
harbor resume <workflow-id>
```

### `harbor dashboard`

Launch the web dashboard.

```bash
harbor dashboard                   # Default port 3000
harbor dashboard --port 8000       # Custom port
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HARBOR_TEMPORAL_URL` | `localhost:7233` | Temporal server address |
| `HARBOR_REDIS_URL` | `redis://localhost:6379` | Redis connection URL |
| `HARBOR_POSTGRES_URL` | `postgresql://harbor:harbor@localhost:5432/harbor` | Postgres DSN |
| `HARBOR_OTLP_ENDPOINT` | (none) | OpenTelemetry OTLP gRPC endpoint |
| `OPENAI_API_KEY` | (none) | OpenAI API key |
| `HARBOR_SIGNING_KEY` | (none) | Path to Ed25519 signing key |
