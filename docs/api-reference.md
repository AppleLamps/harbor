# API Reference

Core types and configuration for Harbor.

## AgentConfig

Workflow configuration for an agent.

```python
from harbor.models import AgentConfig

config = AgentConfig(
    agent_id="my-agent",               # Unique agent identifier
    max_duration_seconds=604800,        # Max workflow duration (default: 7 days)
    checkpoint_every_n_steps=10,        # Memory compaction interval
    model="gpt-4o-mini",               # LLM model name
)
```

## PolicyConfig

Governance rules for an agent.

```python
from harbor.models import PolicyConfig

policy = PolicyConfig(
    max_spend_usd=10.0,                # Budget limit (default: $10)
    allowed_tools=[],                   # Tool allowlist (empty = allow all)
    block_pii=True,                     # Block PII in outputs (default: True)
)
```

## ActionReceipt

Signed record of an agent action.

```python
from harbor.models import ActionReceipt

receipt = ActionReceipt(
    receipt_id="uuid-...",              # Unique receipt ID
    agent_id="my-agent",               # Agent identifier
    step=0,                             # Step number
    action="think",                     # Step type
    result="Analyzing...",              # Step output
    timestamp=datetime.now(UTC),        # UTC timestamp
    signature="base64url...",           # Ed25519 signature
)
```

## PolicyResult

Result of a policy check.

```python
from harbor.models import PolicyResult

result = PolicyResult(
    allowed=False,                      # Whether the action is allowed
    reason="pii_detected",             # Reason for rejection (if any)
    flagged_rules=["pii_detected"],    # List of violated rules
)
```

## DriftResult

Result of drift detection.

```python
from harbor.models import DriftResult

drift = DriftResult(
    drifted=True,                       # Whether drift was detected
    similarity=0.35,                    # Cosine similarity score
)
```

## RunHandle

Handle for a running or completed workflow.

```python
handle = await runtime.start(agent_spec, "my task")

status = await handle.status()        # "RUNNING", "COMPLETED", etc.
result = await handle.result()        # Await and return result (cached)
await handle.pause()                  # Send pause signal
await handle.resume()                 # Send resume signal
logs = await handle.logs(n=20)        # Recent episodic entries
```

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `workflow_id` | `str` | Temporal workflow ID |
| `agent_id` | `str` | Agent identifier |

## Runtime

Main entry point for Harbor.

```python
from harbor.runtime import Runtime

runtime = Runtime(
    temporal_address="localhost:7233",
    redis_url="redis://localhost:6379",
    postgres_dsn="postgresql://harbor:harbor@localhost:5432/harbor",
    openai_api_key=os.environ["OPENAI_API_KEY"],
    signing_key_path=None,              # Auto-generates if None
)

# Connect to infrastructure
await runtime.connect()

# Start workflows
handle = await runtime.start(agent_spec, "task")    # Non-blocking
handle = await runtime.run(agent_spec, "task")       # Blocking

# Integration workflows
handle = await runtime.start_langgraph(spec, state, "task")
handle = await runtime.start_react(agent, "task")

# Worker
worker = await runtime.start_worker()
await runtime.run_worker()
```

## Decorators

### @harbor.agent

```python
@harbor.agent(
    name="my-agent",
    model="gpt-4o-mini",
    max_steps=5,
    checkpoint_every_n_steps=3,
    policy=PolicyConfig(...),
)
def my_agent():
    """Declarative spec."""
```

### @harbor.langgraph

```python
@harbor.langgraph(
    name="my-graph",
    config=AgentConfig(...),
    policy=PolicyConfig(...),
)
def build_graph():
    """Return a LangGraph StateGraph builder."""
    return builder
```
