# Governance

Harbor provides comprehensive governance for LLM agents through policy enforcement, PII detection, audit trails, and human-in-the-loop (HITL) approval flows.

## Policy Engine

Every agent step is checked against a `PolicyConfig`:

```python
from harbor.models import PolicyConfig

policy = PolicyConfig(
    max_spend_usd=10.0,        # Budget limit
    allowed_tools=["search"],   # Tool allowlist (empty = allow all)
    block_pii=True,             # Block PII in outputs
)
```

### Budget Enforcement

Harbor tracks cumulative spend per agent using atomic Postgres upserts. When an agent exceeds its budget, the step is rejected.

### Tool Allowlist

When `allowed_tools` is non-empty, only listed tools can be called. Unknown tools are blocked with a policy violation.

### PII Detection

When `block_pii=True`, agent outputs are scanned for:

- Email addresses
- Social Security Numbers (XXX-XX-XXXX)
- Phone numbers (XXX-XXX-XXXX)
- Credit card numbers (Visa, Mastercard, Amex)

## Audit Trail

Every agent step produces an `ActionReceipt` signed with Ed25519:

```python
class ActionReceipt:
    receipt_id: str      # UUID
    agent_id: str        # Agent identifier
    step: int            # Step number
    action: str          # Step type (think, act, observe, etc.)
    result: str          # Step output
    timestamp: datetime  # UTC timestamp
    signature: str       # Ed25519 signature (base64url)
```

Receipts are stored in Postgres and can be verified at any time:

```bash
harbor audit my-agent           # View receipts
harbor audit my-agent --export  # Export to JSON
```

## Human-in-the-Loop (HITL)

Harbor enters HITL mode when:

1. **Policy violations** -- After a policy violation, the workflow pauses for human review
2. **Drift detection** -- When the agent drifts from its goal (low cosine similarity), HITL is triggered

### HITL Flow

1. Workflow pauses and waits for a signal (up to 24 hours)
2. Human reviews the situation via CLI or dashboard
3. Human sends approval or rejection:

```bash
harbor approve <workflow-id>   # Allow the agent to continue
harbor reject <workflow-id>    # Terminate the workflow
```

## Drift Detection

At checkpoint intervals, Harbor compares the agent's recent work against the original goal using cosine similarity of embeddings:

- **Similarity >= 0.4** -- No drift detected
- **Similarity < 0.4** -- Drift detected, increment counter
- **2+ consecutive drifts** -- Enter HITL for human review

## Viewing Governance Data

```bash
# View all agents with spend data
harbor agents

# View cost breakdown
harbor cost my-agent

# View audit trail
harbor audit my-agent

# Export audit trail to JSON
harbor audit my-agent --export
```
