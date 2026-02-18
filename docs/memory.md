# Memory System

Harbor uses a hybrid memory architecture with two layers optimized for different access patterns.

## Architecture

| Layer | Store | Purpose | Access Pattern |
|-------|-------|---------|----------------|
| Episodic (STM) | Redis Streams | Per-workflow step history | Fast append, recent reads |
| Semantic (LTM) | Postgres + pgvector | Cross-run knowledge | Vector similarity search |

## Episodic Memory (Short-Term)

Each agent step is appended to a Redis Stream keyed by agent ID:

```
harbor:episodic:{agent_id}
```

Fields per entry: `{step, action, result}`

### Operations

- **Append** -- Write a new step (O(1))
- **Get Recent** -- Read N most recent entries (newest first)
- **Get Window** -- Read entries in a time/ID range (oldest first)
- **Clear** -- Delete all entries for an agent

### TTL

Episodic entries expire after 30 days (configurable).

### CLI Access

```bash
harbor logs my-agent              # View last 20 entries
harbor logs my-agent -n 50        # View last 50 entries
harbor logs my-agent --follow     # Stream in real time
```

## Semantic Memory (Long-Term)

Semantic memory stores text + 1536-dimensional embeddings in Postgres with pgvector:

```sql
CREATE TABLE semantic_memory (
    id BIGSERIAL PRIMARY KEY,
    agent_id TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding vector(1536) NOT NULL,
    metadata JSONB DEFAULT '{}',
    source_key TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);
```

### Vector Search

Cosine similarity search finds relevant memories:

```python
results = await semantic.search(
    agent_id="my-agent",
    query_embedding=embedding,
    top_k=5,
)
```

### Idempotent Upserts

When `source_key` is provided, upserts are idempotent (no duplicate entries).

## Memory Compaction

At checkpoint intervals (configurable via `checkpoint_every_n_steps`), Harbor compacts recent episodic memory into semantic memory:

1. Load the last N episodic entries
2. Build a summary text from step entries
3. Generate an embedding for the summary
4. Store in semantic memory with `source_key` for idempotency

This prevents unbounded memory growth while preserving important context.

### Configuration

```python
@harbor.agent(
    name="my-agent",
    checkpoint_every_n_steps=3,  # Compact every 3 steps
)
```

## Drift Detection

At each compaction checkpoint, Harbor also runs drift detection:

1. Embed the original goal/query
2. Get the latest semantic memory entry
3. Compute cosine similarity
4. If similarity < 0.4, flag as drifted
