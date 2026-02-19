"""Temporal activities — all I/O (LLM, Redis, Postgres, signing) lives here."""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime

import asyncpg
import structlog
from opentelemetry import trace
from temporalio import activity

from harbor.governance.policy import PolicyEnforcer
from harbor.governance.signing import ActionSigner
from harbor.memory.episodic import EpisodicMemory
from harbor.memory.semantic import SemanticMemory
from harbor.models import ActionReceipt, DriftResult, PolicyConfig

logger = structlog.get_logger()

# Module-level tracer — no-op until setup_telemetry() is called by the worker process
_tracer = trace.get_tracer("harbor.activities")

# Module-level defaults — None until configure() is called by Runtime before the worker starts
_openai_client = None
_episodic: EpisodicMemory | None = None
_semantic: SemanticMemory | None = None
_action_signer: ActionSigner | None = None
_pg_pool: asyncpg.Pool | None = None


def configure(
    openai_client=None,
    redis_url: str = "redis://localhost:6379",
    postgres_dsn: str = "postgresql://harbor:harbor@localhost:5432/harbor",
    action_signer: ActionSigner | None = None,
    redis_pool=None,
    postgres_pool=None,
):
    """Called by Runtime to inject dependencies before the worker starts."""
    global _openai_client, _episodic, _semantic, _action_signer, _pg_pool
    _openai_client = openai_client
    _episodic = EpisodicMemory(redis_url, pool=redis_pool)
    _semantic = SemanticMemory(postgres_dsn, pool=postgres_pool)
    if action_signer:
        _action_signer = action_signer
    _pg_pool = postgres_pool


STEP_PROMPTS = {
    "think": "Analyze the query and break down what needs to be done. Think step by step.",
    "act": "Based on your analysis, take action and provide a concrete answer or solution.",
    "observe": "Review and evaluate the results of the action taken. Note what needs refinement.",
    "synthesize": "Synthesize your thinking and action into a final, clear response.",
}


@activity.defn
async def agent_step(input: dict) -> dict:
    """Call the LLM for one step of the ReAct loop.

    input: {agent_name, model, step_type, query, history, episodic_context}
    returns: {step_type, content}
    """
    step_type = input["step_type"]
    query = input["query"]
    history = input.get("history", [])
    model = input.get("model", "gpt-4o-mini")
    episodic_context = input.get("episodic_context", [])

    with _tracer.start_as_current_span(
        "agent_step",
        attributes={
            "agent_id": input["agent_name"],
            "step_type": step_type,
            "model": model,
        },
    ):
        system_parts = [f"You are {input['agent_name']}. {STEP_PROMPTS[step_type]}"]
        if episodic_context:
            context_lines = []
            for entry in episodic_context:
                step, act, res = entry["step"], entry["action"], entry["result"]
                context_lines.append(f"  Step {step} [{act}]: {res}")
            system_parts.append("\nRecent memory context:\n" + "\n".join(context_lines))

        messages = [
            {"role": "system", "content": "\n".join(system_parts)},
        ]
        for h in history:
            messages.append({"role": "assistant", "content": f"[{h['step_type']}] {h['content']}"})
        messages.append({"role": "user", "content": query})

        activity.logger.info(f"agent_step: {step_type} for {input['agent_name']}")

        if _openai_client is None:
            # Fallback for testing without an API key
            content = f"[{step_type}] Mock response for: {query}"
        else:
            response = await _openai_client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=1024,
            )
            content = response.choices[0].message.content or ""

        return {"step_type": step_type, "content": content}


@activity.defn
async def store_episodic(input: dict) -> str:
    """Write a step to Redis episodic memory stream.

    input: {agent_id, step, action, result}
    returns: stream entry ID
    """
    return await _episodic.append(
        input["agent_id"], input["step"], input["action"], input["result"]
    )


@activity.defn
async def load_episodic(input: dict) -> list[dict]:
    """Load recent episodic memory for an agent.

    input: {agent_id, n}
    returns: list of {id, step, action, result}
    """
    return await _episodic.get_recent(input["agent_id"], n=input.get("n", 20))


@activity.defn
async def query_semantic(input: dict) -> list[dict]:
    """Search pgvector for similar memories.

    input: {agent_name, embedding, limit}
    """
    return await _semantic.search(
        agent_id=input["agent_name"],
        query_embedding=input["embedding"],
        top_k=input.get("limit", 5),
    )


@activity.defn
async def embed_text(input: dict) -> list[float]:
    """Generate an embedding for the given text.

    input: {text}
    returns: 1536-dim embedding vector
    """
    if _openai_client is None:
        # Fallback for testing: return a zero vector
        return SemanticMemory.zero_embedding(1536)

    response = await _openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=input["text"],
    )
    return response.data[0].embedding


@activity.defn
async def compact_memory(input: dict) -> dict:
    """Compact recent episodic steps into a semantic memory summary.

    input: {agent_id, steps: list[dict]}
    returns: {agent_id, step_range, summary_length}
    """
    steps = input["steps"]
    if not steps:
        return {"agent_id": input["agent_id"], "step_range": "empty", "summary_length": 0}

    step_nums = [s["step"] for s in steps]
    step_range = f"{min(step_nums)}-{max(step_nums)}"

    with _tracer.start_as_current_span(
        "compact_memory",
        attributes={
            "agent_id": input["agent_id"],
            "step_range": step_range,
        },
    ):
        # Build summary text from step entries
        lines = []
        for s in steps:
            lines.append(f"Step {s['step']} [{s['action']}]: {s['result']}")
        summary_text = "\n".join(lines)

        # Get embedding for summary
        if _openai_client is None:
            embedding = SemanticMemory.zero_embedding(1536)
        else:
            response = await _openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=summary_text,
            )
            embedding = response.data[0].embedding

        await _semantic.compact_and_store(
            agent_id=input["agent_id"],
            summary_text=summary_text,
            embedding=embedding,
            step_range=step_range,
        )

        return {
            "agent_id": input["agent_id"],
            "step_range": step_range,
            "summary_length": len(summary_text),
        }


@activity.defn
async def sign_action(input: dict) -> dict:
    """Sign an action receipt with Ed25519 (legacy, kept for backward compat).

    input: {agent_id, step, action, result}
    returns: ActionReceipt as dict
    """
    receipt = ActionReceipt(
        receipt_id=str(uuid.uuid4()),
        agent_id=input["agent_id"],
        step=input["step"],
        action=input["action"],
        result=input["result"],
        timestamp=datetime.now(UTC),
        signature="",
    )
    if _action_signer:
        receipt.signature = _action_signer.sign(receipt)
    return receipt.model_dump(mode="json")


# --- Governance activities ---


@activity.defn
async def check_policy(input: dict) -> dict:
    """Run policy checks on an agent step.

    input: {agent_id, step, action, tool, cost_usd, text, policy_config}
    returns: PolicyResult as dict
    """
    with _tracer.start_as_current_span(
        "check_policy",
        attributes={
            "agent_id": input["agent_id"],
            "step": input.get("step", 0),
            "action": input["action"],
        },
    ):
        config = PolicyConfig(**input["policy_config"])
        enforcer = PolicyEnforcer(config=config, db_pool=_pg_pool)
        result = await enforcer.check(
            agent_id=input["agent_id"],
            action=input["action"],
            tool=input.get("tool"),
            cost_usd=input.get("cost_usd", 0.0),
            text=input.get("text", ""),
            step=input.get("step", 0),
        )
        return result.model_dump()


@activity.defn
async def sign_and_store_receipt(input: dict) -> dict:
    """Sign an action receipt and store it in Postgres.

    input: {agent_id, step, action, result}
    returns: {receipt_id, signature}
    """
    with _tracer.start_as_current_span(
        "sign_and_store_receipt",
        attributes={
            "agent_id": input["agent_id"],
            "step": input["step"],
        },
    ):
        receipt = ActionReceipt(
            receipt_id=str(uuid.uuid4()),
            agent_id=input["agent_id"],
            step=input["step"],
            action=input["action"],
            result=input["result"],
            timestamp=datetime.now(UTC),
            signature="",
        )

        # Sign
        if _action_signer:
            receipt.signature = _action_signer.sign(receipt)

        # Persist to Postgres
        if _pg_pool:
            async with _pg_pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO action_receipts"
                    " (receipt_id, agent_id, step, action, result, timestamp, signature)"
                    " VALUES ($1, $2, $3, $4, $5, $6, $7)",
                    receipt.receipt_id,
                    receipt.agent_id,
                    receipt.step,
                    receipt.action,
                    receipt.result,
                    receipt.timestamp,
                    receipt.signature,
                )

        return {"receipt_id": receipt.receipt_id, "signature": receipt.signature}


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


@activity.defn
async def detect_drift(input: dict) -> dict:
    """Detect if the agent has drifted from its goal.

    input: {agent_id, goal_text}
    returns: DriftResult as dict
    """
    agent_id = input["agent_id"]
    goal_text = input["goal_text"]

    with _tracer.start_as_current_span(
        "detect_drift",
        attributes={"agent_id": agent_id},
    ):
        # 1. Embed goal text
        if _openai_client is None:
            goal_embedding = SemanticMemory.zero_embedding(1536)
        else:
            response = await _openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=goal_text,
            )
            goal_embedding = response.data[0].embedding

        # 2. Get last 2 semantic entries
        recent = await _semantic.get_recent(agent_id, n=2)
        if not recent:
            # No entries yet — no drift
            return DriftResult(drifted=False, similarity=1.0).model_dump()

        # 3. Cosine similarity between goal and latest entry
        latest_embedding = recent[0]["embedding"]
        similarity = _cosine_similarity(goal_embedding, latest_embedding)

        # 4. Drifted if similarity < 0.4
        return DriftResult(drifted=similarity < 0.4, similarity=similarity).model_dump()
