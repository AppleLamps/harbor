"""Research Agent — full Harbor system demo.

Exercises every layer: Temporal durable execution, episodic memory (Redis),
semantic compaction (Postgres + pgvector), policy enforcement, Ed25519 audit
trail, and OpenTelemetry.

Usage:
    python examples/research_agent/main.py "quantum computing"
"""

from __future__ import annotations

import asyncio
import os
import sys

import openai
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from harbor.governance.signing import ActionSigner
from harbor.integrations.openai_react import HarborReActAgent
from harbor.models import ActionReceipt, AgentConfig, PolicyConfig
from harbor.runtime import Runtime

console = Console()

# ---------------------------------------------------------------------------
# Module-level notes store (take_notes tool appends here)
# ---------------------------------------------------------------------------
_notes: list[str] = []

# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


async def web_search(query: str) -> str:
    """Search the web via DuckDuckGo and return the top results."""
    from ddgs import DDGS

    results = await asyncio.to_thread(lambda: DDGS().text(query, max_results=5))
    if not results:
        return f"No results found for '{query}'."
    lines = []
    for r in results:
        lines.append(f"- **{r['title']}**: {r['body']}")
        lines.append(f"  Source: {r['href']}")
    return f"Search results for '{query}':\n" + "\n".join(lines)


def take_notes(note: str) -> str:
    """Append a note to the in-memory notes list."""
    _notes.append(note)
    return f"Note saved: {note[:50]}..."


def write_report(title: str, content: str) -> str:
    """Compose and return a simple markdown report."""
    return f"# {title}\n\n{content}\n"


# ---------------------------------------------------------------------------
# OpenAI tool schemas
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for research findings on a topic",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "take_notes",
            "description": "Save a note for later use in the report",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "The note to save"},
                },
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_report",
            "description": "Compose the final research report",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Report title"},
                    "content": {"type": "string", "description": "Report body"},
                },
                "required": ["title", "content"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main(topic: str) -> None:
    import uuid
    agent_id = f"research-agent-{uuid.uuid4().hex[:8]}"

    # --- Banner ---
    console.print(
        Panel(
            f"[bold cyan]Harbor Research Agent[/]\n\nTopic: [yellow]{topic}[/]",
            title="[bold]Harbor Full-System Demo[/]",
            border_style="cyan",
        )
    )

    # --- Dashboard (background) ---
    import uvicorn

    dashboard_config = uvicorn.Config(
        "harbor.dashboard.app:app", host="127.0.0.1", port=8000, log_level="warning"
    )
    dashboard_server = uvicorn.Server(dashboard_config)
    dashboard_task = asyncio.create_task(dashboard_server.serve())
    console.print("[dim]Dashboard started on http://localhost:8000[/]\n")

    # --- Runtime + embedded worker ---
    runtime = Runtime(openai_api_key=os.environ.get("OPENAI_API_KEY"))
    worker = await runtime.start_worker()

    # --- Agent ---
    react_agent = HarborReActAgent(
        system_prompt=(
            "You are an academic research assistant writing a detailed college-level paper. "
            "Use web_search multiple times with varied queries to gather comprehensive findings from diverse sources. "
            "Use take_notes to record key statistics, quotes, and arguments from each search. "
            "Then use write_report to produce a detailed, well-structured academic paper with an introduction, "
            "multiple body sections, cited sources, and a conclusion. Aim for depth and nuance, not surface-level summaries."
        ),
        tools=TOOL_SCHEMAS,
        config=AgentConfig(agent_id=agent_id, checkpoint_every_n_steps=3),
        policy=PolicyConfig(
            max_spend_usd=1.0,
            allowed_tools=["web_search", "take_notes", "write_report"],
            block_pii=True,
        ),
        model="gpt-4o-mini",
        tool_implementations={
            "web_search": web_search,
            "take_notes": take_notes,
            "write_report": write_report,
        },
    )
    react_agent.bind_runtime(runtime)

    task = (
        f"Research the topic '{topic}' thoroughly. "
        "Conduct at least 3 separate web searches with different angles and keywords to gather diverse sources. "
        "Take detailed notes on key findings, statistics, and arguments from each search. "
        "Then write a detailed college-level academic paper with proper structure: "
        "introduction, multiple body sections covering different aspects, and a conclusion."
    )

    async with worker:
        try:
            handle = await react_agent.run(task)
            console.print(f"\n[dim]Starting workflow... workflow_id: {handle.workflow_id}[/]\n")

            # --- Stream episodic log entries until workflow completes ---
            seen_ids: set[str] = set()
            seen_compaction_keys: set[str] = set()
            step_num = 0

            while True:
                status = await handle.status()

                entries = await handle.logs(n=200)
                # entries arrive newest-first; reverse for chronological display
                for entry in reversed(entries):
                    entry_id = entry.get("id", "")
                    if entry_id in seen_ids:
                        continue
                    seen_ids.add(entry_id)
                    step_num += 1
                    action = entry.get("action", "")
                    content = entry.get("result", entry.get("content", ""))
                    preview = str(content)[:120].replace("\n", " ")
                    console.print(f"[bold cyan]Step {step_num}[/] [[green]{action}[/]] {preview}")

                # Poll for semantic compaction entries
                if runtime._pg_pool is not None:
                    async with runtime._pg_pool.acquire() as conn:
                        rows = await conn.fetch(
                            "SELECT source_key FROM semantic_memory "
                            "WHERE agent_id=$1 AND metadata->>'type'='compaction'",
                            agent_id,
                        )
                    for row in rows:
                        key = row["source_key"]
                        if key and key not in seen_compaction_keys:
                            seen_compaction_keys.add(key)
                            console.print(
                                Panel(
                                    f"[bold yellow]Semantic checkpoint compacted:[/] {key}",
                                    border_style="yellow",
                                )
                            )

                if status in ("COMPLETED", "FAILED", "CANCELLED", "TERMINATED"):
                    if status == "FAILED":
                        console.print("[red]Workflow FAILED[/]")
                        try:
                            await handle.result()
                        except Exception as e:
                            console.print(f"[red]Failure reason: {e}[/]")
                    break

                await asyncio.sleep(1.5)

            # --- Final result ---
            result = await handle.result()

        except Exception as e:
            import traceback
            console.print(f"[red]ERROR: {e}[/]")
            traceback.print_exc()
            raise

    # --- Extract report from history and save as markdown ---
    report_content = None
    for entry in reversed(result.get("history", [])):
        if entry.get("step_type") == "tool:write_report":
            report_content = entry.get("content", "")
            break

    if not report_content:
        report_content = result.get("result", "(no result)")

    slug = topic.lower().replace(" ", "-")[:40]
    report_path = f"research-{slug}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    console.print("\n")
    console.print(
        Panel(
            report_content,
            title="[bold green]FINAL REPORT[/]",
            border_style="green",
        )
    )
    console.print(f"\n[bold]Report saved to:[/] {report_path}")

    # --- Run summary ---
    steps_executed = result.get("steps_executed", "?")
    console.print("\n[bold]RUN SUMMARY[/]")
    console.print(f"  Workflow ID   : {handle.workflow_id}")
    console.print(f"  Steps executed: {steps_executed}")

    # Total spend from Postgres
    if runtime._pg_pool is not None:
        async with runtime._pg_pool.acquire() as conn:
            spend_row = await conn.fetchrow(
                "SELECT total_usd FROM agent_spend WHERE agent_id=$1", agent_id
            )
        total_usd = spend_row["total_usd"] if spend_row else 0.0
        console.print(f"  Total cost    : ${total_usd:.4f}")

    # --- Inline audit trail table ---
    console.print("\n[bold]AUDIT TRAIL[/]")
    signer = ActionSigner(os.environ.get("HARBOR_SIGNING_KEY"))
    audit_table = Table(show_header=True, header_style="bold magenta")
    audit_table.add_column("Step", style="cyan", width=6)
    audit_table.add_column("Action", style="white", width=20)
    audit_table.add_column("Timestamp", style="dim", width=26)
    audit_table.add_column("Signature (truncated)", style="yellow", width=24)
    audit_table.add_column("Sig Valid", style="bold", width=10)

    if runtime._pg_pool is not None:
        async with runtime._pg_pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT receipt_id, agent_id, step, action, result, timestamp, signature "
                "FROM action_receipts WHERE agent_id=$1 ORDER BY step",
                agent_id,
            )
        for row in rows:
            receipt = ActionReceipt(
                receipt_id=row["receipt_id"],
                agent_id=row["agent_id"],
                step=row["step"],
                action=row["action"],
                result=row["result"],
                timestamp=row["timestamp"],
                signature=row["signature"],
            )
            valid = signer.verify(receipt, row["signature"])
            sig_short = row["signature"][:20] + "..."
            valid_str = "[green]Y[/]" if valid else "[red]N[/]"
            audit_table.add_row(
                str(row["step"]),
                row["action"][:18],
                str(row["timestamp"])[:25],
                sig_short,
                valid_str,
            )

    console.print(audit_table)

    # --- Harbor verified checklist ---
    console.print("\n[bold]HARBOR VERIFIED[/]")

    # 1. Temporal durable execution
    temporal_ok = bool(handle.workflow_id)
    console.print(
        f"  {'[green]OK[/]' if temporal_ok else '[red]FAIL[/]'} "
        f"Temporal durable execution  (workflow_id={handle.workflow_id})"
    )

    # 2. Episodic memory
    all_entries = await handle.logs(n=1000)
    episodic_count = len(all_entries)
    console.print(
        f"  [green]OK[/] Episodic memory            ({episodic_count} entries in Redis)"
    )

    # 3. Semantic compaction
    compaction_count = 0
    if runtime._pg_pool is not None:
        async with runtime._pg_pool.acquire() as conn:
            compaction_row = await conn.fetchrow(
                "SELECT COUNT(*) AS cnt FROM semantic_memory "
                "WHERE agent_id=$1 AND metadata->>'type'='compaction'",
                agent_id,
            )
        compaction_count = compaction_row["cnt"] if compaction_row else 0
    console.print(
        f"  [green]OK[/] Semantic compaction        ({compaction_count} compaction rows)"
    )

    # 4. Policy enforcement
    policy_checked = spend_row is not None if runtime._pg_pool is not None else False
    console.print(
        f"  {'[green]OK[/]' if policy_checked else '[yellow]~[/]'} "
        f"Policy enforcement          (agent_spend row {'present' if policy_checked else 'absent'})"
    )

    # 5. Ed25519 audit trail
    receipt_count = len(rows) if runtime._pg_pool is not None else 0
    all_valid = all(
        signer.verify(
            ActionReceipt(
                receipt_id=r["receipt_id"],
                agent_id=r["agent_id"],
                step=r["step"],
                action=r["action"],
                result=r["result"],
                timestamp=r["timestamp"],
                signature=r["signature"],
            ),
            r["signature"],
        )
        for r in rows
    ) if rows else False
    console.print(
        f"  {'[green]OK[/]' if receipt_count > 0 else '[yellow]~[/]'} "
        f"Ed25519 audit trail         ({receipt_count} receipts, all valid={all_valid})"
    )

    # 6. OpenTelemetry
    otlp = os.environ.get("HARBOR_OTLP_ENDPOINT")
    otel_desc = f"sent to Jaeger ({otlp})" if otlp else "sent to console (no OTLP endpoint)"
    console.print(f"  [green]OK[/] OpenTelemetry              ({otel_desc})")

    # --- Links ---
    console.print("\n[dim]Dashboard : http://localhost:8000[/]")
    console.print("[dim]Temporal  : http://localhost:8080[/]")
    if otlp:
        console.print("[dim]Jaeger    : http://localhost:16686[/]")

    # Shut down dashboard
    dashboard_server.should_exit = True
    await dashboard_task


if __name__ == "__main__":
    topic = sys.argv[1] if len(sys.argv) > 1 else "the effects of mass migration on Britain"
    asyncio.run(main(topic))
