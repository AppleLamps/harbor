"""Harbor CLI — Typer-based command-line interface."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
from datetime import UTC, datetime

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

app = typer.Typer(name="harbor", help="Harbor — durable LLM agent runtime.")
console = Console()

_TEMPORAL_URL = os.environ.get("HARBOR_TEMPORAL_URL", "localhost:7233")
_REDIS_URL = os.environ.get("HARBOR_REDIS_URL", "redis://localhost:6379")
_POSTGRES_URL = os.environ.get(
    "HARBOR_POSTGRES_URL", "postgresql://harbor:harbor@localhost:5432/harbor"
)


def _get_runtime():
    from harbor.runtime import Runtime
    from harbor.telemetry import setup_telemetry

    setup_telemetry("harbor-cli", os.environ.get("HARBOR_OTLP_ENDPOINT"))

    try:
        return Runtime(
            temporal_address=_TEMPORAL_URL,
            redis_url=_REDIS_URL,
            postgres_dsn=_POSTGRES_URL,
            openai_api_key=os.environ.get("OPENAI_API_KEY"),
            signing_key_path=os.environ.get("HARBOR_SIGNING_KEY"),
        )
    except Exception as exc:
        console.print(f"[red]Failed to create runtime: {exc}[/]")
        raise typer.Exit(1)


# ── Step-type colorize ──────────────────────────────────────────────────────────


_STEP_COLORS = {
    "think": "blue",
    "act": "yellow",
    "observe": "cyan",
    "synthesize": "green",
}


def _colorize(step_type: str, text: str) -> str:
    color = _STEP_COLORS.get(step_type, "white")
    return f"[{color}]{text}[/{color}]"


# ── Log streaming helper ────────────────────────────────────────────────────────


async def _stream_logs(agent_id: str, console: Console, workflow_handle=None) -> None:
    """Tail Redis episodic stream in real time using XREAD BLOCK."""
    import redis.asyncio as aioredis

    stream_key = f"harbor:episodic:{agent_id}"
    r = aioredis.from_url(_REDIS_URL, decode_responses=True)
    last_id = "$"

    try:
        while True:
            results = await r.xread({stream_key: last_id}, count=10, block=500)
            if results:
                for _key, entries in results:
                    for entry_id, fields in entries:
                        last_id = entry_id
                        step = fields.get("step", "?")
                        action = fields.get("action", "")
                        result = fields.get("result", "")
                        colored = _colorize(action, f"[{action}]")
                        line = f"[dim]Step {step}[/] {colored} {result[:200]}"
                        console.print(line)

            # Check workflow completion
            if workflow_handle:
                try:
                    desc = await workflow_handle.describe()
                    if desc.status and desc.status.name in (
                        "COMPLETED",
                        "FAILED",
                        "TERMINATED",
                        "CANCELLED",
                    ):
                        break
                except Exception:
                    break
    finally:
        await r.aclose()


# ── Commands ───────────────────────────────────────────────────────────────────


@app.command()
def worker():
    """Start a Harbor worker that polls Temporal for agent tasks."""
    console.print("[bold green]Starting Harbor worker...[/]")
    runtime = _get_runtime()
    asyncio.run(runtime.run_worker())


@app.command()
def run(
    task: str = typer.Argument(help="Query / task to send to the agent"),
    module: str | None = typer.Option(
        None, "-m", "--module", help="Python module containing a @harbor.agent spec"
    ),
    follow: bool = typer.Option(False, "-f", "--follow", help="Stream logs in real time"),
    policy: str | None = typer.Option(
        None, "--policy", help="Policy JSON string or @path/to/file.json"
    ),
    steps: int | None = typer.Option(None, "--steps", help="Override max_steps"),
    sync: bool = typer.Option(False, "--sync", help="Wait for result before exiting"),
):
    """Run an agent workflow."""
    from harbor.decorator import AgentSpec
    from harbor.models import PolicyConfig

    agent_spec: AgentSpec | None = None

    if module:
        console.print(f"[bold blue]Loading agent from {module}...[/]")
        try:
            mod = importlib.import_module(module)
        except ImportError as exc:
            console.print(f"[red]Cannot import module '{module}': {exc}[/]")
            raise typer.Exit(1)

        for attr_name in dir(mod):
            attr = getattr(mod, attr_name)
            if isinstance(attr, AgentSpec):
                agent_spec = attr
                break

        if agent_spec is None:
            console.print("[bold red]No @harbor.agent found in module.[/]")
            raise typer.Exit(1)
    else:
        import harbor

        @harbor.agent(name="default-agent", max_steps=steps or 5)
        def _default_agent():
            pass

        agent_spec = _default_agent

    # Apply overrides
    if steps is not None:
        agent_spec.config.max_steps = steps
        agent_spec.max_steps = steps

    if policy:
        raw = policy
        if raw.startswith("@"):
            path = raw[1:]
            try:
                with open(path) as f:
                    raw = f.read()
            except OSError as exc:
                console.print(f"[red]Cannot read policy file '{path}': {exc}[/]")
                raise typer.Exit(1)
        try:
            policy_dict = json.loads(raw)
            agent_spec.policy = PolicyConfig(**policy_dict)
        except (json.JSONDecodeError, Exception) as exc:
            console.print(f"[red]Invalid policy JSON: {exc}[/]")
            raise typer.Exit(1)

    runtime = _get_runtime()

    async def _run():
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
            console=console,
        ) as progress:
            progress.add_task("Starting workflow...", total=None)
            handle = await runtime.start(agent_spec, task)

        console.print(f"[bold green]workflow_id:[/] {handle.workflow_id}")

        if follow or sync:
            wf_client = handle.workflow_handle
            if follow:
                await _stream_logs(agent_spec.name, console, wf_client)

            if sync:
                result = await handle.result()
                console.print("\n[bold green]Result:[/]")
                console.print(result["result"])
                console.print(
                    f"\n[dim]Steps: {result['steps_executed']} | "
                    f"Signature: {result['signature'][:16]}...[/]"
                )

    asyncio.run(_run())


@app.command()
def status(
    workflow_id: str | None = typer.Argument(None, help="Workflow ID to query"),
):
    """Show workflow list or specific workflow status."""

    async def _status():
        from temporalio.client import Client

        try:
            client = await Client.connect(_TEMPORAL_URL)
        except Exception as exc:
            console.print(f"[red]Cannot connect to Temporal at {_TEMPORAL_URL}: {exc}[/]")
            raise typer.Exit(1)

        if workflow_id:
            try:
                handle = client.get_workflow_handle(workflow_id)
                desc = await handle.describe()
                table = Table(title=f"Workflow: {workflow_id}")
                table.add_column("Property", style="bold")
                table.add_column("Value")
                table.add_row("Status", desc.status.name if desc.status else "UNKNOWN")
                table.add_row("Type", desc.workflow_type)
                table.add_row("Task Queue", desc.task_queue)
                start_time = desc.start_time
                table.add_row("Start Time", str(start_time))
                if start_time:
                    elapsed = datetime.now(UTC) - start_time
                    table.add_row("Elapsed", str(elapsed).split(".")[0])
                console.print(table)
            except Exception as exc:
                console.print(f"[red]Error querying workflow: {exc}[/]")
            return

        # List recent workflows
        table = Table(title="Recent Workflows")
        table.add_column("Workflow ID", style="bold")
        table.add_column("Status")
        table.add_column("Task Queue")
        table.add_column("Start Time")
        table.add_column("Elapsed")

        try:
            count = 0
            async for wf in client.list_workflows("WorkflowType = 'AgentWorkflow'"):
                status_name = wf.status.name if wf.status else "UNKNOWN"
                start = wf.start_time
                elapsed = "—"
                if start:
                    try:
                        if start.tzinfo is None:
                            start = start.replace(tzinfo=UTC)
                        delta = datetime.now(UTC) - start
                        elapsed = str(delta).split(".")[0]
                    except Exception:
                        pass
                table.add_row(
                    wf.id,
                    status_name,
                    wf.task_queue or "—",
                    str(start) if start else "—",
                    elapsed,
                )
                count += 1
                if count >= 20:
                    break
            if count == 0:
                console.print("[yellow]No workflows found.[/]")
                return
        except Exception as exc:
            console.print(f"[red]Error listing workflows: {exc}[/]")
            return

        console.print(table)

    asyncio.run(_status())


@app.command()
def logs(
    agent_id: str = typer.Argument(help="Agent ID to fetch episodic history for"),
    last: int = typer.Option(20, "-n", "--last", help="Number of recent entries to show"),
    follow: bool = typer.Option(False, "-f", "--follow", help="Stream logs in real time"),
):
    """Show episodic memory (step history) for an agent."""

    async def _logs():
        if follow:
            console.print(f"[dim]Streaming logs for agent '{agent_id}' (Ctrl-C to stop)...[/]")
            try:
                await _stream_logs(agent_id, console)
            except KeyboardInterrupt:
                pass
            return

        from harbor.memory.episodic import EpisodicMemory

        try:
            mem = EpisodicMemory(_REDIS_URL)
            entries = await mem.get_recent(agent_id, n=last)
        except Exception as exc:
            console.print(f"[red]Error connecting to Redis: {exc}[/]")
            return

        if not entries:
            console.print(f"[yellow]No history found for agent '{agent_id}'[/]")
            return
        for entry in reversed(entries):
            action = entry.get("action", "")
            console.print(
                f"[dim]Step {entry['step']}[/] {_colorize(action, f'[{action}]')} "
                f"{str(entry.get('result', ''))[:200]}"
            )

    asyncio.run(_logs())


@app.command()
def approve(
    workflow_id: str = typer.Argument(help="Workflow ID to send HITL approval to"),
):
    """Send HITL approval signal to a paused workflow."""

    async def _approve():
        from temporalio.client import Client

        try:
            client = await Client.connect(_TEMPORAL_URL)
            handle = client.get_workflow_handle(workflow_id)
            await handle.signal("hitl_approve")
            console.print(f"[bold green]Approval sent to {workflow_id}[/]")
        except Exception as exc:
            console.print(f"[red]Error: {exc}[/]")

    asyncio.run(_approve())


@app.command()
def reject(
    workflow_id: str = typer.Argument(help="Workflow ID to send HITL rejection to"),
):
    """Send HITL rejection signal to a paused workflow."""

    async def _reject():
        from temporalio.client import Client

        try:
            client = await Client.connect(_TEMPORAL_URL)
            handle = client.get_workflow_handle(workflow_id)
            await handle.signal("hitl_reject")
            console.print(f"[bold red]Rejection sent to {workflow_id}[/]")
        except Exception as exc:
            console.print(f"[red]Error: {exc}[/]")

    asyncio.run(_reject())


@app.command()
def pause(
    workflow_id: str = typer.Argument(help="Workflow ID to pause"),
):
    """Send a pause signal to a running workflow."""

    async def _pause():
        from temporalio.client import Client

        try:
            client = await Client.connect(_TEMPORAL_URL)
            handle = client.get_workflow_handle(workflow_id)
            await handle.signal("pause")
            console.print(f"[bold yellow]Pause signal sent to {workflow_id}[/]")
        except Exception as exc:
            console.print(f"[red]Error: {exc}[/]")

    asyncio.run(_pause())


@app.command()
def resume(
    workflow_id: str = typer.Argument(help="Workflow ID to resume"),
):
    """Send a resume signal to a paused workflow."""

    async def _resume():
        from temporalio.client import Client

        try:
            client = await Client.connect(_TEMPORAL_URL)
            handle = client.get_workflow_handle(workflow_id)
            await handle.signal("resume")
            console.print(f"[bold green]Resume signal sent to {workflow_id}[/]")
        except Exception as exc:
            console.print(f"[red]Error: {exc}[/]")

    asyncio.run(_resume())


@app.command()
def audit(
    agent_id: str = typer.Argument(help="Agent ID to audit"),
    export: bool = typer.Option(False, "--export", help="Export audit to JSON file"),
):
    """Show signed action receipts for an agent."""

    async def _audit():
        import asyncpg

        from harbor.governance.signing import ActionSigner
        from harbor.models import ActionReceipt

        try:
            conn = await asyncpg.connect(_POSTGRES_URL)
            rows = await conn.fetch(
                "SELECT receipt_id, agent_id, step, action, result, timestamp, signature "
                "FROM action_receipts WHERE agent_id = $1 ORDER BY step",
                agent_id,
            )
            await conn.close()
        except Exception as exc:
            console.print(f"[red]Error connecting to Postgres: {exc}[/]")
            return

        if not rows:
            console.print(f"[yellow]No receipts found for agent '{agent_id}'[/]")
            return

        key_path = os.environ.get("HARBOR_SIGNING_KEY")
        signer = ActionSigner(key_path)

        table = Table(title=f"Audit Trail: {agent_id}")
        table.add_column("Step", style="bold")
        table.add_column("Action")
        table.add_column("Receipt ID")
        table.add_column("Timestamp")
        table.add_column("Sig Valid")

        export_data = []
        for r in rows:
            receipt = ActionReceipt(
                receipt_id=r["receipt_id"],
                agent_id=r["agent_id"],
                step=r["step"],
                action=r["action"],
                result=r["result"],
                timestamp=r["timestamp"],
                signature=r["signature"],
            )
            valid = signer.verify(receipt, r["signature"])
            mark = "[green]Y[/]" if valid else "[red]X[/]"
            table.add_row(
                str(r["step"]),
                r["action"],
                r["receipt_id"][:12] + "...",
                str(r["timestamp"]),
                mark,
            )
            if export:
                export_data.append(receipt.model_dump(mode="json"))

        console.print(table)
        console.print(f"\n[dim]Public key: {signer.export_public_key()[:24]}...[/]")

        if export:
            filename = f"audit_{agent_id}.json"
            with open(filename, "w") as f:
                json.dump(export_data, f, indent=2, default=str)
            console.print(f"[green]Exported to {filename}[/]")

    asyncio.run(_audit())


@app.command()
def agents():
    """Show all agents with run counts and spend."""

    async def _agents():
        import asyncpg

        try:
            conn = await asyncpg.connect(_POSTGRES_URL)
        except Exception as exc:
            console.print(f"[red]Cannot connect to Postgres: {exc}[/]")
            raise typer.Exit(1)

        try:
            rows = await conn.fetch(
                """
                SELECT ar.agent_id,
                       COUNT(*) FILTER (WHERE ar.step = 0) AS total_runs,
                       COUNT(*) AS total_steps,
                       COALESCE(s.total_usd, 0) AS total_spend,
                       MAX(ar.timestamp) AS last_active
                FROM action_receipts ar
                LEFT JOIN agent_spend s ON ar.agent_id = s.agent_id
                GROUP BY ar.agent_id, s.total_usd
                ORDER BY last_active DESC
                """
            )
        except Exception as exc:
            console.print(f"[red]Query failed: {exc}[/]")
            await conn.close()
            return
        finally:
            await conn.close()

        if not rows:
            console.print("[yellow]No agent data found.[/]")
            return

        table = Table(title="Agents")
        table.add_column("Agent ID", style="bold")
        table.add_column("Total Runs")
        table.add_column("Total Steps")
        table.add_column("Spend (USD)")
        table.add_column("Last Active")

        for row in rows:
            table.add_row(
                row["agent_id"],
                str(row["total_runs"]),
                str(row["total_steps"]),
                f"${float(row['total_spend']):.4f}",
                str(row["last_active"]),
            )

        console.print(table)

    asyncio.run(_agents())


@app.command()
def cost(
    agent_id: str = typer.Argument(help="Agent ID to inspect costs for"),
):
    """Show cost breakdown for an agent."""

    async def _cost():
        import asyncpg

        try:
            conn = await asyncpg.connect(_POSTGRES_URL)
        except Exception as exc:
            console.print(f"[red]Cannot connect to Postgres: {exc}[/]")
            raise typer.Exit(1)

        try:
            spend_row = await conn.fetchrow(
                "SELECT total_usd FROM agent_spend WHERE agent_id = $1", agent_id
            )
            steps_row = await conn.fetchrow(
                "SELECT COUNT(*) FROM action_receipts WHERE agent_id = $1", agent_id
            )
            runs_row = await conn.fetchrow(
                "SELECT COUNT(*) FILTER (WHERE step = 0) FROM action_receipts WHERE agent_id = $1",
                agent_id,
            )
        except Exception as exc:
            console.print(f"[red]Query failed: {exc}[/]")
            await conn.close()
            return
        finally:
            await conn.close()

        total_usd = float(spend_row["total_usd"]) if spend_row else 0.0
        total_steps = int(steps_row[0]) if steps_row else 0
        total_runs = int(runs_row[0]) if runs_row else 0
        avg_per_run = total_usd / total_runs if total_runs > 0 else 0.0
        avg_per_step = total_usd / total_steps if total_steps > 0 else 0.0

        table = Table(title=f"Cost: {agent_id}")
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        table.add_row("Total Spend (USD)", f"${total_usd:.4f}")
        table.add_row("Total Runs", str(total_runs))
        table.add_row("Total Steps", str(total_steps))
        table.add_row("Avg per Run (USD)", f"${avg_per_run:.4f}")
        table.add_row("Avg per Step (USD)", f"${avg_per_step:.6f}")
        console.print(table)

        # Spend bar chart using Progress
        if total_usd > 0:
            console.print("\n[dim]Spend bar:[/]")
            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(bar_width=40),
                TextColumn("{task.percentage:.0f}%"),
                console=console,
            ) as progress:
                task_id = progress.add_task(agent_id, total=100)
                progress.update(task_id, completed=min(100, total_usd * 100))

    asyncio.run(_cost())


@app.command()
def dashboard(
    port: int = typer.Option(3000, "--port", help="Port to run dashboard on"),
):
    """Launch the Harbor web dashboard."""
    console.print(f"[bold green]Starting Harbor dashboard on port {port}...[/]")
    subprocess.run(
        ["uvicorn", "harbor.dashboard.app:app", "--host", "0.0.0.0", "--port", str(port)],
        check=False,
    )


if __name__ == "__main__":
    app()
