"""Hello Agent — a working 5-step ReAct demo with checkpointing."""

import argparse

import harbor
from harbor.models import PolicyConfig


@harbor.agent(
    name="hello-agent",
    model="gpt-4o-mini",
    max_steps=5,
    checkpoint_every_n_steps=3,
    policy=PolicyConfig(max_spend_usd=1.0, allowed_tools=[], block_pii=True),
)
def hello_agent():
    """A simple agent: think -> act -> observe -> think -> synthesize."""


if __name__ == "__main__":
    import asyncio
    import os

    from rich.console import Console

    from harbor.runtime import Runtime

    console = Console()

    parser = argparse.ArgumentParser(description="Run the Hello Agent example")
    parser.add_argument("--steps", type=int, default=None, help="Override max_steps")
    parser.add_argument("-q", "--query", default="Why is the sky blue?", help="Query to send")
    args = parser.parse_args()

    if args.steps is not None:
        hello_agent.max_steps = args.steps
        hello_agent.config = hello_agent.config.model_copy(update={"max_steps": args.steps})

    async def main():
        runtime = Runtime(openai_api_key=os.environ.get("OPENAI_API_KEY"))
        handle = await runtime.run(hello_agent, args.query)
        result = await handle.result()

        console.print(f"\n[bold green]Agent:[/] {result['agent_name']}")
        console.print(f"[bold green]Steps:[/] {result['steps_executed']}")
        for i, step in enumerate(result["history"]):
            console.print(f"\n[bold cyan]Step {i} [{step['step_type']}]:[/]")
            console.print(step["content"])
        console.print(f"\n[dim]Workflow: {handle.workflow_id}")
        console.print(f"Signature: {result['signature'][:32]}...[/]")

        # Final summary
        console.print("\n[bold]Summary:[/]")
        console.print(f"  Steps completed: {result['steps_executed']}")
        console.print(f"  Workflow ID: {handle.workflow_id}")

    asyncio.run(main())
