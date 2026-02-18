"""ReAct Agent — an OpenAI function-calling agent with 2 mock tools, wrapped with Harbor governance.

Demonstrates: durable tool dispatch + policy enforcement + full audit trail.
Tools: web_search, calculator
"""

from harbor.integrations.openai_react import HarborReActAgent
from harbor.models import AgentConfig, PolicyConfig

# --- Mock tool implementations ---


def web_search(query: str) -> str:
    """Simulate a web search."""
    return f"Search results for '{query}': Found 3 relevant articles about the topic."


def calculator(expr: str) -> str:
    """Evaluate a math expression safely."""
    try:
        # Only allow safe math operations
        allowed = set("0123456789+-*/.() ")
        if all(c in allowed for c in expr):
            return str(eval(expr))  # noqa: S307
        return f"Error: expression '{expr}' contains disallowed characters"
    except Exception as e:
        return f"Error: {e}"


# --- OpenAI tool schemas ---

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for information",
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
            "name": "calculator",
            "description": "Evaluate a mathematical expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "The math expression to evaluate"},
                },
                "required": ["expr"],
            },
        },
    },
]

# --- Agent ---

react_agent = HarborReActAgent(
    system_prompt=(
        "You are a research assistant with access to web search and a calculator. "
        "Use the tools to answer the user's question step by step."
    ),
    tools=TOOL_SCHEMAS,
    config=AgentConfig(agent_id="react-researcher", checkpoint_every_n_steps=5),
    policy=PolicyConfig(
        max_spend_usd=1.0,
        allowed_tools=["web_search", "calculator"],
        block_pii=True,
    ),
    model="gpt-4o-mini",
    tool_implementations={
        "web_search": web_search,
        "calculator": calculator,
    },
)


if __name__ == "__main__":
    import asyncio
    import os

    from rich.console import Console

    from harbor.runtime import Runtime

    console = Console()

    async def main():
        runtime = Runtime(openai_api_key=os.environ.get("OPENAI_API_KEY"))
        react_agent.bind_runtime(runtime)

        handle = await react_agent.run(
            "What is the population of Tokyo? Calculate 3.7 * the population in millions."
        )
        result = await handle.result()

        console.print(f"\n[bold green]Agent:[/] {result['agent_name']}")
        console.print(f"[bold green]Steps:[/] {result['steps_executed']}")
        for i, step in enumerate(result["history"]):
            step_type = step.get("step_type", "unknown")
            content = step.get("content", "")[:200]
            console.print(f"\n[bold cyan]Step {i} [{step_type}]:[/]")
            console.print(content)
        console.print(f"\n[bold green]Final result:[/] {result['result'][:300]}")
        console.print(f"\n[dim]Workflow: {handle.workflow_id}")
        console.print(f"Signature: {result['signature'][:32]}...[/]")

    asyncio.run(main())
