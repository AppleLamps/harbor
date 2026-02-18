"""LangGraph Agent — a 3-node research pipeline wrapped with Harbor governance.

Demonstrates: durable execution + governance on a real LangGraph graph.
Nodes: research -> analyze -> summarize

Requires: pip install langgraph
"""

import harbor
from harbor.models import AgentConfig, PolicyConfig

try:
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


class ResearchState(TypedDict, total=False):
    query: str
    research_results: str
    analysis: str
    summary: str


def research_node(state: dict) -> dict:
    """Gather research data for the query."""
    query = state.get("query", "unknown topic")
    return {
        "research_results": (
            f"Research findings on '{query}': Key facts gathered from multiple sources."
        )
    }


def analyze_node(state: dict) -> dict:
    """Analyze the research results."""
    results = state.get("research_results", "")
    return {
        "analysis": f"Analysis of findings: {results[:100]}... Pattern: consistent evidence found."
    }


def summarize_node(state: dict) -> dict:
    """Produce a final summary."""
    analysis = state.get("analysis", "")
    return {
        "summary": (
            f"Executive Summary: {analysis[:80]}... Conclusion: topic well-supported by evidence."
        )
    }


@harbor.langgraph(
    name="research-pipeline",
    config=AgentConfig(agent_id="research-pipeline", checkpoint_every_n_steps=3),
    policy=PolicyConfig(max_spend_usd=2.0, block_pii=True),
)
def build_research_graph():
    """Build a 3-node research pipeline graph."""
    if not HAS_LANGGRAPH:
        raise ImportError("langgraph is required: pip install langgraph")

    builder = StateGraph(ResearchState)
    builder.add_node("research", research_node)
    builder.add_node("analyze", analyze_node)
    builder.add_node("summarize", summarize_node)

    builder.add_edge(START, "research")
    builder.add_edge("research", "analyze")
    builder.add_edge("analyze", "summarize")
    builder.add_edge("summarize", END)

    return builder


if __name__ == "__main__":
    import asyncio
    import os

    from rich.console import Console

    from harbor.runtime import Runtime

    console = Console()

    async def main():
        if not HAS_LANGGRAPH:
            console.print("[red]langgraph not installed. Run: pip install langgraph[/]")
            return

        runtime = Runtime(openai_api_key=os.environ.get("OPENAI_API_KEY"))

        initial_state = {"query": "What are the latest advances in quantum computing?"}
        handle = await runtime.start_langgraph(
            build_research_graph,
            initial_state=initial_state,
            task="Research quantum computing advances",
        )
        result = await handle.result()

        console.print(f"\n[bold green]Agent:[/] {result['agent_name']}")
        console.print(f"[bold green]Nodes executed:[/] {result['nodes_executed']}")
        for i, entry in enumerate(result["history"]):
            console.print(f"\n[bold cyan]Node: {entry['node']}[/]")
            console.print(str(entry["state_update"])[:200])
        console.print(f"\n[bold green]Final result:[/] {result['result'][:300]}")
        console.print(f"\n[dim]Workflow: {handle.workflow_id}")
        console.print(f"Signature: {result['signature'][:32]}...[/]")

    asyncio.run(main())
