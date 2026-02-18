# OpenAI ReAct Integration

Harbor wraps OpenAI function-calling agents with durable tool dispatch, governance, and audit trails.

## Overview

`HarborReActAgent` wraps the OpenAI chat completions API with `tools=` parameter, adding:

- **Durable tool dispatch** -- Each tool call runs as a Temporal activity; retries on failure
- **Per-tool policy checks** -- Tool allowlists enforced before each dispatch
- **Signed receipts** -- Every tool call and LLM response is signed
- **Memory** -- Full conversation history persisted in Redis

## Usage

### Define Tools and Agent

```python
from harbor.integrations.openai_react import HarborReActAgent
from harbor.models import AgentConfig, PolicyConfig

# Tool implementations
def web_search(query: str) -> str:
    return f"Results for '{query}': ..."

def calculator(expr: str) -> str:
    return str(eval(expr))

# OpenAI tool schemas
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate math",
            "parameters": {
                "type": "object",
                "properties": {"expr": {"type": "string"}},
                "required": ["expr"],
            },
        },
    },
]

agent = HarborReActAgent(
    system_prompt="You are a research assistant with tools.",
    tools=TOOLS,
    config=AgentConfig(agent_id="react-agent"),
    policy=PolicyConfig(
        max_spend_usd=1.0,
        allowed_tools=["web_search", "calculator"],
        block_pii=True,
    ),
    model="gpt-4o-mini",
    tool_implementations={"web_search": web_search, "calculator": calculator},
)
```

### Run the Agent

```python
from harbor.runtime import Runtime

runtime = Runtime(openai_api_key="sk-...")
agent.bind_runtime(runtime)

handle = await agent.run("What is 2+2? Search for the answer to verify.")
result = await handle.result()

print(result["steps_executed"])
print(result["history"])
```

### Using the Convenience Constructor

```python
import harbor

agent = harbor.react_agent(
    system_prompt="You are helpful.",
    tools=TOOLS,
    tool_implementations={"web_search": web_search},
    policy=PolicyConfig(allowed_tools=["web_search"]),
)
```

## How It Works

1. Tool implementations are registered in a module-level registry
2. A `ReActToolWorkflow` runs an iterative loop:
   - Call LLM with conversation history and tool schemas
   - If LLM returns tool_calls: policy check each -> dispatch -> store observation
   - If LLM returns text only: policy check final answer -> sign receipt -> done
3. Each tool dispatch is a separate Temporal activity with retry policies
4. Full conversation persisted in episodic memory (Redis)

## Tool Policy Enforcement

When `allowed_tools` is set in `PolicyConfig`, Harbor checks every tool call:

```python
policy=PolicyConfig(allowed_tools=["web_search", "calculator"])
```

If the LLM tries to call a tool not in the allowlist, the call is blocked and the agent receives an error message instead of the tool result.
