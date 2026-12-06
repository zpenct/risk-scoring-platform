"""Test doubles for the agent: a scripted LLM and a tool backend that records its calls."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from riskplat.agent.agent import ToolOutput, ToolSpec

TOOL_NAMES = [
    "score_transaction",
    "get_model_metrics",
    "get_drift_summary",
    "list_risky_transactions",
]
DRIFT_JSON = json.dumps({"date": "2018-04-28", "worst_status": "ok", "simulated": False})


def text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


def use(call_id: str, name: str, **arguments: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=arguments)


def reply(*blocks: SimpleNamespace) -> SimpleNamespace:
    stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    usage = SimpleNamespace(input_tokens=100, output_tokens=20)
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=usage)


class FakeLLM:
    """Plays back ``replies`` in order (an exception instance is raised) and records requests."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        self.messages = self  # the loop calls llm.messages.create(...)

    async def create(self, **request: Any) -> Any:
        self.requests.append(request)
        if not self.replies:
            raise AssertionError("the agent made more LLM requests than the test scripted")
        next_reply = self.replies.pop(0)
        if isinstance(next_reply, Exception):
            raise next_reply
        return next_reply


class FakeBackend:
    """Four tools. ``outputs`` maps a tool name to a ToolOutput, an exception or a function."""

    def __init__(self, **outputs: Any) -> None:
        self.outputs = outputs
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec(n, f"{n} description", {"type": "object"}) for n in TOOL_NAMES]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        self.calls.append((name, arguments))
        output = self.outputs.get(name, ToolOutput(DRIFT_JSON, False))
        if isinstance(output, Exception):
            raise output
        return output(arguments) if callable(output) else output
