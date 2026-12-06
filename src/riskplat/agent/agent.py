"""Tool-use loop of the analyst agent.

The loop talks to two things only, both passed in:

* ``llm``: an object with ``messages.create(...)`` in the Anthropic Messages format (the
  ``anthropic`` client, pointed at DeepSeek's compatible endpoint by default, decision D34).
* ``backend``: the MCP tools. The agent can call exactly the tools the backend lists and nothing
  else: a tool name the model makes up is answered with an error and is never run.

This module imports nothing that could reach the network, the file system or a process (a test
checks the import list), so every effect of the agent goes through the MCP tools, which are
read-only.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from riskplat.agent.prompts import CITATION_REMINDER, SYSTEM_PROMPT, Citation, find_citations

if TYPE_CHECKING:
    from riskplat.config import Config

logger = logging.getLogger(__name__)

STATUS_ANSWERED = "answered"
STATUS_TOOL_LIMIT = "tool_limit"  # the model kept asking for tools after the limit
STATUS_ROUND_LIMIT = "round_limit"  # safety stop: too many LLM requests for one question
STATUS_EMPTY = "empty"  # the model returned no text
NO_ANSWER_TEXT = "No answer: the agent stopped before the model gave a final answer."
EXTRA_ROUNDS = 2  # LLM requests allowed beyond one per tool call and per citation reminder


class AgentError(Exception):
    """The LLM request failed or the agent could not run."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolOutput:
    """What a tool returned: the JSON text of its result and whether it reported an error."""

    text: str
    is_error: bool


class ToolBackend(Protocol):
    async def list_tools(self) -> list[ToolSpec]: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutput: ...


@dataclass
class ToolCall:
    """A tool call that was sent to the backend."""

    name: str
    arguments: dict[str, Any]
    output: str
    is_error: bool

    @property
    def label(self) -> str:
        """Short text for logs and the console; a nested value (a transaction) is shortened."""
        parts = [
            f"{k}=..." if isinstance(v, dict) else f"{k}={v}" for k, v in self.arguments.items()
        ]
        return f"{self.name}({', '.join(parts)})"


@dataclass
class AgentAnswer:
    question: str
    text: str = ""
    status: str = STATUS_ANSWERED
    tool_calls: list[ToolCall] = field(default_factory=list)
    rejected_calls: int = 0  # tool requests that were not run (over the limit or unknown name)
    citations: list[Citation] = field(default_factory=list)
    citation_problems: list[str] = field(default_factory=list)
    reminders: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def tools_used(self) -> list[str]:
        return [call.name for call in self.tool_calls]

    @property
    def cited(self) -> bool:
        """True when every fact is attributed: no problems, and a citation if tools were used."""
        return self.status == STATUS_ANSWERED and not self.citation_problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.text,
            "status": self.status,
            "tool_calls": [
                {
                    "tool": c.name,
                    "arguments": c.arguments,
                    "is_error": c.is_error,
                }
                for c in self.tool_calls
            ],
            "rejected_calls": self.rejected_calls,
            "citations": [{"tool": c.tool, "arguments": c.arguments} for c in self.citations],
            "citation_problems": self.citation_problems,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


def _error_text(code: str, message: str) -> str:
    return json.dumps({"error": {"code": code, "message": message}})


def _block_param(block: Any) -> dict[str, Any]:
    """An assistant content block as a request parameter (sent back unchanged in the history)."""
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    dump = getattr(block, "model_dump", None)
    if dump is None:
        raise AgentError(f"Cannot send back a {block.type!r} block from the model")
    return dump(exclude_none=True)


class AnalystAgent:
    """Answers questions by letting the model call the backend's tools (bounded)."""

    def __init__(
        self, llm: Any, backend: ToolBackend, cfg: Config, system_prompt: str = SYSTEM_PROMPT
    ) -> None:
        self.llm = llm
        self.backend = backend
        self.model = cfg.llm_model
        self.system_prompt = system_prompt
        self.max_tool_calls = cfg.agent.max_tool_calls
        self.max_tokens = cfg.agent.max_tokens
        self.temperature = cfg.agent.temperature
        self.max_reminders = cfg.agent.max_citation_reminders
        self._tools: list[ToolSpec] | None = None

    async def tools(self) -> list[ToolSpec]:
        """The tools the backend offers (discovered once)."""
        if self._tools is None:
            self._tools = await self.backend.list_tools()
            logger.info("agent_tools_discovered names=%s", [t.name for t in self._tools])
        return self._tools

    async def ask(self, question: str) -> AgentAnswer:
        """Answer one question. Each question is independent (no memory of earlier ones)."""
        tools = await self.tools()
        known = {t.name for t in tools}
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        answer = AgentAnswer(question=question)
        max_rounds = self.max_tool_calls + self.max_reminders + EXTRA_ROUNDS
        rounds = 0
        while True:
            rounds += 1
            if rounds > max_rounds:
                answer.status = STATUS_ROUND_LIMIT
                answer.text = answer.text or NO_ANSWER_TEXT
                break
            limit_reached = len(answer.tool_calls) >= self.max_tool_calls
            response = await self._request(messages, tools, no_tools=limit_reached, round_=rounds)
            usage = getattr(response, "usage", None)
            answer.input_tokens += getattr(usage, "input_tokens", 0) or 0
            answer.output_tokens += getattr(usage, "output_tokens", 0) or 0
            blocks = list(response.content)
            messages.append({"role": "assistant", "content": [_block_param(b) for b in blocks]})
            text = "".join(b.text for b in blocks if b.type == "text").strip()
            requests = [b for b in blocks if b.type == "tool_use"]

            if requests:
                if limit_reached:
                    answer.status = STATUS_TOOL_LIMIT
                    answer.text = text or NO_ANSWER_TEXT
                    break
                results = [await self._run_tool(use, known, answer) for use in requests]
                messages.append({"role": "user", "content": results})
                continue

            answer.text = text
            if not text:
                answer.status = STATUS_EMPTY
                break
            answer.citations = find_citations(text)
            answer.citation_problems = self._citation_problems(answer)
            if answer.citation_problems and answer.reminders < self.max_reminders:
                answer.reminders += 1
                messages.append({"role": "user", "content": CITATION_REMINDER})
                continue
            break
        logger.info(
            "agent_answered status=%s tool_calls=%d rejected=%d cited=%s reminders=%d "
            "input_tokens=%d output_tokens=%d",
            answer.status,
            len(answer.tool_calls),
            answer.rejected_calls,
            answer.cited,
            answer.reminders,
            answer.input_tokens,
            answer.output_tokens,
        )
        return answer

    async def _request(
        self, messages: list[dict[str, Any]], tools: list[ToolSpec], *, no_tools: bool, round_: int
    ) -> Any:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": self.system_prompt,
            "messages": list(messages),
            "tools": [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools
            ],
            "thinking": {"type": "disabled"},
        }
        if self.temperature is not None:
            # The anthropic SDK has no temperature argument; the endpoint reads it from the body.
            request["extra_body"] = {"temperature": self.temperature}
        if no_tools:
            request["tool_choice"] = {"type": "none"}
        logger.info("agent_llm_request round=%d no_tools=%s", round_, no_tools)
        try:
            return await self.llm.messages.create(**request)
        except Exception as exc:
            raise AgentError(f"The LLM request failed: {exc}") from exc

    async def _run_tool(self, use: Any, known: set[str], answer: AgentAnswer) -> dict[str, Any]:
        """Run one requested tool (or refuse it) and return the ``tool_result`` block."""
        arguments = use.input if isinstance(use.input, dict) else {}
        output: ToolOutput | None = None
        if use.name not in known:
            answer.rejected_calls += 1
            output = ToolOutput(
                _error_text(
                    "unknown_tool",
                    f"There is no tool named {use.name!r}. Available tools: {sorted(known)}.",
                ),
                True,
            )
        elif len(answer.tool_calls) >= self.max_tool_calls:
            answer.rejected_calls += 1
            output = ToolOutput(
                _error_text(
                    "tool_limit",
                    f"The limit of {self.max_tool_calls} tool calls per question is reached; "
                    "this call was not run. Answer with the data you already have.",
                ),
                True,
            )
        if output is None:
            try:
                output = await self.backend.call_tool(use.name, arguments)
            except Exception as exc:
                logger.warning("agent_tool_failed tool=%s reason=%s", use.name, exc)
                output = ToolOutput(
                    _error_text("tool_failed", f"The tool call failed: {exc}"), True
                )
            answer.tool_calls.append(ToolCall(use.name, arguments, output.text, output.is_error))
        logger.info("agent_tool_result tool=%s is_error=%s", use.name, output.is_error)
        return {
            "type": "tool_result",
            "tool_use_id": use.id,
            "content": output.text,
            "is_error": output.is_error,
        }

    @staticmethod
    def _citation_problems(answer: AgentAnswer) -> list[str]:
        called = set(answer.tools_used)
        problems = []
        if answer.tool_calls and not answer.citations:
            problems.append("the answer uses tool results but has no (source: ...) citation")
        for citation in answer.citations:
            if citation.tool not in called:
                problems.append(f"cites {citation.tool!r}, which was not called")
        return problems
