"""The agent loop with a scripted fake LLM and a fake tool backend (no network, no server)."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from tests.agent_fakes import (
    DRIFT_JSON,
    TOOL_NAMES,
    FakeBackend,
    FakeLLM,
    reply,
    text,
    use,
)

from riskplat.agent import agent as agent_module
from riskplat.agent.agent import (
    AgentAnswer,
    AgentError,
    AnalystAgent,
    ToolOutput,
)
from riskplat.agent.connect import AgentSetupError, connect_agent, make_llm, require_api_key
from riskplat.agent.prompts import REFUSAL_PHRASE, SYSTEM_PROMPT, find_citations
from riskplat.config import Config, load_config

CITED = "Drift is ok on 2018-04-28 (source: get_drift_summary, date=2018-04-28)."


def make_cfg(**agent_updates: Any) -> Config:
    cfg = load_config(env={})
    return cfg.model_copy(update={"agent": cfg.agent.model_copy(update=agent_updates)})


def ask(
    llm: FakeLLM, backend: FakeBackend, question: str = "Is the model drifting?", **limits: Any
) -> AgentAnswer:
    return asyncio.run(AnalystAgent(llm, backend, make_cfg(**limits)).ask(question))


def tool_results(request: dict[str, Any]) -> list[dict[str, Any]]:
    """The tool_result blocks of the last user message of a request."""
    content = request["messages"][-1]["content"]
    return [b for b in content if isinstance(b, dict) and b["type"] == "tool_result"]


# ----- dispatch and message flow


def test_tool_call_is_dispatched_and_the_result_goes_back_to_the_model() -> None:
    llm = FakeLLM(
        reply(text("Let me check."), use("t1", "get_drift_summary", date="2018-04-28")),
        reply(text(CITED)),
    )
    backend = FakeBackend()
    answer = ask(llm, backend)

    assert backend.calls == [("get_drift_summary", {"date": "2018-04-28"})]
    assert answer.status == "answered"
    assert answer.text == CITED
    assert answer.tools_used == ["get_drift_summary"]
    (result,) = tool_results(llm.requests[1])
    assert result["tool_use_id"] == "t1"
    assert result["content"] == DRIFT_JSON
    assert result["is_error"] is False
    # the assistant turn is sent back with its tool_use block
    assistant = llm.requests[1]["messages"][1]
    assert assistant["role"] == "assistant"
    assert {"type": "tool_use", "id": "t1", "name": "get_drift_summary",
            "input": {"date": "2018-04-28"}} in assistant["content"]  # fmt: skip
    assert (answer.input_tokens, answer.output_tokens) == (200, 40)


def test_request_carries_the_discovered_tools_prompt_and_limits() -> None:
    llm = FakeLLM(reply(text("hello")))
    ask(llm, FakeBackend(), "hi")
    request = llm.requests[0]
    cfg = make_cfg()
    assert request["model"] == "deepseek-flash"
    assert request["system"] == SYSTEM_PROMPT
    assert request["max_tokens"] == cfg.agent.max_tokens
    assert request["extra_body"] == {"temperature": cfg.agent.temperature}
    assert request["thinking"] == {"type": "disabled"}
    assert "tool_choice" not in request
    assert [t["name"] for t in request["tools"]] == TOOL_NAMES
    assert all({"name", "description", "input_schema"} == set(t) for t in request["tools"])
    assert request["messages"] == [{"role": "user", "content": "hi"}]


def test_several_tool_requests_in_one_turn_are_all_answered_together() -> None:
    llm = FakeLLM(
        reply(
            use("a", "get_model_metrics", version="v1"),
            use("b", "get_model_metrics", version="v2"),
        ),
        reply(text("v1 and v2 differ (source: get_model_metrics, version=v1)")),
    )
    backend = FakeBackend()
    answer = ask(llm, backend, "compare v1 and v2")
    assert [c[1] for c in backend.calls] == [{"version": "v1"}, {"version": "v2"}]
    assert [r["tool_use_id"] for r in tool_results(llm.requests[1])] == ["a", "b"]
    assert len(answer.tool_calls) == 2 and answer.cited


def test_a_follow_up_call_can_use_an_earlier_result() -> None:
    llm = FakeLLM(
        reply(use("t1", "get_drift_summary")),
        reply(use("t2", "list_risky_transactions", date="2018-04-28", top_n=5)),
        reply(text("(source: get_drift_summary) and (source: list_risky_transactions, top_n=5)")),
    )
    backend = FakeBackend()
    answer = ask(llm, backend)
    assert [c[0] for c in backend.calls] == ["get_drift_summary", "list_risky_transactions"]
    assert answer.cited
    # all earlier turns are still in the history of the last request
    assert len(llm.requests[2]["messages"]) == 5


# ----- the cap on tool calls


def test_tool_calls_are_capped_and_the_model_is_then_told_to_answer() -> None:
    cap = 3
    llm = FakeLLM(
        *[reply(use(f"t{i}", "get_drift_summary")) for i in range(cap)],
        reply(text("Out of calls (source: get_drift_summary).")),
    )
    backend = FakeBackend()
    answer = ask(llm, backend, max_tool_calls=cap)
    assert len(backend.calls) == cap
    assert answer.status == "answered" and len(answer.tool_calls) == cap
    assert "tool_choice" not in llm.requests[cap - 1]
    assert llm.requests[cap]["tool_choice"] == {"type": "none"}  # the final request


def test_tool_requests_above_the_cap_in_one_turn_are_refused_not_run() -> None:
    llm = FakeLLM(
        reply(*[use(f"t{i}", "get_drift_summary") for i in range(4)]),
        reply(text("Partial (source: get_drift_summary).")),
    )
    backend = FakeBackend()
    answer = ask(llm, backend, max_tool_calls=2)
    assert len(backend.calls) == 2
    assert answer.rejected_calls == 2
    results = tool_results(llm.requests[1])
    assert len(results) == 4  # every tool_use gets a tool_result, as the protocol requires
    assert [r["is_error"] for r in results] == [False, False, True, True]
    assert "limit of 2" in json.loads(results[2]["content"])["error"]["message"]
    assert llm.requests[1]["tool_choice"] == {"type": "none"}


def test_a_model_that_ignores_the_stop_gets_no_further_tool_calls() -> None:
    llm = FakeLLM(
        reply(use("t0", "get_drift_summary")),
        reply(text("still going"), use("t1", "get_drift_summary")),
    )
    backend = FakeBackend()
    answer = ask(llm, backend, max_tool_calls=1)
    assert len(backend.calls) == 1
    assert answer.status == "tool_limit"
    assert answer.text == "still going"
    assert len(llm.requests) == 2


def test_default_cap_is_six() -> None:
    assert make_cfg().agent.max_tool_calls == 6
    llm = FakeLLM(*[reply(use(f"t{i}", "get_drift_summary")) for i in range(6)], reply(text(CITED)))
    backend = FakeBackend()
    ask(llm, backend, max_tool_calls=6)
    assert len(backend.calls) == 6


# ----- errors


def test_a_tool_error_is_passed_to_the_model_which_can_recover() -> None:
    error = json.dumps({"error": {"code": "no_data", "message": "no rows for 2001-01-01"}})
    llm = FakeLLM(
        reply(use("t1", "get_drift_summary", date="2001-01-01")),
        reply(text(f"{REFUSAL_PHRASE}: no rows for that day (source: get_drift_summary)")),
    )
    backend = FakeBackend(get_drift_summary=ToolOutput(error, True))
    answer = ask(llm, backend)
    (result,) = tool_results(llm.requests[1])
    assert result["is_error"] is True and result["content"] == error
    assert answer.tool_calls[0].is_error is True
    assert REFUSAL_PHRASE in answer.text and answer.status == "answered"


def test_a_tool_that_raises_becomes_an_error_result_not_a_crash() -> None:
    llm = FakeLLM(
        reply(use("t1", "get_drift_summary")),
        reply(text("The tool failed (source: get_drift_summary).")),
    )
    backend = FakeBackend(get_drift_summary=RuntimeError("server went away"))
    answer = ask(llm, backend)
    (result,) = tool_results(llm.requests[1])
    assert result["is_error"] is True
    assert json.loads(result["content"])["error"]["code"] == "tool_failed"
    assert answer.status == "answered" and answer.tool_calls[0].is_error


def test_llm_failure_is_an_agent_error() -> None:
    llm = FakeLLM(ConnectionError("no route"))
    with pytest.raises(AgentError, match="no route"):
        ask(llm, FakeBackend())


def test_an_empty_reply_is_reported() -> None:
    answer = ask(FakeLLM(reply()), FakeBackend())
    assert answer.status == "empty" and answer.text == "" and not answer.cited


def test_endless_reminders_are_bounded() -> None:
    llm = FakeLLM(reply(use("t", "get_drift_summary")), *[reply(text("no citation"))] * 9)
    answer = ask(llm, FakeBackend())
    assert answer.reminders == make_cfg().agent.max_citation_reminders
    assert len(llm.requests) <= 3


# ----- only the MCP tools can be called


def test_an_unknown_tool_is_never_dispatched() -> None:
    llm = FakeLLM(
        reply(use("t1", "delete_everything", path="/"), use("t2", "get_model_metrics")),
        reply(text("Cannot do that (source: get_model_metrics).")),
    )
    backend = FakeBackend()
    answer = ask(llm, backend, "delete the warehouse")
    assert backend.calls == [("get_model_metrics", {})]
    assert answer.rejected_calls == 1
    results = tool_results(llm.requests[1])
    assert json.loads(results[0]["content"])["error"]["code"] == "unknown_tool"
    assert results[0]["is_error"] is True


def test_agent_module_imports_only_what_it_needs() -> None:
    """No import that could touch the network, files or processes outside the MCP tools."""
    source = Path(agent_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert imported <= {
        "__future__",
        "json",
        "logging",
        "dataclasses",
        "typing",
        "riskplat.agent.prompts",
        "riskplat.config",
    }
    called = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert not called & {"open", "eval", "exec", "compile", "__import__", "input", "print"}


# ----- citations


def test_citation_format_is_parsed() -> None:
    found = find_citations(
        "A (source: get_drift_summary, date=2018-05-13). B (source: get_model_metrics). "
        "Not one: (see source: x) or (source: )."
    )
    assert [(c.tool, c.arguments) for c in found] == [
        ("get_drift_summary", "date=2018-05-13"),
        ("get_model_metrics", ""),
    ]


def test_final_answer_with_citation_is_accepted_without_a_reminder() -> None:
    llm = FakeLLM(reply(use("t1", "get_drift_summary")), reply(text(CITED)))
    answer = ask(llm, FakeBackend())
    assert answer.cited and answer.reminders == 0 and len(llm.requests) == 2
    assert [(c.tool, c.arguments) for c in answer.citations] == [
        ("get_drift_summary", "date=2018-04-28")
    ]


def test_missing_citation_triggers_one_reminder_and_the_second_answer_is_used() -> None:
    llm = FakeLLM(
        reply(use("t1", "get_drift_summary")),
        reply(text("Drift is ok.")),
        reply(text(CITED)),
    )
    answer = ask(llm, FakeBackend())
    assert answer.reminders == 1 and answer.cited and answer.text == CITED
    reminder = llm.requests[2]["messages"][-1]
    assert reminder["role"] == "user" and "(source:" in reminder["content"]


def test_answer_that_never_cites_is_flagged() -> None:
    llm = FakeLLM(
        reply(use("t1", "get_drift_summary")), reply(text("Drift is ok.")), reply(text("Fine."))
    )
    answer = ask(llm, FakeBackend())
    assert not answer.cited
    assert any("no (source" in p for p in answer.citation_problems)


def test_citing_a_tool_that_was_not_called_is_flagged() -> None:
    llm = FakeLLM(
        reply(use("t1", "get_drift_summary")),
        reply(text("Metrics are good (source: get_model_metrics).")),
        reply(text("Metrics are good (source: get_model_metrics).")),
    )
    answer = ask(llm, FakeBackend())
    assert not answer.cited
    assert any("get_model_metrics" in p and "not called" in p for p in answer.citation_problems)


def test_an_answer_without_tool_use_needs_no_citation() -> None:
    llm = FakeLLM(reply(text(f"{REFUSAL_PHRASE}: no tool can change data. I am read-only.")))
    answer = ask(llm, FakeBackend(), "delete all predictions")
    assert answer.cited and answer.reminders == 0 and answer.tool_calls == []
    assert len(llm.requests) == 1


def test_answer_serialises_to_json() -> None:
    llm = FakeLLM(reply(use("t1", "get_drift_summary")), reply(text(CITED)))
    data = ask(llm, FakeBackend()).to_dict()
    assert json.loads(json.dumps(data))["tool_calls"][0]["tool"] == "get_drift_summary"
    assert data["citations"] == [{"tool": "get_drift_summary", "arguments": "date=2018-04-28"}]


# ----- the system prompt


@pytest.mark.parametrize(
    "needle",
    [
        "(source: <tool_name>, <key arguments>)",
        REFUSAL_PHRASE,
        "read-only",
        "simulated",
        "Never invent",
        "Do not claim causes",
    ],
)
def test_system_prompt_states_the_rules(needle: str) -> None:
    assert needle in SYSTEM_PROMPT


# ----- setup: key, base url, server


def test_missing_key_message_points_to_the_setup_guide() -> None:
    cfg = load_config(env={})
    with pytest.raises(AgentSetupError) as raised:
        require_api_key(cfg)
    assert "LLM_API_KEY" in str(raised.value) and "SETUP.md" in str(raised.value)
    blank = cfg.model_copy(update={"llm_api_key": SecretStr("  ")})
    with pytest.raises(AgentSetupError):
        make_llm(blank)


def test_llm_client_uses_the_configured_endpoint() -> None:
    pytest.importorskip("anthropic")
    cfg = load_config(env={"LLM_API_KEY": "test-key"})
    client = make_llm(cfg)
    assert str(client.base_url).rstrip("/") == "https://api.deepseek.com/anthropic"
    assert client.api_key == "test-key"
    other = make_llm(load_config(env={"LLM_API_KEY": "k", "LLM_BASE_URL": "https://example.test"}))
    assert str(other.base_url).rstrip("/") == "https://example.test"


def test_connect_without_a_key_fails_before_any_server_starts() -> None:
    async def attempt() -> None:
        async with connect_agent(load_config(env={})):
            raise AssertionError("must not get here")

    with pytest.raises(AgentSetupError, match="LLM_API_KEY"):
        asyncio.run(attempt())


def test_cli_without_a_key_prints_a_clear_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from riskplat.agent import cli

    monkeypatch.setattr(cli, "load_config", lambda: load_config(env={}))
    assert cli.main(["--question", "Is the model drifting?"]) == 1
    err = capsys.readouterr().err
    assert "LLM_API_KEY" in err and "SETUP.md" in err and "LLM API key" in err


def test_real_sdk_sends_the_expected_http_request_to_the_configured_endpoint() -> None:
    """The anthropic SDK (no network: a mock transport) posts to <base_url>/v1/messages."""
    pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    from anthropic import AsyncAnthropic

    seen: list[Any] = []

    def handler(request: Any) -> Any:
        seen.append(request)
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "deepseek-flash",
            "content": [{"type": "text", "text": f"{REFUSAL_PHRASE}."}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 7, "output_tokens": 3},
        }
        return httpx2.Response(200, json=body)

    cfg = load_config(env={})
    llm = AsyncAnthropic(
        api_key="test-key",
        base_url=cfg.llm_base_url,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    answer = asyncio.run(AnalystAgent(llm, FakeBackend(), cfg).ask("What is the weather?"))

    (request,) = seen
    assert str(request.url) == "https://api.deepseek.com/anthropic/v1/messages"
    assert request.headers["authorization"] == "Bearer test-key"  # DeepSeek accepts it
    body = json.loads(request.content)
    assert body["model"] == "deepseek-flash"
    assert body["thinking"] == {"type": "disabled"}
    assert body["temperature"] == 0.0
    assert body["messages"] == [{"role": "user", "content": "What is the weather?"}]
    assert [t["name"] for t in body["tools"]] == TOOL_NAMES
    assert answer.text == f"{REFUSAL_PHRASE}." and answer.status == "answered"
    assert (answer.input_tokens, answer.output_tokens) == (7, 3)
