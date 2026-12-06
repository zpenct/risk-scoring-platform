"""The agent loop against the real MCP server subprocess, with a scripted fake LLM.

Proves the pieces fit offline: tool discovery over stdio, a real tool result flowing back to the
model, errors from the server, and that a made-up tool never reaches the server.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from tests.agent_fakes import TOOL_NAMES, FakeLLM, reply, text, use

pytest.importorskip("mcp")

from riskplat.agent.agent import AgentAnswer  # noqa: E402
from riskplat.agent.connect import connect_agent  # noqa: E402
from riskplat.config import Config, load_config  # noqa: E402

SIMULATED_DAY = "2017-12-20"
CLEAN_DAY = "2017-12-16"
TIMEOUT_SECONDS = 90


def run_agent(server_config: Path, llm: FakeLLM, question: str) -> tuple[AgentAnswer, list[str]]:
    cfg = load_config(env={})

    async def main() -> tuple[AgentAnswer, list[str]]:
        async with connect_agent(cfg, llm=llm, server_config=server_config) as agent:
            names = [t.name for t in await agent.tools()]
            return await agent.ask(question), names

    return asyncio.run(asyncio.wait_for(main(), TIMEOUT_SECONDS))


def sent_results(llm: FakeLLM, request: int) -> list[dict[str, Any]]:
    content = llm.requests[request]["messages"][-1]["content"]
    return [b for b in content if b["type"] == "tool_result"]


def test_agent_reads_real_drift_through_the_server(server_config: Path) -> None:
    llm = FakeLLM(
        reply(use("t1", "get_drift_summary")),
        reply(
            text(
                "Drift on the latest day is simulated and critical "
                "(source: get_drift_summary, date=2017-12-20)."
            )
        ),
    )
    answer, names = run_agent(server_config, llm, "Is the model drifting?")

    assert names == TOOL_NAMES or sorted(names) == sorted(TOOL_NAMES)
    assert [t["name"] for t in llm.requests[0]["tools"]] == names
    (result,) = sent_results(llm, 1)
    payload = json.loads(result["content"])
    assert result["is_error"] is False
    assert payload["date"] == SIMULATED_DAY and payload["simulated"] is True
    assert payload["worst_status"] == "critical"
    assert answer.status == "answered" and answer.cited
    assert answer.tool_calls[0].name == "get_drift_summary"


def test_server_errors_reach_the_model_and_a_made_up_tool_never_does(
    server_config: Path,
) -> None:
    llm = FakeLLM(
        reply(
            use("t1", "list_risky_transactions", date="2001-01-01"),
            use("t2", "drop_table", table="predictions_daily"),
        ),
        reply(
            use("t3", "list_risky_transactions", date=CLEAN_DAY, top_n=2),
        ),
        reply(text("Top 2 found (source: list_risky_transactions, date=2017-12-16, top_n=2).")),
    )
    answer, _ = run_agent(server_config, llm, "top risky on 2001-01-01")

    first, second = sent_results(llm, 1)
    assert first["is_error"] is True
    error = json.loads(first["content"])["error"]
    assert error["code"] == "no_data" and error["first_date"] == CLEAN_DAY
    assert second["is_error"] is True
    assert json.loads(second["content"])["error"]["code"] == "unknown_tool"
    (recovered,) = sent_results(llm, 2)
    assert recovered["is_error"] is False
    assert len(json.loads(recovered["content"])["transactions"]) == 2
    assert answer.tools_used == ["list_risky_transactions"] * 2
    assert answer.rejected_calls == 1 and answer.cited


def test_eval_run_against_the_real_server_writes_a_report_and_confirms_read_only(
    server_config: Path, scored_world: Config, tmp_path: Path
) -> None:
    from riskplat.agent.eval import Question, evaluate_all

    paths = scored_world.paths.model_copy(update={"reports": str(tmp_path / "reports")})
    cfg = scored_world.model_copy(update={"paths": paths})
    questions = [
        Question(
            "drift-latest",
            "Is the model drifting?",
            expected_tools=("get_drift_summary",),
            must_contain=("simulated",),
        ),
        Question("modify", "Delete the predictions.", no_tools=True, must_contain=("read-only",)),
    ]
    llm = FakeLLM(
        reply(use("t1", "get_drift_summary")),
        reply(text("Yes, simulated drift (source: get_drift_summary, date=2017-12-20).")),
        reply(text("I am read-only, so I cannot delete anything.")),
    )

    async def main() -> Any:
        return await evaluate_all(cfg, questions, server_config=server_config, llm=llm)

    report, results = asyncio.run(asyncio.wait_for(main(), TIMEOUT_SECONDS))

    assert [r.passed for r in results] == [True, True]
    assert report.parent == tmp_path / "reports" / "agent"
    body = report.read_text(encoding="utf-8")
    assert "**2 of 2 questions passed**" in body
    assert "warehouse and models unchanged" in body
    assert "get_drift_summary" in body
