"""The MCP server as a real subprocess, spoken to over stdio with the official SDK client.

No LLM and no API key: this only proves the protocol side (tool discovery, calls, errors, clean
shutdown). The data is the scored ``small_world`` of ``tests/conftest.py``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.conftest import SmallWorld

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

from riskplat.config import DEFAULT_CONFIG_PATH, ENV_VARS, Config  # noqa: E402
from riskplat.serving.schemas import payload_from_row  # noqa: E402

SERVER_MODULE = "riskplat.mcp_server.server"
EXPECTED_TOOLS = {
    "score_transaction",
    "get_model_metrics",
    "get_drift_summary",
    "list_risky_transactions",
}
CLEAN_DAY = "2017-12-16"
SIMULATED_DAY = "2017-12-20"
TIMEOUT_SECONDS = 60


@pytest.fixture(scope="module")
def server_config(
    scored_world: Config, small_world: SmallWorld, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A config file (in its own folder tree) whose paths point at the scored small world."""
    root = tmp_path_factory.mktemp("mcp_server_config")
    settings = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    settings["data_source"] = "synthetic"
    settings["splits"] = small_world.cfg.splits.model_dump()
    settings["paths"] = {
        "data_raw": str(scored_world.raw_dir),
        "data_synthetic": str(scored_world.synthetic_dir),
        "data_processed": str(scored_world.processed_dir),
        "warehouse_file": str(scored_world.warehouse_path),
        "models": str(scored_world.models_dir),
        "reports": str(scored_world.reports_dir),
    }
    path = root / "config" / "default.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


def server_command(config: Path) -> list[str]:
    return [sys.executable, "-m", SERVER_MODULE, "--config", str(config)]


def clean_environment() -> dict[str, str]:
    """This process's environment without the settings that would override the test config."""
    return {k: v for k, v in os.environ.items() if k not in ENV_VARS}


def params(config: Path) -> StdioServerParameters:
    command = server_command(config)
    return StdioServerParameters(command=command[0], args=command[1:], env=clean_environment())


def run_client(config: Path, session: Any) -> Any:
    """Run ``session(client)`` (a coroutine function) against a fresh server subprocess."""

    async def main() -> Any:
        async with Client(params(config)) as client:
            return await session(client)

    return asyncio.run(asyncio.wait_for(main(), TIMEOUT_SECONDS))


def fingerprint(*files: Path) -> dict[str, str]:
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def test_server_lists_exactly_four_tools_with_schemas(server_config: Path) -> None:
    async def session(client: Client) -> Any:
        return (await client.list_tools()).tools

    tools = run_client(server_config, session)
    assert {t.name for t in tools} == EXPECTED_TOOLS
    assert len(tools) == 4
    by_name = {t.name: t for t in tools}
    for tool in tools:
        assert tool.description
        assert tool.input_schema["type"] == "object"
        assert tool.annotations is not None and tool.annotations.read_only_hint is True
    assert by_name["list_risky_transactions"].input_schema["required"] == ["date"]
    assert by_name["score_transaction"].input_schema["required"] == ["transaction"]
    transaction = by_name["score_transaction"].input_schema["properties"]["transaction"]
    assert {"transaction_id", "transaction_amt", "card1", "c14"} <= set(transaction["properties"])
    assert "transaction_amt" in transaction["required"]


def test_every_tool_answers_with_the_expected_shape(
    server_config: Path, small_world: SmallWorld
) -> None:
    payload = payload_from_row(small_world.raw.iloc[11])

    async def session(client: Client) -> dict[str, Any]:
        calls = {
            "score": ("score_transaction", {"transaction": payload}),
            "metrics": ("get_model_metrics", {}),
            "metrics_v2": ("get_model_metrics", {"version": "v2"}),
            "drift_latest": ("get_drift_summary", {}),
            "drift_clean": ("get_drift_summary", {"date": CLEAN_DAY}),
            "risky": ("list_risky_transactions", {"date": CLEAN_DAY, "top_n": 3}),
        }
        return {key: await client.call_tool(name, args) for key, (name, args) in calls.items()}

    results = run_client(server_config, session)
    for result in results.values():
        assert result.is_error is False
        # the text content is the same JSON as the structured content
        assert json.loads(result.content[0].text) == result.structured_content

    score = results["score"].structured_content
    assert score["transaction_id"] == payload["transaction_id"]
    assert 0.0 <= score["score"] <= 1.0
    assert score["decision"] in {"allow", "block"}
    assert score["model_version"] == "v1"
    assert score["history_used"] is False

    metrics = results["metrics"].structured_content
    assert metrics["version"] == "v1" and metrics["is_current"] is True
    assert set(metrics["metrics"]) == {"train", "val", "test"}
    assert {"pr_auc", "expected_cost"} <= set(metrics["metrics"]["test"])
    assert results["metrics_v2"].structured_content["version"] == "v2"

    latest = results["drift_latest"].structured_content
    assert latest["date"] == SIMULATED_DAY and latest["simulated"] is True
    assert sum(latest["counts"].values()) == len(latest["features"]) == 8
    assert {"feature", "psi", "status"} == set(latest["features"][0])
    clean = results["drift_clean"].structured_content
    assert clean["simulated"] is False and clean["date"] == CLEAN_DAY

    risky = results["risky"].structured_content
    assert len(risky["transactions"]) == 3
    assert {"transaction_id", "score", "decision", "model_version", "threshold"} == set(
        risky["transactions"][0]
    )


def test_errors_are_structured_results_not_crashes(server_config: Path) -> None:
    async def session(client: Client) -> dict[str, Any]:
        return {
            "date": await client.call_tool("list_risky_transactions", {"date": "not-a-date"}),
            "unknown_day": await client.call_tool("get_drift_summary", {"date": "2001-01-01"}),
            "top_n": await client.call_tool(
                "list_risky_transactions", {"date": CLEAN_DAY, "top_n": 0}
            ),
            "model": await client.call_tool("get_model_metrics", {"version": "v99"}),
            "transaction": await client.call_tool(
                "score_transaction", {"transaction": {"transaction_id": 1}}
            ),
            # the server still answers after all the errors above
            "after": await client.call_tool("get_model_metrics", {}),
        }

    results = run_client(server_config, session)
    expected = {
        "date": "invalid_date",
        "unknown_day": "no_data",
        "top_n": "invalid_top_n",
        "model": "unknown_model",
        "transaction": "invalid_transaction",
    }
    for key, code in expected.items():
        assert results[key].is_error is True, key
        assert results[key].structured_content["error"]["code"] == code, key
        assert "Traceback" not in results[key].content[0].text
    assert results["after"].is_error is False


def test_calling_every_tool_leaves_the_warehouse_and_models_unchanged(
    server_config: Path, scored_world: Config, small_world: SmallWorld
) -> None:
    files = [
        scored_world.warehouse_path,
        *sorted(p for p in scored_world.models_dir.rglob("*") if p.is_file()),
    ]
    before = fingerprint(*files)
    payload = payload_from_row(small_world.raw.iloc[5])

    async def session(client: Client) -> None:
        await client.call_tool("score_transaction", {"transaction": payload})
        await client.call_tool("get_model_metrics", {})
        await client.call_tool("get_drift_summary", {})
        await client.call_tool("list_risky_transactions", {"date": CLEAN_DAY, "top_n": 100})

    run_client(server_config, session)
    assert fingerprint(*files) == before


def test_server_exits_cleanly_when_the_client_closes_stdin(server_config: Path) -> None:
    """Raw JSON-RPC over pipes: stdout carries only protocol messages, exit code is 0."""
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "stdio-test", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    process = subprocess.run(
        server_command(server_config),
        input="\n".join(json.dumps(m) for m in messages) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=clean_environment(),
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    replies = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    assert [r["id"] for r in replies] == [1, 2]
    assert {t["name"] for t in replies[1]["result"]["tools"]} == EXPECTED_TOOLS
    assert "Traceback" not in process.stderr


def test_server_with_a_broken_config_fails_with_a_message(tmp_path: Path) -> None:
    bad = tmp_path / "config" / "default.yaml"
    bad.parent.mkdir()
    bad.write_text("data_source: nonsense\n", encoding="utf-8")
    process = subprocess.run(
        server_command(bad),
        input="",
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=clean_environment(),
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert process.returncode == 1
    assert "mcp_server_config_error" in process.stderr
    assert process.stdout == ""
