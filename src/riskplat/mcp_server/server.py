"""MCP server (stdio) exposing the four read-only analyst tools.

    python -m riskplat.mcp_server.server        (``make mcp``)

stdout carries the protocol, so logging goes to stderr. A tool failure is returned as a result
with ``isError`` set and the structured error object (see ``tools.py``) as its content.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from riskplat.config import Config, ConfigError, load_config
from riskplat.mcp_server.tools import DEFAULT_TOP_N, MAX_TOP_N, AnalystTools, is_error
from riskplat.serving.schemas import ScoreRequest

logger = logging.getLogger(__name__)

SERVER_NAME = "riskplat-analyst"
INSTRUCTIONS = (
    "Read-only tools for a fraud-risk analyst: score one transaction, read model metrics, "
    "read daily drift (PSI) and list the riskiest scored transactions of a day. "
    "No tool changes any data. Dates are YYYY-MM-DD."
)
READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)

_request_schema = ScoreRequest.model_json_schema()
# Put the field list of the API request into the tool's input schema, so a caller sees exactly
# which fields exist and which are required. The server validates with ``ScoreRequest`` itself.
TransactionArg = Annotated[
    Any,
    Field(
        description=(
            "One raw transaction with the same fields as the POST /score request body "
            "(lower-case names such as transaction_amt, product_cd, card1, c1 to c14). "
            "Optional fields may be left out or null."
        ),
        json_schema_extra={
            "type": "object",
            "properties": _request_schema["properties"],
            "required": _request_schema["required"],
            "additionalProperties": False,
        },
    ),
]


def _loose(description: str, **schema: Any) -> Any:
    """An argument typed ``Any`` for the SDK but described by ``schema`` for the caller.

    The SDK would reject a wrong JSON type with its own error text. Typing the argument loosely
    lets the tool validate it and return the structured error object instead.
    """
    return Annotated[Any, Field(description=description, json_schema_extra=schema)]


def _as_result(payload: dict[str, Any]) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, sort_keys=False))],
        structured_content=payload,
        is_error=is_error(payload),
    )


def build_server(cfg: Config | None = None, tools: AnalystTools | None = None) -> MCPServer:
    """Create the server with its four tools. ``tools`` is for tests."""
    analyst = tools if tools is not None else AnalystTools(cfg)
    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)

    @server.tool(
        name="score_transaction",
        description=(
            "Score one raw transaction with the current model and return the fraud score "
            "(0 to 1), the decision (block when score >= threshold, else allow), the model "
            "version and the threshold. Runs in-process without Redis, so the card-history "
            "features are neutral (history_used is false). Use it for what-if questions, not "
            "to look up a past transaction."
        ),
        annotations=READ_ONLY,
    )
    def score_transaction(transaction: TransactionArg) -> CallToolResult:
        return _as_result(analyst.score_transaction(transaction))

    @server.tool(
        name="get_model_metrics",
        description=(
            "Metrics (PR-AUC, expected cost, false negatives and positives, recall at 90% "
            "precision on train, val and test), the decision threshold, the cost ratio, the "
            "date ranges of the splits and the data source (synthetic or real) of a model "
            "version. Without a version it returns the current model. The error lists the "
            "available versions."
        ),
        annotations=READ_ONLY,
    )
    def get_model_metrics(
        version: _loose(
            "Model version such as 'v1' or 'v2'. Omit for the current one.",
            type=["string", "null"],
        ) = None,
    ) -> CallToolResult:
        return _as_result(analyst.get_model_metrics(version))

    @server.tool(
        name="get_drift_summary",
        description=(
            "Population Stability Index (PSI) and status (ok, warn, critical) per monitored "
            "feature and for the model score, for one scored day, plus the counts per status. "
            "PSI below 0.1 is ok, up to 0.25 is warn, above is critical. The result says when "
            "the drift is simulated (injected on purpose) rather than real. Without a date it "
            "returns the latest day available."
        ),
        annotations=READ_ONLY,
    )
    def get_drift_summary(
        date: _loose(
            "Day as YYYY-MM-DD, for example 2018-05-13. Omit for the latest.",
            type=["string", "null"],
        ) = None,
    ) -> CallToolResult:
        return _as_result(analyst.get_drift_summary(date))

    @server.tool(
        name="list_risky_transactions",
        description=(
            "The highest-scoring transactions of one scored day, from the predictions table: "
            "transaction id, score, decision, model version and threshold, plus how many "
            "transactions were scored and blocked that day. top_n is capped at "
            f"{MAX_TOP_N}. An unknown date returns the range of available dates."
        ),
        annotations=READ_ONLY,
    )
    def list_risky_transactions(
        date: _loose("Day as YYYY-MM-DD, for example 2018-05-13.", type="string"),
        top_n: _loose(
            f"How many transactions to return, 1 to {MAX_TOP_N} (larger values are capped).",
            type="integer",
            minimum=1,
        ) = DEFAULT_TOP_N,
    ) -> CallToolResult:
        return _as_result(analyst.list_risky_transactions(date, top_n))

    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the read-only analyst MCP server (stdio).")
    parser.add_argument(
        "--config",
        help="config YAML (default: config/default.yaml); paths are relative to the "
        "folder above it",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s %(message)s"
    )
    try:
        server = build_server(load_config(args.config))
    except ConfigError as exc:
        logger.error("mcp_server_config_error reason=%s", exc)
        return 1
    logger.info("mcp_server_starting name=%s transport=stdio", SERVER_NAME)
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
