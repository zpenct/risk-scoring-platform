"""Wire the agent to the real world: the LLM client and the MCP server subprocess.

* ``make_llm``: the ``anthropic`` async client. By default it talks to DeepSeek's
  Anthropic-compatible endpoint (``LLM_BASE_URL``, decision D34). Needs ``LLM_API_KEY``.
* ``connect_agent``: starts ``python -m riskplat.mcp_server.server`` as a stdio subprocess and
  yields an ``AnalystAgent`` that can use only its tools.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from riskplat.agent.agent import AnalystAgent, ToolOutput, ToolSpec
from riskplat.config import Config

logger = logging.getLogger(__name__)

SERVER_MODULE = "riskplat.mcp_server.server"
LLM_MAX_RETRIES = 2
SECRET_ENV_VARS = ("LLM_API_KEY",)  # not passed to the MCP server process
SETUP_HINT = "docs/SETUP.md (section LLM API key)"


class AgentSetupError(Exception):
    """The agent cannot start: missing key, missing package, or the server does not start."""


def require_api_key(cfg: Config) -> str:
    key = cfg.llm_api_key.get_secret_value() if cfg.llm_api_key else ""
    if not key.strip():
        raise AgentSetupError(
            "LLM_API_KEY is not set, so the agent cannot call the language model. "
            f"Create a key and put it in .env as described in {SETUP_HINT}. "
            "The MCP server and its tests do not need a key."
        )
    return key.strip()


def make_llm(cfg: Config) -> Any:
    """Async Anthropic-format client for ``cfg.llm_base_url``. Raises ``AgentSetupError``."""
    key = require_api_key(cfg)
    try:
        from anthropic import AsyncAnthropic
    except ImportError as exc:
        raise AgentSetupError(
            'The agent needs the "agent" extra: pip install -e ".[agent]"'
        ) from exc
    return AsyncAnthropic(
        api_key=key,
        base_url=cfg.llm_base_url,
        timeout=cfg.agent.timeout_seconds,
        max_retries=LLM_MAX_RETRIES,
    )


class McpToolBackend:
    """The tools of an MCP ``Client`` (already connected) for the agent loop."""

    def __init__(self, client: Any) -> None:
        self.client = client

    async def list_tools(self) -> list[ToolSpec]:
        listed = await self.client.list_tools()
        return [ToolSpec(t.name, t.description or "", dict(t.input_schema)) for t in listed.tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        result = await self.client.call_tool(name, arguments)
        text = "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")
        return ToolOutput(text=text, is_error=bool(result.is_error))


def server_environment() -> dict[str, str]:
    """Environment of the MCP server process: ours without secrets it does not need."""
    return {k: v for k, v in os.environ.items() if k not in SECRET_ENV_VARS}


@asynccontextmanager
async def connect_agent(
    cfg: Config, *, llm: Any | None = None, server_config: Path | None = None
) -> AsyncIterator[AnalystAgent]:
    """Start the MCP server and yield an agent bound to it.

    ``llm`` replaces the real client (tests). The key is checked before the server starts, so a
    missing key fails at once. ``server_config`` is passed to the server as ``--config``.
    """
    client_llm = llm if llm is not None else make_llm(cfg)
    try:
        from mcp import Client, StdioServerParameters
    except ImportError as exc:
        raise AgentSetupError(
            'The agent needs the "agent" extra: pip install -e ".[agent]"'
        ) from exc
    args = ["-m", SERVER_MODULE]
    if server_config is not None:
        args += ["--config", str(server_config)]
    params = StdioServerParameters(command=sys.executable, args=args, env=server_environment())
    logger.info("agent_server_starting module=%s", SERVER_MODULE)
    async with Client(params) as client:
        yield AnalystAgent(client_llm, McpToolBackend(client), cfg)
