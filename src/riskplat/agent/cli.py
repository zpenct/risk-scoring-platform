"""Interactive prompt of the analyst agent (``make agent``).

    python -m riskplat.agent [--question "Is the model drifting?"]

Console output goes through ``sys.stdout``/``sys.stderr`` (this is the program's interface);
diagnostics use ``logging``.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from riskplat.agent.agent import AgentAnswer, AgentError, AnalystAgent
from riskplat.agent.connect import AgentSetupError, connect_agent
from riskplat.config import Config, ConfigError, load_config

PROMPT = "analyst> "
EXIT_WORDS = {"exit", "quit", "q"}


def say(text: str = "") -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def show(answer: AgentAnswer) -> None:
    say()
    say(answer.text)
    say()
    used = ", ".join(call.label for call in answer.tool_calls) or "none"
    say(f"[tools: {used}]")
    say(f"[tokens: {answer.input_tokens} in, {answer.output_tokens} out]")
    if answer.status != "answered":
        say(f"[stopped: {answer.status}]")
    for problem in answer.citation_problems:
        say(f"[citation problem: {problem}]")
    say()


async def converse(agent: AnalystAgent, cfg: Config, question: str | None) -> None:
    if question:
        show(await agent.ask(question))
        return
    tools = [t.name for t in await agent.tools()]
    say(f"Analyst agent. Model {cfg.llm_model} at {cfg.llm_base_url}.")
    say(f"Read-only tools: {', '.join(tools)}.")
    say("Each question is answered on its own. Type exit to leave.")
    while True:
        try:
            line = await asyncio.to_thread(input, PROMPT)
        except EOFError:
            break
        line = line.strip()
        if not line:
            continue
        if line.lower() in EXIT_WORDS:
            break
        try:
            show(await agent.ask(line))
        except AgentError as exc:
            sys.stderr.write(f"error: {exc}\n")


async def run(cfg: Config, question: str | None) -> int:
    try:
        async with connect_agent(cfg) as agent:
            await converse(agent, cfg, question)
    except AgentSetupError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    except AgentError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the read-only analyst agent questions.")
    parser.add_argument("--question", "-q", help="ask one question and exit")
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr, level=logging.WARNING, format="%(levelname)s %(name)s %(message)s"
    )
    try:
        cfg = load_config()
    except ConfigError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    return asyncio.run(run(cfg, args.question))
