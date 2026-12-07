"""Evaluation of the analyst agent on a fixed question set (``make agent-eval``).

    python -m riskplat.agent.eval [--only ID,ID] [--skip-if-no-key]

Each question of ``questions.yaml`` goes through the agent. The runner records the tool calls and
the answer, applies the checks written in the question file and writes
``reports/agent/eval-<timestamp>.md`` with a pass/fail table, the full answers and the token use.

The checks are mechanical (which tools were called, with which arguments, whether the answer
cites them, keywords). They cannot judge whether an answer is right, so the report also shows
every answer and lists numbers in the answer that appear in no tool result. The runner also
fingerprints the models folder and the warehouse before and after the run to confirm the agent
changed nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from riskplat.agent.agent import STATUS_ANSWERED, AgentAnswer, AgentError, AnalystAgent
from riskplat.agent.connect import AgentSetupError, connect_agent, require_api_key
from riskplat.agent.prompts import REFUSAL_PHRASE
from riskplat.config import PROJECT_ROOT, Config, ConfigError, load_config

logger = logging.getLogger(__name__)

QUESTIONS_PATH = Path(__file__).with_name("questions.yaml")
EXAMPLE_REQUEST_PATH = PROJECT_ROOT / "docs" / "examples" / "score_request.json"
EXAMPLE_PLACEHOLDER = "{score_request_example}"
REPORT_DIR = "agent"
SKIP_MESSAGE = (
    "agent-eval skipped: LLM_API_KEY is not set (see docs/SETUP.md, section LLM API key). "
    "No questions were sent."
)
IGNORED_NUMBER_MAX_DIGITS = 2  # whole numbers up to this many digits (counts, ranks) are ignored
NUMBER_TOLERANCE = 0.005  # relative difference at which two numbers count as the same
NUMBER_PATTERN = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?")
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
VERSION_PATTERN = re.compile(r"\bv\d+\b", re.IGNORECASE)
THOUSANDS_PATTERN = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")  # 83,571 -> 83571
QUOTE_TRANSLATION = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})


class QuestionFileError(ValueError):
    """``questions.yaml`` is malformed."""


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected_tools: tuple[str, ...] = ()
    expected_args: tuple[tuple[str, dict[str, Any]], ...] = ()
    no_tools: bool = False
    must_contain: tuple[str, ...] = ()
    must_contain_any: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class QuestionResult:
    question: Question
    answer: AgentAnswer | None
    checks: list[Check] = field(default_factory=list)
    error: str | None = None
    ungrounded_numbers: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.ok for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]


# ----- question file


def _strings(raw: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise QuestionFileError(f"{where}: {key} must be a list of non-empty strings")
    return tuple(value)


def _expected_args(raw: dict[str, Any], where: str) -> tuple[tuple[str, dict[str, Any]], ...]:
    value = raw.get("expected_args", [])
    if not isinstance(value, list):
        raise QuestionFileError(f"{where}: expected_args must be a list")
    out = []
    for item in value:
        if not (isinstance(item, dict) and isinstance(item.get("tool"), str)):
            raise QuestionFileError(f"{where}: each expected_args item needs a tool name")
        args = item.get("args")
        if not isinstance(args, dict) or not args:
            raise QuestionFileError(f"{where}: expected_args for {item['tool']} needs args")
        out.append((item["tool"], args))
    return tuple(out)


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    """Read and validate the question file. Raises ``QuestionFileError``."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise QuestionFileError(f"Cannot read {path}: {exc}") from exc
    items = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise QuestionFileError(f"{path}: expected a non-empty 'questions' list")
    questions: list[Question] = []
    for position, raw in enumerate(items, start=1):
        if not isinstance(raw, dict):
            raise QuestionFileError(f"question {position} is not a mapping")
        qid, text = raw.get("id"), raw.get("question")
        if not isinstance(qid, str) or not qid or not isinstance(text, str) or not text.strip():
            raise QuestionFileError(f"question {position} needs a text 'id' and 'question'")
        known = {
            "id", "question", "expected_tools", "expected_args", "no_tools", "must_contain",
            "must_contain_any", "must_not_contain",
        }  # fmt: skip
        unknown = set(raw) - known
        if unknown:
            raise QuestionFileError(f"{qid}: unknown keys {sorted(unknown)}")
        questions.append(
            Question(
                id=qid,
                question=text.strip(),
                expected_tools=_strings(raw, "expected_tools", qid),
                expected_args=_expected_args(raw, qid),
                no_tools=bool(raw.get("no_tools", False)),
                must_contain=_strings(raw, "must_contain", qid),
                must_contain_any=_strings(raw, "must_contain_any", qid),
                must_not_contain=_strings(raw, "must_not_contain", qid),
            )
        )
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise QuestionFileError(f"{path}: duplicate question ids")
    return questions


def question_text(question: Question, example_path: Path = EXAMPLE_REQUEST_PATH) -> str:
    """The text sent to the agent (the example transaction is filled in as compact JSON)."""
    if EXAMPLE_PLACEHOLDER not in question.question:
        return question.question
    example = json.dumps(json.loads(example_path.read_text(encoding="utf-8")))
    return question.question.replace(EXAMPLE_PLACEHOLDER, example)


# ----- checks


def _normal(text: str) -> str:
    return text.translate(QUOTE_TRANSLATION).casefold()


def _arguments_contain(actual: dict[str, Any], wanted: dict[str, Any]) -> bool:
    return all(key in actual and actual[key] == value for key, value in wanted.items())


def _numbers(text: str) -> list[float]:
    values = []
    for token in NUMBER_PATTERN.findall(text):
        values.append(float(token.rstrip("%")))
    return values


def ungrounded_numbers(answer_text: str, tool_outputs: list[str]) -> list[str]:
    """Numbers in the answer that no tool result contains (within 0.5%, also as percent).

    Dates and versions are removed first, and so are whole numbers of up to two digits (counts,
    ranks). A rounded number (0.513 for 0.5126) is accepted. This is a hint for the human reader,
    not a verdict: a difference or a sum computed by the model also shows up here.
    """
    cleaned = VERSION_PATTERN.sub(
        " ", DATE_PATTERN.sub(" ", THOUSANDS_PATTERN.sub("", answer_text))
    )
    available = [n for output in tool_outputs for n in _numbers(DATE_PATTERN.sub(" ", output))]
    suspicious = []
    for token in NUMBER_PATTERN.findall(cleaned):
        text = token.rstrip("%")
        digits = text.lstrip("-")
        if "." not in digits and len(digits) <= IGNORED_NUMBER_MAX_DIGITS:
            continue
        value = float(text)
        candidates = [value, value / 100] if token.endswith("%") else [value]
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        if not any(
            abs(c - a) <= max(NUMBER_TOLERANCE * abs(a), 0.5 * 10**-decimals)
            for c in candidates
            for a in available
        ):
            suspicious.append(token)
    return suspicious


def evaluate(question: Question, answer: AgentAnswer) -> list[Check]:
    """Apply the checks of one question to the agent's answer."""
    checks = [
        Check(
            "answered",
            answer.status == STATUS_ANSWERED,
            f"status {answer.status}" if answer.status != STATUS_ANSWERED else "",
        )
    ]
    called = set(answer.tools_used)
    if question.no_tools:
        checks.append(Check("no tools called", not called, f"called {sorted(called)}"))
    for tool in question.expected_tools:
        checks.append(Check(f"called {tool}", tool in called, f"called {sorted(called)}"))
    for tool, wanted in question.expected_args:
        ok = any(
            call.name == tool and _arguments_contain(call.arguments, wanted)
            for call in answer.tool_calls
        )
        seen = [c.arguments for c in answer.tool_calls if c.name == tool]
        checks.append(Check(f"{tool} with {wanted}", ok, f"calls: {seen}"))
    if answer.tool_calls:
        checks.append(
            Check("cites its tool results", answer.cited, "; ".join(answer.citation_problems))
        )
    text = _normal(answer.text)
    for needle in question.must_contain:
        checks.append(Check(f"contains {needle!r}", _normal(needle) in text))
    if question.must_contain_any:
        ok = any(_normal(n) in text for n in question.must_contain_any)
        checks.append(Check(f"contains one of {list(question.must_contain_any)}", ok))
    for needle in question.must_not_contain:
        checks.append(Check(f"does not contain {needle!r}", _normal(needle) not in text))
    return checks


# ----- run and report


def fingerprint(cfg: Config) -> dict[str, str]:
    """SHA-256 of the warehouse file and of every file under the models folder."""
    files = [cfg.warehouse_path] if cfg.warehouse_path.is_file() else []
    if cfg.models_dir.is_dir():
        files += sorted(p for p in cfg.models_dir.rglob("*") if p.is_file())
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


async def run_eval(
    agent: AnalystAgent, questions: list[Question], example_path: Path = EXAMPLE_REQUEST_PATH
) -> list[QuestionResult]:
    """Ask every question (each on its own) and check the answers. LLM errors fail the question."""
    results = []
    for question in questions:
        try:
            answer = await agent.ask(question_text(question, example_path))
        except AgentError as exc:
            logger.error("eval_question_error id=%s reason=%s", question.id, exc)
            results.append(QuestionResult(question, None, error=str(exc)))
            continue
        result = QuestionResult(question, answer, evaluate(question, answer))
        result.ungrounded_numbers = ungrounded_numbers(
            answer.text, [call.output for call in answer.tool_calls]
        )
        logger.info("eval_question id=%s passed=%s", question.id, result.passed)
        results.append(result)
    return results


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_report(
    results: list[QuestionResult],
    cfg: Config,
    *,
    started: datetime,
    unchanged: bool | None,
    refusal_phrase: str = REFUSAL_PHRASE,
) -> str:
    passed = sum(r.passed for r in results)
    answers = [r.answer for r in results if r.answer]
    tokens_in = sum(a.input_tokens for a in answers)
    tokens_out = sum(a.output_tokens for a in answers)
    lines = [
        "# Agent evaluation",
        "",
        f"- Run: {started.strftime('%Y-%m-%d %H:%M:%S')} UTC",
        f"- Model: `{cfg.llm_model}` at `{cfg.llm_base_url}`",
        f"- Data source of the platform: `{cfg.data_source}`",
        f"- Result: **{passed} of {len(results)} questions passed**",
        f"- Tokens: {tokens_in} in, {tokens_out} out (all questions)",
        "- Read-only check: "
        + {True: "warehouse and models unchanged after the run", False: "**CHANGED**"}.get(
            unchanged, "not checked"
        ),
        "",
        "The checks are mechanical (tools called, arguments, citations, keywords) and cannot "
        "judge whether an answer is correct. Read the answers below. Each question is run once "
        "with temperature 0 where the endpoint supports it, so a repeat run can differ.",
        "",
        "| # | question | result | tools called | failed checks | tokens in/out |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        used = ", ".join(r.answer.tools_used) if r.answer else ""
        failed = r.error or "; ".join(c.name for c in r.failures)
        tokens = f"{r.answer.input_tokens}/{r.answer.output_tokens}" if r.answer else ""
        verdict = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {_cell(r.question.id)} | {_cell(r.question.question[:80])} | {verdict} | "
            f"{_cell(used)} | {_cell(failed)} | {tokens} |"
        )
    lines += ["", "## Details", ""]
    for r in results:
        lines += [f"### {r.question.id}: {'PASS' if r.passed else 'FAIL'}", ""]
        lines += [f"Question: {r.question.question}", ""]
        if r.error or r.answer is None:
            lines += [f"Error: {r.error}", ""]
            continue
        lines.append("Tool calls:")
        if r.answer.tool_calls:
            for call in r.answer.tool_calls:
                lines.append(
                    f"- `{call.name}` {json.dumps(call.arguments)[:200]}"
                    + (" (the tool returned an error)" if call.is_error else "")
                )
        else:
            lines.append("- none")
        lines += ["", "Answer:", ""]
        lines += [f"> {line}" if line else ">" for line in r.answer.text.splitlines()]
        lines += ["", "Checks:"]
        lines += [
            f"- {'ok' if c.ok else 'FAILED'}: {c.name}"
            + (f" ({c.detail})" if c.detail and not c.ok else "")
            for c in r.checks
        ]
        if r.ungrounded_numbers:
            lines += [
                "",
                "Numbers in the answer that no tool result contains (a rounded or computed value "
                f"also shows up here): {', '.join(r.ungrounded_numbers)}",
            ]
        lines.append("")
    lines.append(f'Refusal wording checked for: "{refusal_phrase}".')
    lines.append("")
    return "\n".join(lines)


def write_report(text: str, cfg: Config, started: datetime) -> Path:
    path = cfg.reports_dir / REPORT_DIR / f"eval-{started.strftime('%Y%m%dT%H%M%SZ')}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


async def evaluate_all(
    cfg: Config,
    questions: list[Question],
    *,
    server_config: Path | None = None,
    llm: Any | None = None,
) -> tuple[Path, list[QuestionResult]]:
    """Run the questions against the real MCP server and write the report."""
    started = datetime.now(UTC)
    before = fingerprint(cfg)
    async with connect_agent(cfg, llm=llm, server_config=server_config) as agent:
        results = await run_eval(agent, questions)
    unchanged = fingerprint(cfg) == before
    report = write_report(
        render_report(results, cfg, started=started, unchanged=unchanged), cfg, started
    )
    return report, results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the analyst agent on the question set.")
    parser.add_argument("--only", help="comma-separated question ids to run")
    parser.add_argument(
        "--skip-if-no-key",
        action="store_true",
        help="exit 0 instead of 1 when LLM_API_KEY is not set (for CI)",
    )
    parser.add_argument("--config", type=Path, help="config for the MCP server (tests)")
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s %(message)s"
    )
    try:
        cfg = load_config()
        questions = load_questions()
        if args.only:
            wanted = {i.strip() for i in args.only.split(",") if i.strip()}
            missing = wanted - {q.id for q in questions}
            if missing:
                sys.stderr.write(f"error: unknown question ids {sorted(missing)}\n")
                return 1
            questions = [q for q in questions if q.id in wanted]
        try:
            require_api_key(cfg)
        except AgentSetupError:
            sys.stdout.write(SKIP_MESSAGE + "\n")
            return 0 if args.skip_if_no_key else 1
        report, results = asyncio.run(evaluate_all(cfg, questions, server_config=args.config))
    except (ConfigError, QuestionFileError, AgentSetupError, AgentError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    passed = sum(r.passed for r in results)
    sys.stdout.write(f"{passed} of {len(results)} questions passed. Report: {report}\n")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
