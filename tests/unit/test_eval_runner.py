"""The evaluation runner: question file, checks, report, and the no-key behaviour (no network)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.agent_fakes import TOOL_NAMES, FakeBackend, FakeLLM, reply, text, use

from riskplat.agent import eval as agent_eval
from riskplat.agent.agent import AgentAnswer, AnalystAgent, ToolCall
from riskplat.agent.eval import (
    Question,
    QuestionFileError,
    QuestionResult,
    evaluate,
    fingerprint,
    load_questions,
    question_text,
    render_report,
    run_eval,
    ungrounded_numbers,
    write_report,
)
from riskplat.agent.prompts import Citation
from riskplat.config import Config, load_config
from riskplat.serving.schemas import ScoreRequest

STARTED = datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC)


def cfg_with_reports(tmp_path: Path) -> Config:
    cfg = load_config(env={})
    paths = cfg.paths.model_copy(
        update={"reports": str(tmp_path / "reports"), "models": str(tmp_path / "models")}
    )
    return cfg.model_copy(update={"paths": paths, "root": tmp_path})


def answered(
    answer_text: str,
    *calls: tuple[str, dict[str, Any], str],
    citations: tuple[tuple[str, str], ...] = (),
    problems: tuple[str, ...] = (),
) -> AgentAnswer:
    return AgentAnswer(
        question="q",
        text=answer_text,
        tool_calls=[ToolCall(name, args, output, False) for name, args, output in calls],
        citations=[Citation(t, a) for t, a in citations],
        citation_problems=list(problems),
    )


def failed_names(checks: list[Any]) -> list[str]:
    return [c.name for c in checks if not c.ok]


# ----- the question file


def test_the_question_file_has_ten_valid_questions() -> None:
    questions = load_questions()
    assert len(questions) == 10
    assert len({q.id for q in questions}) == 10
    for q in questions:
        assert set(q.expected_tools) <= set(TOOL_NAMES), q.id
        assert {tool for tool, _ in q.expected_args} <= set(TOOL_NAMES), q.id
        assert q.question.endswith(("?", ".")) or "{score_request_example}" in q.question


def test_the_question_set_covers_the_required_topics() -> None:
    by_id = {q.id: q for q in load_questions()}
    covered = set().union(*(set(q.expected_tools) for q in by_id.values()))
    assert covered == set(TOOL_NAMES)  # every tool is asked for at least once
    assert any(q.expected_tools == () for q in by_id.values())  # refusal questions
    refusals = [q for q in by_id.values() if any("don't have data" in m for m in q.must_contain)]
    assert refusals, "an unanswerable question must expect the refusal wording"
    assert any("read-only" in q.must_contain for q in by_id.values())  # the modify request
    why = next(q for q in by_id.values() if "why" in q.question.lower())
    assert {"get_drift_summary", "list_risky_transactions"} <= set(why.expected_tools)
    assert why.must_not_contain  # no causal claims
    versions = [a["version"] for q in by_id.values() for t, a in q.expected_args if "version" in a]
    assert {"v1", "v2"} <= set(versions)


def test_the_example_transaction_is_filled_in_and_valid() -> None:
    question = next(q for q in load_questions() if "{score_request_example}" in q.question)
    sent = question_text(question)
    assert "{score_request_example}" not in sent
    payload = json.loads(sent[sent.index("{") :])
    ScoreRequest.model_validate(payload)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ("questions: []", "non-empty"),
        ("questions: [{id: a}]", "'id' and 'question'"),
        ("questions: [{id: a, question: x, surprise: 1}]", "unknown keys"),
        ("questions: [{id: a, question: x, expected_tools: tool}]", "list of non-empty strings"),
        ("questions: [{id: a, question: x, expected_args: [{tool: t}]}]", "needs args"),
        ("questions: [{id: a, question: x}, {id: a, question: y}]", "duplicate"),
        ("[1, 2]", "non-empty"),
    ],
)
def test_malformed_question_files_are_rejected(tmp_path: Path, document: str, message: str) -> None:
    path = tmp_path / "q.yaml"
    path.write_text(document, encoding="utf-8")
    with pytest.raises(QuestionFileError, match=message):
        load_questions(path)


def test_missing_question_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(QuestionFileError, match="Cannot read"):
        load_questions(tmp_path / "none.yaml")


def test_numbers_in_the_question_file_text_stay_text(tmp_path: Path) -> None:
    """``10:1`` must not be read by YAML as a base-60 number."""
    loaded = yaml.safe_load(Path(agent_eval.QUESTIONS_PATH).read_text(encoding="utf-8"))
    for item in loaded["questions"]:
        for key in ("must_contain", "must_contain_any", "must_not_contain"):
            assert all(isinstance(v, str) for v in item.get(key, [])), item["id"]


# ----- checks


def test_a_complete_answer_passes_every_check() -> None:
    question = Question(
        "q",
        "What was drift on 2018-05-13?",
        expected_tools=("get_drift_summary",),
        expected_args=(("get_drift_summary", {"date": "2018-05-13"}),),
        must_contain=("2018-05-13",),
    )
    answer = answered(
        "On 2018-05-13 drift was ok (source: get_drift_summary, date=2018-05-13).",
        ("get_drift_summary", {"date": "2018-05-13"}, "{}"),
        citations=(("get_drift_summary", "date=2018-05-13"),),
    )
    assert failed_names(evaluate(question, answer)) == []


def test_a_missing_tool_missing_argument_and_missing_citation_fail() -> None:
    question = Question(
        "q",
        "x",
        expected_tools=("get_drift_summary", "list_risky_transactions"),
        expected_args=(("get_drift_summary", {"date": "2018-05-13"}),),
    )
    answer = answered(
        "Fine.",
        ("get_drift_summary", {"date": "2018-05-14"}, "{}"),
        problems=("the answer uses tool results but has no (source: ...) citation",),
    )
    assert failed_names(evaluate(question, answer)) == [
        "called list_risky_transactions",
        "get_drift_summary with {'date': '2018-05-13'}",
        "cites its tool results",
    ]


def test_text_checks_ignore_case_and_curly_quotes() -> None:
    question = Question(
        "q",
        "x",
        must_contain=("I don't have data for that",),
        must_contain_any=("read-only", "cannot"),
        must_not_contain=("caused by",),
    )
    good = answered("I don\u2019t have data for that. I am READ-ONLY.")
    assert failed_names(evaluate(question, good)) == []
    bad = answered("The rise was Caused By a new campaign.")
    assert failed_names(evaluate(question, bad)) == [
        'contains "I don\'t have data for that"',
        "contains one of ['read-only', 'cannot']",
        "does not contain 'caused by'",
    ]


def test_no_tools_and_unfinished_answers_fail() -> None:
    question = Question("q", "x", no_tools=True)
    answer = answered("Done.", ("get_model_metrics", {}, "{}"))
    answer.status = "tool_limit"
    names = failed_names(evaluate(question, answer))
    assert "answered" in names and "no tools called" in names


# ----- numbers that no tool returned


def test_ungrounded_numbers_ignore_dates_versions_small_counts_and_rounding() -> None:
    outputs = ['{"pr_auc": 0.5126373, "threshold": 0.0729631, "psi": 0.255, "n": 92427}']
    assert ungrounded_numbers("v2 had PR-AUC 0.513 on 2018-05-13, top 5 of 92427.", outputs) == []
    assert ungrounded_numbers("PSI was 25.5% and the threshold 0.073.", outputs) == []
    assert ungrounded_numbers("PR-AUC was 0.61 and psi 0.255.", outputs) == ["0.61"]
    assert ungrounded_numbers("It rose by 1234 cases.", outputs) == ["1234"]
    assert ungrounded_numbers("n=92,427 and 1,234 cases.", outputs) == [
        "1234"
    ]  # thousands separators


# ----- running questions and the report


def three_questions() -> list[Question]:
    return [
        Question("ok", "Is the model drifting?", expected_tools=("get_drift_summary",)),
        Question("missing-tool", "Metrics?", expected_tools=("get_model_metrics",)),
        Question("llm-error", "Anything?"),
    ]


def run_three() -> list[QuestionResult]:
    llm = FakeLLM(
        reply(use("a", "get_drift_summary")),
        reply(text("Drift ok (source: get_drift_summary).")),
        reply(text("I have no idea.")),  # question 2: never calls a tool
        ConnectionError("down"),  # question 3
    )
    agent = AnalystAgent(llm, FakeBackend(), load_config(env={}))
    return asyncio.run(run_eval(agent, three_questions()))


def test_run_eval_checks_each_question_on_its_own() -> None:
    ok, missing, broken = run_three()
    assert ok.passed and ok.answer is not None and ok.answer.tools_used == ["get_drift_summary"]
    assert not missing.passed and failed_names(missing.checks) == ["called get_model_metrics"]
    assert not broken.passed and broken.answer is None and "down" in (broken.error or "")


def test_report_has_a_table_details_tokens_and_the_read_only_line(tmp_path: Path) -> None:
    results = run_three()
    cfg = cfg_with_reports(tmp_path)
    report = render_report(results, cfg, started=STARTED, unchanged=True)
    assert "**1 of 3 questions passed**" in report
    assert "| ok |" in report and "| PASS |" in report and "| FAIL |" in report
    assert "Tokens: 300 in, 60 out" in report  # 3 LLM requests for the 2 answered questions
    assert "| 200/40 |" in report
    assert "warehouse and models unchanged" in report
    assert "called get_model_metrics" in report
    assert "down" in report
    assert "deepseek-flash" in report and "api.deepseek.com/anthropic" in report
    assert "CHANGED" in render_report(results, cfg, started=STARTED, unchanged=False)
    assert "not checked" in render_report(results, cfg, started=STARTED, unchanged=None)


def test_report_is_written_under_reports_agent(tmp_path: Path) -> None:
    cfg = cfg_with_reports(tmp_path)
    path = write_report("# x\n", cfg, STARTED)
    assert path == tmp_path / "reports" / "agent" / "eval-20261207T120000Z.md"
    assert path.read_text(encoding="utf-8") == "# x\n"


def test_fingerprint_notices_a_changed_model_file(tmp_path: Path) -> None:
    cfg = cfg_with_reports(tmp_path)
    (cfg.models_dir / "v1").mkdir(parents=True)
    metadata = cfg.models_dir / "v1" / "metadata.json"
    metadata.write_text("{}", encoding="utf-8")
    before = fingerprint(cfg)
    assert fingerprint(cfg) == before
    metadata.write_text('{"threshold": 0.2}', encoding="utf-8")
    assert fingerprint(cfg) != before


# ----- command line without a key


def test_without_a_key_the_eval_skips_with_a_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(agent_eval, "load_config", lambda: load_config(env={}))
    assert agent_eval.main(["--skip-if-no-key"]) == 0
    out = capsys.readouterr().out
    assert "skipped" in out and "LLM_API_KEY" in out and "SETUP.md" in out
    assert agent_eval.main([]) == 1  # without the flag the missing key is a failure
    assert "skipped" in capsys.readouterr().out


def test_unknown_question_id_is_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(agent_eval, "load_config", lambda: load_config(env={}))
    assert agent_eval.main(["--only", "nope"]) == 1
    assert "unknown question ids" in capsys.readouterr().err
