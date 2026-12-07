import json
import logging

import numpy as np
import pytest

from riskplat.release import checks as checks_module
from riskplat.release import gate as gate_module
from riskplat.release.gate import Check, GateContext, GateResult, resolve_champion, run_gate
from riskplat.release.report import render_report, report_path


def _ok(ctx: GateContext) -> Check:
    return Check("ok_check", True, "everything fine")


def _blocker(ctx: GateContext) -> Check:
    return Check("blocker_check", False, "this is wrong", severity="blocker")


def _warn(ctx: GateContext) -> Check:
    return Check("warn_check", False, "worth a look", severity="warning")


def _skipped(ctx: GateContext) -> Check:
    return Check("skipped_check", True, "skipped: not applicable", skipped=True)


def check_explodes(ctx: GateContext) -> Check:
    raise RuntimeError("boom")


def _run(world, checks, champion="v1", **kwargs):
    return run_gate(
        "v2",
        champion,
        world.cfg,
        raw=world.raw,
        models_dir=world.models_dir,
        checks=checks,
        **kwargs,
    )


def test_all_passing_gives_exit_code_0_and_a_report(small_world) -> None:
    result = _run(small_world, [_ok, _skipped])
    assert result.exit_code == 0
    assert result.passed
    assert not result.failed_blockers
    path = report_path(result, small_world.cfg)
    assert result.report_path == path
    assert path.name == "v2-vs-v1.md"
    text = path.read_text(encoding="utf-8")
    assert "**Verdict: PASS**" in text
    assert "ok_check" in text
    assert "SKIP" in text


def test_failed_blocker_gives_exit_code_1_and_the_report_still_exists(small_world) -> None:
    result = _run(small_world, [_ok, _blocker])
    assert result.exit_code == 1
    assert [c.name for c in result.failed_blockers] == ["blocker_check"]
    text = result.report_path.read_text(encoding="utf-8")
    assert "**Verdict: FAIL**" in text
    assert "this is wrong" in text


def test_warning_does_not_fail_the_gate(small_world) -> None:
    result = _run(small_world, [_warn, _ok])
    assert result.exit_code == 0
    assert [c.name for c in result.warnings] == ["warn_check"]
    assert "WARN" in result.report_path.read_text(encoding="utf-8")


def test_a_check_that_raises_is_a_failed_blocker_and_later_checks_still_run(small_world) -> None:
    result = _run(small_world, [check_explodes, _ok])
    assert result.exit_code == 1
    assert [c.name for c in result.checks] == ["explodes", "ok_check"]
    assert "RuntimeError: boom" in result.checks[0].details
    assert result.report_path.is_file()


def test_report_contains_metrics_for_both_models_and_context(small_world) -> None:
    text = _run(small_world, [_ok]).report_path.read_text(encoding="utf-8")
    for expected in (
        "| v2 | val |",
        "| v2 | test |",
        "| v1 | val |",
        "| v1 | test |",
        "Cost ratio (FN:FP): 10.0:1",
        "Data source: synthetic",
        "Git commit:",
        "Generated at:",
        "Assumptions",
        "synthetic",
    ):
        assert expected in text, expected


def test_first_release_without_champion(small_world) -> None:
    result = _run(small_world, [_ok], champion=None)
    assert result.report_path.name == "v2-vs-none.md"
    text = result.report_path.read_text(encoding="utf-8")
    assert "none (first release)" in text
    assert "| v1 |" not in text


def test_unknown_candidate_is_a_failed_check_with_a_report(small_world) -> None:
    result = run_gate(
        "v9",
        "v1",
        small_world.cfg,
        raw=small_world.raw,
        models_dir=small_world.models_dir,
        checks=[_ok],
    )
    assert result.exit_code == 1
    assert [c.name for c in result.checks] == ["load_inputs"]
    assert "v9" in result.checks[0].details
    assert result.report_path.is_file()
    assert "**Verdict: FAIL**" in result.report_path.read_text(encoding="utf-8")


def test_write_report_can_be_disabled(small_world, tmp_path) -> None:
    cfg = small_world.cfg.model_copy(update={"root": tmp_path})
    result = run_gate(
        "v2",
        "v1",
        cfg,
        raw=small_world.raw,
        models_dir=small_world.models_dir,
        checks=[_ok],
        write_report=False,
    )
    assert result.report_path is None
    assert not (tmp_path / "reports").exists()


def test_rerunning_overwrites_the_report(small_world) -> None:
    first = _run(small_world, [_ok])
    second = _run(small_world, [_blocker])
    assert first.report_path == second.report_path
    assert "**Verdict: FAIL**" in second.report_path.read_text(encoding="utf-8")


def test_cli_exit_codes_follow_the_checks(
    small_world, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    monkeypatch.setattr(gate_module, "load_config", lambda: small_world.cfg)
    monkeypatch.setattr(
        gate_module,
        "load_transactions",
        lambda cfg: small_world.raw,
    )
    with caplog.at_level(logging.INFO):
        monkeypatch.setattr(checks_module, "DEFAULT_CHECKS", [_ok])
        assert gate_module.main(["--candidate", "v2", "--champion", "v1"]) == 0
        monkeypatch.setattr(checks_module, "DEFAULT_CHECKS", [_ok, _blocker])
        assert gate_module.main(["--candidate", "v2"]) == 1
    assert "verdict=FAIL" in caplog.text
    # With no --champion the gate compares with models/CURRENT, which is v1 after training.
    assert "champion=v1" in caplog.text


def test_result_survives_a_json_round_trip_and_renders_the_same_report(small_world) -> None:
    """Airflow passes the result between tasks as JSON; the report must not change on the way."""
    result = _run(small_world, [_ok, _warn, _blocker, _skipped], write_report=False)
    assert result.report_path is None

    data = json.loads(json.dumps(result.to_dict()))
    rebuilt = GateResult.from_dict(data)

    assert rebuilt.candidate == result.candidate and rebuilt.champion == result.champion
    assert rebuilt.checks == result.checks
    assert rebuilt.exit_code == result.exit_code == 1
    assert [c.name for c in rebuilt.failed_blockers] == ["blocker_check"]
    assert render_report(rebuilt) == render_report(result)


def test_to_dict_turns_numpy_numbers_into_plain_numbers() -> None:
    result = GateResult(
        candidate="v2",
        champion=None,
        summary={"models": {"v2": {"threshold": np.float64(0.07), "n": np.int64(3)}}},
    )
    data = result.to_dict()
    json.dumps(data)  # raises for NumPy scalars
    assert data["summary"]["models"]["v2"] == {"threshold": 0.07, "n": 3}


def test_resolve_champion(small_world, tmp_path) -> None:
    models = small_world.models_dir
    assert resolve_champion(None, models) == "v1"  # models/CURRENT
    assert resolve_champion("", models) == "v1"
    assert resolve_champion("  ", models) == "v1"
    assert resolve_champion("v2", models) == "v2"
    assert resolve_champion("none", models) is None
    assert resolve_champion("NONE", models) is None
    assert resolve_champion(None, tmp_path) is None  # no CURRENT file: first release
