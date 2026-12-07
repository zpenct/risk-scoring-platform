"""``make release``: the command that runs the model_release DAG in the scheduler container."""

import json
import logging
import subprocess

import pytest

from riskplat.release import airflow_run


def test_command_runs_airflow_dags_test_with_the_parameters_as_json() -> None:
    command = airflow_run.build_command("v3", "v2")
    assert command[:5] == ["docker", "compose", "exec", "-T", "airflow-scheduler"]
    assert command[5:10] == ["airflow", "dags", "test", "model_release", "--conf"]
    assert json.loads(command[-1]) == {"candidate": "v3", "champion": "v2"}


def test_no_champion_is_sent_as_an_empty_string_so_the_dag_reads_models_current() -> None:
    assert json.loads(airflow_run.build_command("v2", None)[-1]) == {
        "candidate": "v2",
        "champion": "",
    }
    assert json.loads(airflow_run.build_command("v2", "none")[-1])["champion"] == "none"


def test_exit_code_of_the_airflow_command_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake_run(command, check):
        seen.append(command)
        assert check is False
        return subprocess.CompletedProcess(command, returncode=3)

    monkeypatch.setattr(airflow_run, "airflow_is_running", lambda: True)
    monkeypatch.setattr(airflow_run.subprocess, "run", fake_run)
    assert airflow_run.main(["--candidate", "v2", "--champion", "v1"]) == 3
    assert json.loads(seen[0][-1]) == {"candidate": "v2", "champion": "v1"}


def test_without_airflow_it_fails_and_points_to_make_validate(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(airflow_run, "airflow_is_running", lambda: False)

    def must_not_run(*args, **kwargs):
        raise AssertionError("docker must not be called")

    monkeypatch.setattr(airflow_run.subprocess, "run", must_not_run)
    with caplog.at_level(logging.ERROR):
        assert airflow_run.main([]) == 1
    assert "make validate" in caplog.text and "make up" in caplog.text
