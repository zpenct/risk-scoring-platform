"""``model_release`` DAG: structure and settings, without a running Airflow server.

Same two layers as the other DAG tests: a static check (``ast``) that runs everywhere and a
``DagBag`` check that only runs where Airflow is installed (inside the Airflow image).
"""

import ast
from pathlib import Path

import pytest

DAG_DIR = Path(__file__).resolve().parents[2] / "airflow" / "dags"
DAG_FILE = DAG_DIR / "model_release.py"
EXPECTED_ORDER = ["validate_candidate", "write_report"]


def _parse() -> ast.Module:
    return ast.parse(DAG_FILE.read_text(encoding="utf-8"))


def _dag_function(tree: ast.Module) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "model_release":
            return node
    raise AssertionError("no function named model_release")


def _dag_keywords(tree: ast.Module) -> dict[str, ast.expr]:
    for decorator in _dag_function(tree).decorator_list:
        if isinstance(decorator, ast.Call) and getattr(decorator.func, "id", "") == "dag":
            return {kw.arg: kw.value for kw in decorator.keywords if kw.arg}
    raise AssertionError("model_release has no @dag(...) decorator")


def _module_constants(tree: ast.Module) -> dict[str, ast.expr]:
    return {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def test_dag_file_exists_and_parses() -> None:
    assert DAG_FILE.is_file()
    _parse()


def test_it_is_manual_only_and_never_retries() -> None:
    tree = _parse()
    keywords = _dag_keywords(tree)
    assert ast.literal_eval(keywords["dag_id"]) == "model_release"
    assert ast.literal_eval(keywords["schedule"]) is None  # triggered by hand
    assert ast.literal_eval(keywords["catchup"]) is False
    assert ast.literal_eval(keywords["max_active_runs"]) == 1
    default_args = ast.literal_eval(_module_constants(tree)["DEFAULT_ARGS"])
    assert default_args["retries"] == 0  # the gate is deterministic: a retry cannot change it


def test_candidate_and_champion_are_parameters_with_safe_defaults() -> None:
    params = _dag_keywords(_parse())["params"]
    assert isinstance(params, ast.Dict)
    by_name = {
        ast.literal_eval(key): value
        for key, value in zip(params.keys, params.values, strict=True)
    }
    assert set(by_name) == {"candidate", "champion"}
    assert ast.literal_eval(by_name["candidate"].args[0]) == "v2"
    assert ast.literal_eval(by_name["champion"].args[0]) == ""  # empty: models/CURRENT


def test_validate_runs_first_and_its_result_feeds_write_report() -> None:
    source = DAG_FILE.read_text(encoding="utf-8")
    body = ast.unparse(_dag_function(_parse()))
    assert "validate_candidate('{{ params.candidate }}', '{{ params.champion }}')" in body
    assert "write_report(report)" in body
    assert body.index("validate_candidate(") < body.index("write_report(")
    # The report task fails the run on a blocking check, after the report is written.
    assert "write_gate_report(" in source and "RuntimeError" in source
    assert source.index("write_gate_report(") < source.index("raise RuntimeError")


def test_the_dag_never_changes_the_current_model() -> None:
    source = DAG_FILE.read_text(encoding="utf-8")
    assert "set_current" not in source and "save_model" not in source
    assert "riskplat.models.registry" not in source


def test_dag_file_does_no_heavy_work_at_parse_time() -> None:
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(_parse())
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(_parse())
        if isinstance(node, ast.ImportFrom) and node.module and node.col_offset == 0
    }
    assert not imported & {"pandas", "numpy", "lightgbm", "sklearn", "duckdb", "pyarrow"}
    top_level = [n for n in _parse().body if isinstance(n, ast.ImportFrom)]
    assert not any((n.module or "").startswith("riskplat.release") for n in top_level)


def test_dagbag_loads_without_errors_and_has_the_right_shape() -> None:
    pytest.importorskip("airflow.models")
    from airflow.models import DagBag

    bag = DagBag(dag_folder=str(DAG_DIR), include_examples=False)
    assert bag.import_errors == {}
    dag = bag.get_dag("model_release")
    assert dag is not None
    assert dag.schedule_interval is None
    assert dag.catchup is False
    assert sorted(dag.task_ids) == sorted(EXPECTED_ORDER)
    assert "write_report" in dag.get_task("validate_candidate").downstream_task_ids
    for task_id in EXPECTED_ORDER:
        assert dag.get_task(task_id).retries == 0
    assert dag.params["candidate"] == "v2"
    assert dag.params["champion"] == ""
