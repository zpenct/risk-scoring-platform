"""``drift_monitor`` DAG: structure and settings, without a running Airflow server.

Same two layers as ``test_dag_integrity.py``: a static check (``ast``) that runs everywhere and a
``DagBag`` check that only runs where Airflow is installed (inside the Airflow image).
"""

import ast
from datetime import timedelta
from pathlib import Path

import pytest

from riskplat.config import load_config

DAG_DIR = Path(__file__).resolve().parents[2] / "airflow" / "dags"
DAG_FILE = DAG_DIR / "drift_monitor.py"
EXPECTED_ORDER = ["wait_for_daily_scoring", "compute_psi", "publish_drift"]


def _parse() -> ast.Module:
    return ast.parse(DAG_FILE.read_text(encoding="utf-8"))


def _dag_function(tree: ast.Module) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "drift_monitor":
            return node
    raise AssertionError("no function named drift_monitor")


def _dag_keywords(tree: ast.Module) -> dict[str, ast.expr]:
    for decorator in _dag_function(tree).decorator_list:
        if isinstance(decorator, ast.Call) and getattr(decorator.func, "id", "") == "dag":
            return {kw.arg: kw.value for kw in decorator.keywords if kw.arg}
    raise AssertionError("drift_monitor has no @dag(...) decorator")


def _module_constants(tree: ast.Module) -> dict[str, ast.expr]:
    return {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _chain_order(tree: ast.Module) -> list[str]:
    """Names in ``a >> b(...) >> c(...)``; the sensor is a variable, tasks are calls."""
    for stmt in _dag_function(tree).body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.BinOp):
            names: list[str] = []

            def walk(expr: ast.expr, names: list[str] = names) -> None:
                if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.RShift):
                    walk(expr.left)
                    walk(expr.right)
                elif isinstance(expr, ast.Call):
                    names.append(getattr(expr.func, "id", "?"))
                elif isinstance(expr, ast.Name):
                    names.append(expr.id)

            walk(stmt.value)
            return names
    raise AssertionError("no task chain found in drift_monitor")


def _sensor_call(tree: ast.Module) -> dict[str, ast.expr]:
    for node in ast.walk(_dag_function(tree)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ExternalTaskSensor":
            return {kw.arg: kw.value for kw in node.keywords if kw.arg}
    raise AssertionError("no ExternalTaskSensor in drift_monitor")


def test_dag_file_exists_and_parses() -> None:
    assert DAG_FILE.is_file()
    _parse()


def test_chain_is_sensor_then_compute_then_publish() -> None:
    # The sensor variable is named wait_for_daily_scoring; the two tasks are calls.
    assert _chain_order(_parse()) == ["wait_for_daily_scoring", "compute_psi", "publish_drift"]


def test_sensor_waits_for_the_last_task_of_daily_scoring_on_the_same_date() -> None:
    tree = _parse()
    sensor = _sensor_call(tree)
    constants = _module_constants(tree)
    assert ast.literal_eval(constants["UPSTREAM_DAG_ID"]) == "daily_scoring"
    assert ast.literal_eval(constants["UPSTREAM_TASK_ID"]) == "quality_check"
    assert ast.unparse(sensor["external_dag_id"]) == "UPSTREAM_DAG_ID"
    assert ast.unparse(sensor["external_task_id"]) == "UPSTREAM_TASK_ID"
    assert ast.literal_eval(sensor["task_id"]) == "wait_for_daily_scoring"
    assert "execution_delta" not in sensor  # same schedule, so the same logical date
    assert "execution_date_fn" not in sensor
    assert "failed" in ast.literal_eval(sensor["failed_states"])  # do not wait on a failed day
    assert ast.literal_eval(sensor["mode"]) == "reschedule"  # do not hold a worker slot


def test_schedule_window_catchup_and_concurrency_match_daily_scoring() -> None:
    keywords = _dag_keywords(_parse())
    assert ast.literal_eval(keywords["dag_id"]) == "drift_monitor"
    assert ast.literal_eval(keywords["schedule"]) == "@daily"
    assert ast.literal_eval(keywords["catchup"]) is True
    assert ast.literal_eval(keywords["max_active_runs"]) == 1
    daily = ast.parse((DAG_DIR / "daily_scoring.py").read_text(encoding="utf-8"))
    daily_keywords = next(
        {kw.arg: ast.unparse(kw.value) for kw in d.keywords if kw.arg}
        for node in ast.walk(daily)
        if isinstance(node, ast.FunctionDef) and node.name == "daily_scoring"
        for d in node.decorator_list
        if isinstance(d, ast.Call)
    )
    for name in ("schedule", "start_date", "end_date", "catchup"):
        assert ast.unparse(keywords[name]) == daily_keywords[name]


def test_retries_are_configured() -> None:
    constants = _module_constants(_parse())
    default_args = constants["DEFAULT_ARGS"]
    assert isinstance(default_args, ast.Dict)
    entries = {
        ast.literal_eval(k): v for k, v in zip(default_args.keys, default_args.values, strict=True)
    }
    assert ast.literal_eval(entries["retries"]) == 2
    assert "retry_delay" in entries


def test_each_task_receives_the_run_date_template() -> None:
    assert 'score_date = "{{ ds }}"' in DAG_FILE.read_text(encoding="utf-8")


def test_tasks_call_the_monitor_functions_inside_the_task_body() -> None:
    source = DAG_FILE.read_text(encoding="utf-8")
    assert "monitor.compute_psi(score_date, load_config())" in source
    assert "monitor.publish_drift(score_date, load_config())" in source
    top_level = [n for n in _parse().body if isinstance(n, ast.ImportFrom)]
    assert not any((n.module or "").startswith("riskplat.drift") for n in top_level)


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


def test_dagbag_loads_without_errors_and_has_the_right_shape() -> None:
    pytest.importorskip("airflow.models")
    from airflow.models import DagBag

    bag = DagBag(dag_folder=str(DAG_DIR), include_examples=False)
    assert bag.import_errors == {}
    dag = bag.get_dag("drift_monitor")
    assert dag is not None
    assert dag.catchup is True
    assert dag.max_active_runs == 1
    assert sorted(dag.task_ids) == sorted(EXPECTED_ORDER)
    for upstream, downstream in zip(EXPECTED_ORDER, EXPECTED_ORDER[1:], strict=False):
        assert downstream in dag.get_task(upstream).downstream_task_ids
    sensor = dag.get_task("wait_for_daily_scoring")
    assert sensor.external_dag_id == "daily_scoring"
    assert sensor.external_task_id == "quality_check"
    assert bag.get_dag("daily_scoring") is not None
    for task_id in EXPECTED_ORDER:
        assert dag.get_task(task_id).retries == 2
    cfg = load_config(env={})
    assert dag.start_date.date() == cfg.start_date + timedelta(days=cfg.splits.test_start)
    assert dag.end_date.date() == cfg.start_date + timedelta(days=cfg.splits.test_end)
