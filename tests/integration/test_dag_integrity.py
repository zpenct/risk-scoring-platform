"""``daily_scoring`` DAG: structure and settings, without a running Airflow server.

Two layers:
* a static check of ``airflow/dags/daily_scoring.py`` (parsed with ``ast``) that runs everywhere,
  including machines where Airflow cannot be installed (Windows);
* a ``DagBag`` check that runs when ``apache-airflow`` is importable (inside the Airflow image).
"""

import ast
from datetime import timedelta
from pathlib import Path

import pytest

from riskplat.config import load_config

DAG_DIR = Path(__file__).resolve().parents[2] / "airflow" / "dags"
DAG_FILE = DAG_DIR / "daily_scoring.py"
EXPECTED_ORDER = ["build_features", "batch_predict", "publish_to_warehouse", "quality_check"]


def _parse() -> ast.Module:
    return ast.parse(DAG_FILE.read_text(encoding="utf-8"))


def _dag_decorator_keywords(tree: ast.Module) -> dict[str, ast.expr]:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "daily_scoring":
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call) and getattr(decorator.func, "id", "") == "dag":
                    return {kw.arg: kw.value for kw in decorator.keywords if kw.arg}
    raise AssertionError("no @dag(...) decorated function named daily_scoring")


def _chain_order(tree: ast.Module) -> list[str]:
    """Task names in the order of the ``a >> b >> c`` expression inside the DAG function."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "daily_scoring":
            for stmt in node.body:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.BinOp):
                    names: list[str] = []

                    def walk(expr: ast.expr, names: list[str] = names) -> None:
                        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.RShift):
                            walk(expr.left)
                            walk(expr.right)
                        elif isinstance(expr, ast.Call):
                            names.append(getattr(expr.func, "id", "?"))

                    walk(stmt.value)
                    return names
    raise AssertionError("no task chain found in daily_scoring")


def test_dag_file_exists_and_parses() -> None:
    assert DAG_FILE.is_file()
    _parse()


def test_task_order_is_the_documented_chain() -> None:
    assert _chain_order(_parse()) == EXPECTED_ORDER


def test_schedule_catchup_and_concurrency() -> None:
    keywords = _dag_decorator_keywords(_parse())
    assert ast.literal_eval(keywords["dag_id"]) == "daily_scoring"
    assert ast.literal_eval(keywords["schedule"]) == "@daily"
    assert ast.literal_eval(keywords["catchup"]) is True
    assert ast.literal_eval(keywords["max_active_runs"]) == 1


def test_retries_and_delay_are_configured() -> None:
    tree = _parse()
    assigned = {
        target.id: node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    default_args = assigned["DEFAULT_ARGS"]
    assert isinstance(default_args, ast.Dict)
    entries = {
        ast.literal_eval(k): v for k, v in zip(default_args.keys, default_args.values, strict=True)
    }
    assert ast.literal_eval(entries["retries"]) == 2
    assert "retry_delay" in entries
    assert "DEFAULT_ARGS" in ast.unparse(_dag_decorator_keywords(tree)["default_args"])


def test_each_task_receives_the_run_date_template() -> None:
    source = DAG_FILE.read_text(encoding="utf-8")
    assert 'score_date = "{{ ds }}"' in source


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
    heavy = {"pandas", "numpy", "lightgbm", "sklearn", "duckdb", "pyarrow"}
    assert not imported & heavy
    # riskplat.batch.tasks (which imports pandas) is only imported inside the task functions.
    top_level = [n for n in _parse().body if isinstance(n, ast.ImportFrom)]
    assert not any((n.module or "").startswith("riskplat.batch") for n in top_level)


def test_dag_window_matches_the_test_period() -> None:
    cfg = load_config(env={})
    first = cfg.start_date + timedelta(days=cfg.splits.test_start)
    last = cfg.start_date + timedelta(days=cfg.splits.test_end)
    assert first.isoformat() == "2018-04-30"
    assert (last - first).days + 1 == 32


# Real DagBag check: needs Airflow, so it runs inside the Airflow image only.


def test_dagbag_loads_without_errors_and_has_the_right_shape() -> None:
    # "airflow" alone would match this repository's airflow/ folder (a namespace package).
    pytest.importorskip("airflow.models")
    from airflow.models import DagBag

    bag = DagBag(dag_folder=str(DAG_DIR), include_examples=False)
    assert bag.import_errors == {}
    dag = bag.get_dag("daily_scoring")
    assert dag is not None
    assert dag.catchup is True
    assert dag.max_active_runs == 1
    assert dag.default_args["retries"] == 2
    assert sorted(dag.task_ids) == sorted(EXPECTED_ORDER)
    for upstream, downstream in zip(EXPECTED_ORDER, EXPECTED_ORDER[1:], strict=False):
        assert downstream in dag.get_task(upstream).downstream_task_ids
    for task_id in EXPECTED_ORDER:
        assert dag.get_task(task_id).retries == 2
    cfg = load_config(env={})
    assert dag.start_date.date() == cfg.start_date + timedelta(days=cfg.splits.test_start)
    assert dag.end_date.date() == cfg.start_date + timedelta(days=cfg.splits.test_end)
