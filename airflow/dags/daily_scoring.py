"""DAG ``daily_scoring``: score one day per run (docs/ARCHITECTURE.md section 7).

    build_features >> batch_predict >> publish_to_warehouse >> quality_check

One run per test day (``start_date`` = first test date, ``end_date`` = last test date), with
``catchup=True`` so the whole test period is filled in. Every task is idempotent, so a retry or a
re-trigger of the same date leaves the same files and warehouse rows.

The DAG file only builds the graph; it imports nothing heavy at parse time. Task code runs in the
separate riskplat virtualenv (``RISKPLAT_PYTHON``, see airflow/Dockerfile and decision D26) and
calls the plain functions in ``riskplat.batch.tasks``.
"""

import os
import sys
from datetime import timedelta

import pendulum
from airflow.decorators import dag, task

from riskplat.config import load_config

RISKPLAT_PYTHON = os.environ.get("RISKPLAT_PYTHON", sys.executable)

_cfg = load_config()
FIRST_TEST_DATE = _cfg.start_date + timedelta(days=_cfg.splits.test_start)
LAST_TEST_DATE = _cfg.start_date + timedelta(days=_cfg.splits.test_end)

DEFAULT_ARGS = {"retries": 2, "retry_delay": timedelta(seconds=30)}

# The task virtualenv has riskplat but neither Airflow nor pendulum (decision D26), so tell the
# operator not to expect them. Without this it logs a traceback and a warning for every task.
EXTERNAL_PYTHON = {
    "python": RISKPLAT_PYTHON,
    "expect_airflow": False,
    "expect_pendulum": False,
}


@task.external_python(**EXTERNAL_PYTHON)
def build_features(score_date: str) -> str:
    from riskplat.batch import tasks
    from riskplat.config import load_config

    return str(tasks.build_features(score_date, load_config()))


@task.external_python(**EXTERNAL_PYTHON)
def batch_predict(score_date: str) -> str:
    from riskplat.batch import tasks
    from riskplat.config import load_config

    return str(tasks.batch_predict(score_date, load_config()))


@task.external_python(**EXTERNAL_PYTHON)
def publish_to_warehouse(score_date: str) -> dict:
    from riskplat.batch import tasks
    from riskplat.config import load_config

    return tasks.publish_to_warehouse(score_date, load_config())


@task.external_python(**EXTERNAL_PYTHON)
def quality_check(score_date: str) -> dict:
    from riskplat.batch import tasks
    from riskplat.config import load_config

    return tasks.quality_check(score_date, load_config())


@dag(
    dag_id="daily_scoring",
    schedule="@daily",
    start_date=pendulum.datetime(
        FIRST_TEST_DATE.year, FIRST_TEST_DATE.month, FIRST_TEST_DATE.day, tz="UTC"
    ),
    end_date=pendulum.datetime(
        LAST_TEST_DATE.year, LAST_TEST_DATE.month, LAST_TEST_DATE.day, tz="UTC"
    ),
    catchup=True,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["riskplat", "batch"],
)
def daily_scoring():
    score_date = "{{ ds }}"
    (
        build_features(score_date)
        >> batch_predict(score_date)
        >> publish_to_warehouse(score_date)
        >> quality_check(score_date)
    )


daily_scoring()
