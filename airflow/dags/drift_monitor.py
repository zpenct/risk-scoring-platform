"""DAG ``drift_monitor``: PSI of one scored day (docs/ARCHITECTURE.md sections 7 and 9).

    wait_for_daily_scoring >> compute_psi >> publish_drift

It has the same daily schedule and the same date window as ``daily_scoring``. The sensor waits
until ``daily_scoring`` has finished its last task (``quality_check``) for the same logical date,
so drift is only computed for days that were scored and published. Both tasks are idempotent
(files replaced, ``drift_daily`` partition overwritten), so a retry or a re-trigger of the same
date gives the same rows.

Like ``daily_scoring``, the task code runs in the riskplat virtualenv (``RISKPLAT_PYTHON``,
decision D26); the sensor runs in Airflow's own environment and needs nothing from riskplat.
"""

import os
import sys
from datetime import timedelta

import pendulum
from airflow.decorators import dag, task
from airflow.sensors.external_task import ExternalTaskSensor

from riskplat.config import load_config

RISKPLAT_PYTHON = os.environ.get("RISKPLAT_PYTHON", sys.executable)

UPSTREAM_DAG_ID = "daily_scoring"
UPSTREAM_TASK_ID = "quality_check"
SENSOR_POKE_SECONDS = 60
SENSOR_TIMEOUT = timedelta(hours=6)

_cfg = load_config()
FIRST_TEST_DATE = _cfg.start_date + timedelta(days=_cfg.splits.test_start)
LAST_TEST_DATE = _cfg.start_date + timedelta(days=_cfg.splits.test_end)

DEFAULT_ARGS = {"retries": 2, "retry_delay": timedelta(seconds=30)}

EXTERNAL_PYTHON = {
    "python": RISKPLAT_PYTHON,
    "expect_airflow": False,
    "expect_pendulum": False,
}


@task.external_python(**EXTERNAL_PYTHON)
def compute_psi(score_date: str) -> str:
    from riskplat.config import load_config
    from riskplat.drift import monitor

    return str(monitor.compute_psi(score_date, load_config()))


@task.external_python(**EXTERNAL_PYTHON)
def publish_drift(score_date: str) -> int:
    from riskplat.config import load_config
    from riskplat.drift import monitor

    return monitor.publish_drift(score_date, load_config())


@dag(
    dag_id="drift_monitor",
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
    tags=["riskplat", "drift"],
)
def drift_monitor():
    score_date = "{{ ds }}"
    wait_for_daily_scoring = ExternalTaskSensor(
        task_id="wait_for_daily_scoring",
        external_dag_id=UPSTREAM_DAG_ID,
        external_task_id=UPSTREAM_TASK_ID,
        failed_states=["failed", "upstream_failed"],
        mode="reschedule",
        poke_interval=SENSOR_POKE_SECONDS,
        timeout=SENSOR_TIMEOUT.total_seconds(),
    )
    wait_for_daily_scoring >> compute_psi(score_date) >> publish_drift(score_date)


drift_monitor()
