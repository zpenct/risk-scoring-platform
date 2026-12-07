"""DAG ``model_release``: run the release gate for a candidate model by hand.

    validate_candidate >> write_report

Trigger it from the Airflow UI ("Trigger DAG w/ config") or with ``make release``. Two
parameters choose what is compared: ``candidate`` (default ``v2``) and ``champion`` (empty means
the version in ``models/CURRENT``; ``none`` means a first release with nothing to compare with).

``validate_candidate`` runs every check and returns the result. ``write_report`` writes the
Markdown report under ``reports/releases/`` and then fails the run when a blocking check failed,
so a bad candidate turns the run red and the report says why. The DAG never changes
``models/CURRENT``: promotion stays a separate, deliberate step (docs/RUNBOOK.md).

No retries: the gate is deterministic, so running it again gives the same verdict. Like the other
DAGs, the task code runs in the riskplat virtualenv (``RISKPLAT_PYTHON``, decision D26).
"""

import os
import sys

import pendulum
from airflow.decorators import dag, task
from airflow.models.param import Param

from riskplat.config import load_config

RISKPLAT_PYTHON = os.environ.get("RISKPLAT_PYTHON", sys.executable)

_cfg = load_config()

DEFAULT_ARGS = {"retries": 0}

EXTERNAL_PYTHON = {
    "python": RISKPLAT_PYTHON,
    "expect_airflow": False,
    "expect_pendulum": False,
}


@task.external_python(**EXTERNAL_PYTHON)
def validate_candidate(candidate: str, champion: str) -> dict:
    from riskplat.config import load_config
    from riskplat.release.gate import resolve_champion, run_gate

    cfg = load_config()
    result = run_gate(
        candidate, resolve_champion(champion, cfg.models_dir), cfg, write_report=False
    )
    return result.to_dict()


@task.external_python(**EXTERNAL_PYTHON)
def write_report(result: dict) -> str:
    from riskplat.config import load_config
    from riskplat.release.gate import GateResult
    from riskplat.release.report import write_gate_report

    gate_result = GateResult.from_dict(result)
    path = write_gate_report(gate_result, load_config())
    if not gate_result.passed:
        names = ", ".join(check.name for check in gate_result.failed_blockers)
        raise RuntimeError(f"release gate FAILED ({names}); report: {path}")
    return str(path)


@dag(
    dag_id="model_release",
    schedule=None,
    start_date=pendulum.datetime(
        _cfg.start_date.year, _cfg.start_date.month, _cfg.start_date.day, tz="UTC"
    ),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    params={
        "candidate": Param("v2", type="string", description="Model version to validate."),
        "champion": Param(
            "",
            type="string",
            description="Version to compare with. Empty: models/CURRENT. 'none': first release.",
        ),
    },
    tags=["riskplat", "release"],
)
def model_release():
    report = validate_candidate("{{ params.candidate }}", "{{ params.champion }}")
    write_report(report)


model_release()
