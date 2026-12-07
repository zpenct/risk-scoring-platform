"""Run the ``model_release`` DAG in the Airflow scheduler container (``make release``).

    python -m riskplat.release.airflow_run [--candidate v2] [--champion v1|none]

It uses ``airflow dags test``, which runs the DAG once in the foreground and prints the task
logs, so the gate verdict shows up in the terminal. The exit code is the one of that command; a
failed gate means a non-zero exit. Without Airflow, run ``make validate`` instead: it runs the
same gate in the current environment.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess

from riskplat.batch.backfill import SCHEDULER_SERVICE, airflow_is_running

logger = logging.getLogger(__name__)

DAG_ID = "model_release"


def build_command(candidate: str, champion: str | None) -> list[str]:
    """``docker compose exec`` command that runs the DAG with the two parameters."""
    conf = json.dumps({"candidate": candidate, "champion": champion or ""})
    return [
        "docker",
        "compose",
        "exec",
        "-T",
        SCHEDULER_SERVICE,
        "airflow",
        "dags",
        "test",
        DAG_ID,
        "--conf",
        conf,
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the model_release DAG in Airflow.")
    parser.add_argument("--candidate", default="v2", help="version to validate (default v2)")
    parser.add_argument(
        "--champion",
        default=None,
        help="version to compare with; default is models/CURRENT; 'none' for a first release",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    if not airflow_is_running():
        logger.error(
            "release_airflow_not_running service=%s hint='start it with make up, "
            "or run make validate to run the same gate without Airflow'",
            SCHEDULER_SERVICE,
        )
        return 1
    logger.info("release_start candidate=%s champion=%s", args.candidate, args.champion)
    return subprocess.run(build_command(args.candidate, args.champion), check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
