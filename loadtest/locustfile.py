"""Locust user for the scoring API: one task, ``POST /score``.

Run through ``loadtest/run.py`` (``make loadtest``), which sets the environment variables below.
Every request is also written to ``LOADTEST_SAMPLES`` with its precise latency, so the report is
computed from raw samples instead of Locust's rounded percentiles.

* ``LOADTEST_PAYLOADS``: JSON-lines file of request bodies (written by ``run.py``)
* ``LOADTEST_SAMPLES``: output file, one line per request
* ``LOADTEST_REPEAT_RATIO``, ``LOADTEST_SEED``: traffic shape
* ``LOADTEST_PER_USER_RPS``: requests per second each user aims for
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any

from locust import HttpUser, events, task
from traffic import DEFAULT_REPEAT_RATIO, DEFAULT_SEED, TrafficSource, read_payload_lines

DEFAULT_PER_USER_RPS = 2.0
SAMPLE_HEADER = "start_epoch,latency_ms,status,cached,degraded,repeat,error\n"
JSON_HEADERS = {"Content-Type": "application/json"}
RESPONSE_FIELDS = {"transaction_id", "score", "decision", "model_version", "cached", "degraded"}

_source = TrafficSource(
    read_payload_lines(os.environ["LOADTEST_PAYLOADS"]),
    repeat_ratio=float(os.environ.get("LOADTEST_REPEAT_RATIO", DEFAULT_REPEAT_RATIO)),
    seed=int(os.environ.get("LOADTEST_SEED", DEFAULT_SEED)),
)
PER_USER_RPS = float(os.environ.get("LOADTEST_PER_USER_RPS", DEFAULT_PER_USER_RPS))
_wait_rng = random.Random(int(os.environ.get("LOADTEST_SEED", DEFAULT_SEED)))
_samples = open(os.environ["LOADTEST_SAMPLES"], "w", encoding="utf-8", buffering=1)  # noqa: SIM115
_samples.write(SAMPLE_HEADER)


def _flags(response: Any) -> tuple[int, int]:
    """(cached, degraded) from a response body; (0, 0) if there is no valid body."""
    try:
        body = json.loads(response.text)
        return int(bool(body["cached"])), int(bool(body["degraded"]))
    except (ValueError, KeyError, TypeError, AttributeError):
        return 0, 0


@events.request.add_listener
def write_sample(
    response_time: float,
    response: Any,
    context: dict[str, Any] | None,
    exception: Exception | None,
    start_time: float | None = None,
    **_: Any,
) -> None:
    status = getattr(response, "status_code", 0) or 0
    cached, degraded = _flags(response) if status == 200 else (0, 0)
    repeat = int(bool(context and context.get("repeat")))
    started = start_time if start_time is not None else time.time()
    _samples.write(
        f"{started:.6f},{response_time:.3f},{status},{cached},{degraded},{repeat},"
        f"{int(exception is not None)}\n"
    )


@events.quitting.add_listener
def close_samples(**_: Any) -> None:
    _samples.close()


class ScoreUser(HttpUser):
    def wait_time(self) -> float:
        # Random gaps (exponential, mean 1 / PER_USER_RPS) like independent callers. Users that
        # pace themselves evenly would phase-lock and arrive in bursts of one request per user.
        return _wait_rng.expovariate(PER_USER_RPS)

    @task
    def score(self) -> None:
        body, repeat = _source.next()
        with self.client.post(
            "/score",
            data=body,
            headers=JSON_HEADERS,
            name="POST /score",
            context={"repeat": repeat},
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
                return
            try:
                ok = RESPONSE_FIELDS <= set(response.json())
            except ValueError:
                ok = False
            if not ok:
                response.failure("response body is not a score")
