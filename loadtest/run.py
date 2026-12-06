"""Run the three load-test scenarios against the Docker Compose stack and write a report.

Scenarios::

    A  response cache disabled (CACHE_ENABLED=false)
    B  response cache enabled
    C  response cache enabled, the Redis container is stopped in the middle of the run

For each scenario the ``api`` container is recreated with the right setting, Redis is flushed
(so no scenario benefits from entries of the previous one), a warm-up period is run and left out
of the numbers, and the traffic is identical (same seed, same bodies). Latencies come from the
raw per-request samples written by ``locustfile.py``. The report goes to
``reports/loadtest/loadtest-<timestamp>.md``.

Needs ``docker compose up -d`` (``make up``) to have built the stack, and ``pip install -e
".[loadtest]"``. Flushes the Redis of this project's compose stack.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from traffic import (
    DEFAULT_POOL_SIZE,
    DEFAULT_REPEAT_RATIO,
    DEFAULT_SEED,
    build_payloads,
    write_payloads,
)

from riskplat.config import Config, load_config

logger = logging.getLogger("loadtest")

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCUSTFILE = REPO_ROOT / "loadtest" / "locustfile.py"
API_URL = "http://127.0.0.1:8000"

DEFAULT_USERS = 20
DEFAULT_SPAWN_RATE = 5
# Offered load. One API process scores about 45 requests per second on the development laptop
# (docs/SERVING.md), so the default stays well below that: latency then shows the cost of a
# request more than a queue.
DEFAULT_TARGET_RPS = 20.0
DEFAULT_DURATION_S = 60
DEFAULT_WARMUP_S = 10
DEFAULT_STOP_REDIS_AFTER_S = 20  # seconds after the warm-up
# Scenario C check: answers sent when a request waited longer than the inference budget. They
# also happen without any Redis problem (a short stall), so only a clearly higher rate after
# the Redis stop than in scenarios A and B counts as a failed check.
SHED_STATUS = 503
SHED_RATE_FLOOR = 0.02
SHED_RATE_FACTOR = 3.0
LOCUST_START_TIMEOUT_S = 60
API_READY_TIMEOUT_S = 90
REDIS_HEALTHY_TIMEOUT_S = 60
LOCUST_EXIT_GRACE_S = 60
STATE_DIAGNOSTIC_LINES = 20
SAMPLE_COLUMNS = ("start_epoch", "latency_ms", "status", "cached", "degraded", "repeat", "error")


@dataclass
class Scenario:
    key: str
    title: str
    cache_enabled: bool
    stop_redis: bool = False


SCENARIOS = [
    Scenario("A", "cache disabled", cache_enabled=False),
    Scenario("B", "cache enabled", cache_enabled=True),
    Scenario("C", "cache enabled, Redis stopped mid-run", cache_enabled=True, stop_redis=True),
]


@dataclass
class Settings:
    users: int
    spawn_rate: int
    target_rps: float
    duration_s: int
    warmup_s: int
    stop_redis_after_s: int
    repeat_ratio: float
    seed: int
    pool_size: int


@dataclass
class Result:
    scenario: Scenario
    samples: np.ndarray  # structured by SAMPLE_COLUMNS, measurement window only
    locust_requests: int = 0
    locust_failures: int = 0
    api_delta: dict[str, Any] = field(default_factory=dict)
    redis_stopped_at: float | None = None  # epoch seconds, when the stop command returned
    redis_stop_began_at: float | None = None
    api_cache_enabled: bool = True
    notes: list[str] = field(default_factory=list)


# Docker and the API


def compose(*args: str, env: dict[str, str] | None = None, check: bool = True) -> str:
    merged = {**os.environ, **(env or {})}
    result = subprocess.run(
        ["docker", "compose", *args],
        cwd=REPO_ROOT,
        env=merged,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"docker compose {' '.join(args)} failed:\n{result.stderr or result.stdout}"
        )
    return result.stdout


def http_json(path: str, timeout: float = 5.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(API_URL + path, timeout=timeout) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None


def wait_until(check: Any, timeout_s: float, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.5)
    raise RuntimeError(f"Timed out after {timeout_s:.0f} s waiting for {what}")


def ensure_redis_up() -> None:
    compose("up", "-d", "--no-deps", "--wait", "redis")


def recreate_api(cache_enabled: bool | None) -> None:
    """Recreate the ``api`` container; ``None`` leaves ``CACHE_ENABLED`` to the defaults."""
    env = {} if cache_enabled is None else {"CACHE_ENABLED": "true" if cache_enabled else "false"}
    compose("up", "-d", "--no-deps", "--force-recreate", "--wait", "api", env=env)
    wait_until(
        lambda: (http_json("/readyz") or {}).get("status") == "ready",
        API_READY_TIMEOUT_S,
        "the API to become ready",
    )


def flush_redis() -> None:
    compose("exec", "-T", "redis", "redis-cli", "FLUSHALL")


def metrics_snapshot() -> dict[str, Any]:
    snapshot = http_json("/metrics-lite")
    if snapshot is None:
        raise RuntimeError("GET /metrics-lite failed")
    return snapshot


def metrics_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    keys = ("requests_total", "scored_requests", "cache_hits", "cache_misses", "degraded_requests")
    delta: dict[str, Any] = {key: after[key] - before[key] for key in keys}
    errors = {
        status: count - before["errors_by_status"].get(status, 0)
        for status, count in after["errors_by_status"].items()
    }
    delta["errors_by_status"] = {s: c for s, c in errors.items() if c}
    return delta


# Locust


def read_samples(path: Path) -> np.ndarray:
    rows = []
    with path.open(encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for line in reader:
            if len(line) == len(SAMPLE_COLUMNS):
                rows.append(tuple(float(x) for x in line))
    return np.array(rows, dtype=[(name, "float64") for name in SAMPLE_COLUMNS])


def first_sample_time(path: Path) -> float | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        lines = handle.readlines(4096)
    if len(lines) < 2:
        return None
    try:
        return float(lines[1].split(",")[0])
    except ValueError:
        return None


def run_scenario(
    scenario: Scenario, settings: Settings, payloads_file: Path, out_dir: Path
) -> Result:
    logger.info("scenario_start key=%s title=%r", scenario.key, scenario.title)
    ensure_redis_up()
    recreate_api(scenario.cache_enabled)
    flush_redis()
    samples_file = out_dir / f"samples-{scenario.key}.csv"
    csv_prefix = out_dir / f"locust-{scenario.key}"
    total_s = settings.warmup_s + settings.duration_s
    env = {
        **os.environ,
        "LOADTEST_PAYLOADS": str(payloads_file),
        "LOADTEST_SAMPLES": str(samples_file),
        "LOADTEST_REPEAT_RATIO": str(settings.repeat_ratio),
        "LOADTEST_SEED": str(settings.seed),
        "LOADTEST_PER_USER_RPS": str(settings.target_rps / settings.users),
    }
    command = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(LOCUSTFILE),
        "--headless",
        "--users",
        str(settings.users),
        "--spawn-rate",
        str(settings.spawn_rate),
        "--run-time",
        f"{total_s}s",
        "--host",
        API_URL,
        "--csv",
        str(csv_prefix),
        "--only-summary",
    ]
    result = Result(
        scenario=scenario, samples=np.empty(0), api_cache_enabled=scenario.cache_enabled
    )
    process = subprocess.Popen(command, cwd=REPO_ROOT, env=env)
    try:
        wait_until(
            lambda: first_sample_time(samples_file) is not None,
            LOCUST_START_TIMEOUT_S,
            "the first sample",
        )
        t_first = first_sample_time(samples_file) or time.time()
        measure_from = t_first + settings.warmup_s
        time.sleep(max(0.0, measure_from - time.time()))
        before = metrics_snapshot()
        logger.info("api_counters_before %s", before)
        if scenario.stop_redis:
            time.sleep(max(0.0, measure_from + settings.stop_redis_after_s - time.time()))
            result.redis_stop_began_at = time.time()
            compose("stop", "redis")
            result.redis_stopped_at = time.time()
            logger.info("redis_stopped after_s=%.1f", result.redis_stopped_at - measure_from)
        process.wait(timeout=max(1.0, t_first + total_s - time.time()) + LOCUST_EXIT_GRACE_S)
        after = metrics_snapshot()
        logger.info("api_counters_after %s", after)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=LOCUST_EXIT_GRACE_S)
        if scenario.stop_redis:
            ensure_redis_up()
    (out_dir / f"api-{scenario.key}.log").write_text(
        compose("logs", "--no-color", "api", check=False), encoding="utf-8"
    )
    result.api_delta = metrics_delta(before, after)

    everything = read_samples(samples_file)
    window = everything[
        (everything["start_epoch"] >= measure_from)
        & (everything["start_epoch"] < measure_from + settings.duration_s)
    ]
    result.samples = window
    stats = out_dir / f"locust-{scenario.key}_stats.csv"
    if stats.is_file():
        with stats.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("Name") == "Aggregated":
                    result.locust_requests = int(row["Request Count"])
                    result.locust_failures = int(row["Failure Count"])
    logger.info("scenario_done key=%s requests=%d", scenario.key, len(window))
    return result


# Numbers


def summarize(samples: np.ndarray, duration_s: float) -> dict[str, Any]:
    if samples.size == 0:
        return {"requests": 0}
    latency = samples["latency_ms"]
    failed = (samples["status"] != 200) | (samples["error"] > 0)
    return {
        "requests": int(samples.size),
        "rps": samples.size / duration_s,
        "p50": float(np.percentile(latency, 50)),
        "p95": float(np.percentile(latency, 95)),
        "p99": float(np.percentile(latency, 99)),
        "failures": int(failed.sum()),
        "cached_share": float(samples["cached"].mean()),
        "degraded_share": float(samples["degraded"].mean()),
        "repeat_share": float(samples["repeat"].mean()),
    }


def split_at_redis_stop(result: Result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(before the stop command, while it ran, after it returned) for scenario C."""
    assert result.redis_stop_began_at is not None and result.redis_stopped_at is not None
    ts = result.samples["start_epoch"]
    before = result.samples[ts < result.redis_stop_began_at]
    during = result.samples[(ts >= result.redis_stop_began_at) & (ts < result.redis_stopped_at)]
    after = result.samples[ts >= result.redis_stopped_at]
    return before, during, after


# Report


def hardware_summary() -> dict[str, str]:
    info = {
        "OS": f"{platform.system()} {platform.release()} ({platform.version()})",
        "CPU": platform.processor() or platform.machine(),
        "CPU threads": str(os.cpu_count()),
        "Python": platform.python_version(),
    }
    try:
        import psutil

        info["RAM"] = f"{psutil.virtual_memory().total / 2**30:.1f} GiB"
        info["CPU cores (physical)"] = str(psutil.cpu_count(logical=False))
    except ImportError:
        pass
    if platform.system() == "Windows":
        name = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if name:
            info["CPU"] = name
    docker = subprocess.run(
        ["docker", "info", "--format", "{{.ServerVersion}}, {{.NCPU}} CPUs, {{.MemTotal}} bytes"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if docker:
        version, cpus, memory = (part.strip() for part in docker.split(","))
        gib = int(memory.split()[0]) / 2**30
        info["Docker engine"] = f"{version}, {cpus}, {gib:.1f} GiB available to containers"
    return info


def _row(label: str, s: dict[str, Any]) -> str:
    if not s.get("requests"):
        return f"| {label} | 0 | | | | | | | |"
    return (
        f"| {label} | {s['requests']} | {s['rps']:.1f} | {s['p50']:.1f} | {s['p95']:.1f} | "
        f"{s['p99']:.1f} | {s['failures']} | {s['cached_share']:.1%} | {s['degraded_share']:.1%} |"
    )


def write_report(
    results: list[Result], settings: Settings, cfg: Config, started: datetime, path: Path
) -> list[str]:
    """Write the Markdown report; return the list of failed checks (empty when all passed)."""
    by_key = {r.scenario.key: r for r in results}
    health = http_json("/readyz") or {}
    lines = [
        f"# Load test, {started:%Y-%m-%d %H:%M} UTC",
        "",
        "All numbers below were produced by `loadtest/run.py` in one run, none edited by hand.",
        "",
        "## Setup",
        "",
        "| | |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in hardware_summary().items()]
    lines += [
        f"| Model served | {health.get('model_version')} ({health.get('data_source')} data) |",
        f"| Traffic | validation-period rows of the {cfg.data_source} data, "
        f"{settings.repeat_ratio:.0%} of requests repeat one of the last 200 requests unchanged |",
        f"| Load | {settings.users} users, each sending about "
        f"{settings.target_rps / settings.users:g} requests per second at random intervals "
        f"({settings.target_rps:g} per second offered in total), spawn rate "
        f"{settings.spawn_rate}/s, {settings.warmup_s} s warm-up (not counted) + "
        f"{settings.duration_s} s measured per scenario |",
        f"| API | 1 uvicorn worker in Docker, Redis timeout {cfg.redis_timeout_ms} ms, "
        f"inference budget {cfg.inference_timeout_ms} ms, cache TTL {cfg.cache_ttl_seconds} s |",
        "| Where | Locust, the API container and Redis all run on this one machine, so they "
        "compete for the same CPU |",
        "",
        "## Results",
        "",
        "Latency is the time Locust measured per `POST /score` (milliseconds), including the "
        "local network hop. RPS is requests per second during the measured window.",
        "",
        "| Scenario | Requests | RPS | p50 | p95 | p99 | Failed | Cache hits | Degraded |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            _row(
                f"{result.scenario.key}: {result.scenario.title}",
                summarize(result.samples, settings.duration_s),
            )
        )
    checks: list[str] = []
    c = by_key.get("C")
    if c is not None and c.redis_stopped_at is not None:
        before, during, after = split_at_redis_stop(c)
        lines += [
            "",
            "### Scenario C, split at the moment Redis was stopped",
            "",
            "| Part | Requests | RPS | p50 | p95 | p99 | Failed | Cache hits | Degraded |",
            "|---|---|---|---|---|---|---|---|---|",
            _row(
                "before the stop",
                summarize(
                    before, max(1e-9, c.redis_stop_began_at - c.samples["start_epoch"].min())
                ),
            ),
            _row(
                "while `docker compose stop` ran",
                summarize(during, max(1e-9, c.redis_stopped_at - c.redis_stop_began_at)),
            ),
            _row(
                "after Redis was down",
                summarize(after, max(1e-9, c.samples["start_epoch"].max() - c.redis_stopped_at)),
            ),
        ]
        after_stats = summarize(after, 1.0)
        baseline = {
            r.scenario.key: summarize(r.samples, settings.duration_s)
            for r in results
            if not r.scenario.stop_redis
        }
        baseline_rates = [s["failures"] / s["requests"] for s in baseline.values() if s["requests"]]
        allowed_rate = max(SHED_RATE_FLOOR, SHED_RATE_FACTOR * max(baseline_rates, default=0.0))
        if not after_stats.get("requests"):
            checks.append("Scenario C: no requests were sent after Redis stopped")
        else:
            answered = after[after["status"] == 200]
            other = after[(after["status"] != 200) & (after["status"] != SHED_STATUS)]
            shed = int((after["status"] == SHED_STATUS).sum())
            if other.size:
                checks.append(
                    f"Scenario C: {other.size} requests after the stop failed with something "
                    f"other than {SHED_STATUS} (status codes {sorted(set(other['status']))}); "
                    "expected none"
                )
            if answered.size and answered["degraded"].mean() < 1.0:
                checks.append(
                    f"Scenario C: only {answered['degraded'].mean():.1%} of the answers after "
                    "the stop were degraded; expected 100%"
                )
            if shed / after.size > allowed_rate:
                checks.append(
                    f"Scenario C: {shed} of {after.size} requests after the stop got "
                    f"{SHED_STATUS}, more than the {allowed_rate:.1%} allowed"
                )
        seen_degraded = int(c.samples["degraded"].sum())
        api_degraded = c.api_delta["degraded_requests"]
        if abs(api_degraded - seen_degraded) > max(5, 0.02 * seen_degraded):
            checks.append(
                f"Scenario C: the API counted {api_degraded} degraded responses but Locust saw "
                f"{seen_degraded}"
            )
        other_errors = {s: n for s, n in c.api_delta["errors_by_status"].items() if s != "503"}
        if other_errors:
            checks.append(f"Scenario C: the API counted errors other than 503: {other_errors}")
        baseline_text = ", ".join(f"{k}: {v['failures']}" for k, v in baseline.items())
        c_summary = summarize(c.samples, settings.duration_s)
        redis_notes = [
            f"- API counters: {api_degraded} degraded responses counted by the API, "
            f"{seen_degraded} seen by Locust.",
            f"- Failed requests: {c_summary['failures']} in the whole window, "
            f"{summarize(before, 1.0).get('failures', 0)} before the stop, "
            f"{summarize(during, 1.0).get('failures', 0)} while the stop command ran, "
            f"{after_stats.get('failures', 0)} after Redis was down. The scenarios without a Redis "
            f"outage had {baseline_text}. These are "
            "`503` answers, sent when a request waited longer than the "
            f"{cfg.inference_timeout_ms} ms inference budget for the single scoring worker "
            "(a short stall of the shared laptop), which also happens without any Redis problem.",
        ]
        lines += ["", *redis_notes]
    lines += [
        "",
        "## API counters during the measured window (`GET /metrics-lite`, difference)",
        "",
    ]
    lines += [
        "| Scenario | requests | scored | cache hits | cache misses | degraded | errors |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results:
        d = result.api_delta
        lines.append(
            f"| {result.scenario.key} | {d['requests_total']} | {d['scored_requests']} | "
            f"{d['cache_hits']} | {d['cache_misses']} | {d['degraded_requests']} | "
            f"{d['errors_by_status'] or 'none'} |"
        )
    lines += [
        "",
        "Locust's own counters (whole run including warm-up): "
        + ", ".join(
            f"{r.scenario.key}: {r.locust_requests} requests, {r.locust_failures} failed"
            for r in results
        )
        + ".",
    ]
    a, b = by_key.get("A"), by_key.get("B")
    lines += ["", "## Reading the numbers", ""]
    if a is not None and b is not None and a.samples.size and b.samples.size:
        sa, sb = (
            summarize(a.samples, settings.duration_s),
            summarize(b.samples, settings.duration_s),
        )
        if sb["p95"] < sa["p95"]:
            lines.append(
                f"- Caching lowered p95 from {sa['p95']:.1f} ms (A) to {sb['p95']:.1f} ms (B) and "
                f"raised throughput from {sa['rps']:.1f} to {sb['rps']:.1f} requests per second."
            )
        else:
            lines.append(
                f"- Caching did **not** lower p95 in this run: A {sa['p95']:.1f} ms, "
                f"B {sb['p95']:.1f} ms. With only {sb['cached_share']:.0%} of requests served from "
                "the cache, the slowest requests are still cache misses, so p95 is set by them; "
                "the cache shows mainly in p50 and throughput."
            )
    if b is not None and b.samples.size:
        hits = b.samples[b.samples["cached"] == 1]["latency_ms"]
        misses = b.samples[b.samples["cached"] == 0]["latency_ms"]
        if hits.size and misses.size:
            lines.append(
                f"- In B, answers from the cache took p50 {np.percentile(hits, 50):.1f} ms "
                f"(p95 {np.percentile(hits, 95):.1f}) and scored requests p50 "
                f"{np.percentile(misses, 50):.1f} ms (p95 {np.percentile(misses, 95):.1f}); "
                f"mean latency was {a.samples['latency_ms'].mean():.1f} ms in A and "
                f"{b.samples['latency_ms'].mean():.1f} ms in B."
                if a is not None and a.samples.size
                else f"- In B, answers from the cache took p50 {np.percentile(hits, 50):.1f} ms "
                f"and scored requests p50 {np.percentile(misses, 50):.1f} ms."
            )
    lines += [
        "- The cache hit rate is bounded by the repeat share of the traffic, which is a "
        "setting of this test, not a property of real traffic.",
        "- The offered load is fixed. A user whose request is slow falls behind its pace "
        "instead of sending more, so RPS can end below the target when the API is "
        "saturated.",
        "- The model, features and Redis are the same in every scenario; only "
        "`CACHE_ENABLED` and the Redis outage differ.",
        "- One run on one machine. Treat differences of a few milliseconds as noise.",
    ]
    if checks:
        lines += ["", "## Failed checks", ""] + [f"- {text}" for text in checks]
    else:
        lines += [
            "",
            "## Checks",
            "",
            "- Scenario C: every answer after Redis was down was `degraded: true`, nothing failed "
            "with a status other than 503, the 503 rate stayed in line with scenarios A and B, "
            "and the API's degraded counter matches what Locust saw.",
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--users", type=int, default=DEFAULT_USERS)
    parser.add_argument("--spawn-rate", type=int, default=DEFAULT_SPAWN_RATE)
    parser.add_argument(
        "--target-rps",
        type=float,
        default=DEFAULT_TARGET_RPS,
        help="requests per second offered by all users together",
    )
    parser.add_argument("--duration", type=int, default=DEFAULT_DURATION_S, help="measured seconds")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP_S, help="seconds not counted")
    parser.add_argument(
        "--stop-redis-after",
        type=int,
        default=DEFAULT_STOP_REDIS_AFTER_S,
        help="scenario C: seconds into the measured window",
    )
    parser.add_argument("--repeat-ratio", type=float, default=DEFAULT_REPEAT_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument("--scenarios", default="ABC", help="which scenarios to run, e.g. AB")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    settings = Settings(
        args.users,
        args.spawn_rate,
        args.target_rps,
        args.duration,
        args.warmup,
        args.stop_redis_after,
        args.repeat_ratio,
        args.seed,
        args.pool_size,
    )
    chosen = [s for s in SCENARIOS if s.key in args.scenarios.upper()]
    if any(s.stop_redis for s in chosen) and not (
        0 < settings.stop_redis_after_s < settings.duration_s
    ):
        parser.error("--stop-redis-after must be inside the measured window")
    cfg = load_config()
    started = datetime.now(UTC)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    out_dir = cfg.reports_dir / "loadtest" / "raw" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "building_payloads data_source=%s pool_size=%d", cfg.data_source, settings.pool_size
    )
    payloads = build_payloads(cfg, settings.pool_size, settings.seed)
    payloads_file = out_dir / "payloads.jsonl"
    write_payloads(payloads, payloads_file)

    results: list[Result] = []
    try:
        for scenario in chosen:
            results.append(run_scenario(scenario, settings, payloads_file, out_dir))
    finally:
        logger.info("restoring_stack")
        try:
            ensure_redis_up()
            recreate_api(None)
        except RuntimeError as exc:
            logger.error("restore_failed reason=%r", str(exc))
    if not results:
        return 1
    report = cfg.reports_dir / "loadtest" / f"loadtest-{stamp}.md"
    failed = write_report(results, settings, cfg, started, report)
    print(f"Report: {report}")
    for text in failed:
        print(f"FAILED CHECK: {text}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
