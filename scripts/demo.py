"""One-command demo of the whole platform. Offline: synthetic data, DuckDB, in-memory Redis.

    make demo                      # full size: 182 days x 300 rows, about a few minutes
    make demo DEMO_ARGS=--smoke    # 20 days x 50 rows, seconds (used by the smoke test and CI)

Steps: generate data, train v1 and v2, run the release gate for v2, backfill the test days with
simulated drift (the same code path as `make backfill` without Airflow), compute drift, then
send a scripted sample of requests to the API (in-process, fake Redis) to show the cache and the
degraded path. The last line is `DEMO PASS` or `DEMO FAIL` and the exit code follows it.

The demo works in its own folder (`data/demo/`, git-ignored). It never reads `.env` or the
process environment and never touches `data/`, `models/` or `reports/` of the repository.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from riskplat.batch.backfill import date_range, dates_of_test_split, run_backfill
from riskplat.config import Config, SplitsConfig, load_config
from riskplat.data import schema
from riskplat.data.synthetic import DEFAULT_SEED, OUTPUT_FILENAME, generate, write_parquet
from riskplat.drift import monitor
from riskplat.drift.psi import STATUS_CRITICAL
from riskplat.models.registry import get_current
from riskplat.models.train import train_all
from riskplat.release.gate import GateResult, run_gate
from riskplat.warehouse import get_warehouse

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKDIR = REPO_ROOT / "data" / "demo"
WORKDIR_MARKER = ".riskplat-demo"
SECONDS_PER_DAY = 86_400
SIMULATED_FEATURE = "transaction_amt"  # the feature the simulated drift changes most

# API sample: how many transactions of each kind are sent.
API_NEW_REQUESTS = 20
API_REPEATED_REQUESTS = 10
API_DEGRADED_REQUESTS = 5
API_RECOVERY_REQUESTS = 3
REDIS_COOLDOWN_S = 1.0  # circuit breaker cooldown of the API's RedisGuard

LOADTEST_DURATION_S = 20
LOADTEST_WARMUP_S = 5
DOCKER_CHECK_TIMEOUT_S = 20

logger = logging.getLogger("demo")


@dataclass(frozen=True)
class Profile:
    """Size of the demo data."""

    name: str
    n_days: int
    rows_per_day: int
    simulate_last_days: int
    splits: SplitsConfig | None = None  # None: the splits of config/default.yaml (D12)


FULL = Profile("full", n_days=182, rows_per_day=300, simulate_last_days=7)
SMOKE = Profile(
    "smoke",
    n_days=20,
    rows_per_day=300,
    simulate_last_days=2,
    splits=SplitsConfig(
        train_start=0, train_end=9, val_start=10, val_end=14, test_start=15, test_end=19
    ),
)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class DemoResult:
    """Everything the summary prints, plus the pass/fail checks."""

    profile: Profile
    workdir: Path
    checks: list[Check] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)  # version -> metadata
    gate: GateResult | None = None
    row_counts: dict[str, int] = field(default_factory=dict)
    drift_rows: pd.DataFrame | None = None
    api_stats: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(check.ok for check in self.checks)

    def check(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append(Check(name, bool(ok), detail))


# ---------------------------------------------------------------------------------------------
# Setup


def prepare_workdir(workdir: Path) -> None:
    """Empty ``workdir`` for a fresh run. Only a folder this script made (it has the marker file)
    or an empty one is deleted, so a wrong ``--workdir`` cannot remove someone's data."""
    if workdir.exists():
        if not (workdir / WORKDIR_MARKER).is_file() and any(workdir.iterdir()):
            raise SystemExit(
                f"Refusing to use {workdir}: it is not empty and was not created by this demo "
                f"(no {WORKDIR_MARKER} file). Choose another --workdir."
            )
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    (workdir / WORKDIR_MARKER).write_text("created by scripts/demo.py\n", encoding="utf-8")


def build_config(workdir: Path, profile: Profile) -> Config:
    """Config rooted in ``workdir``. ``load_config(env={})`` ignores ``.env`` and the process
    environment, so the demo gives the same result on every machine."""
    base = load_config(env={})
    drift = base.drift.model_copy(
        update={"simulate": True, "simulate_last_days": profile.simulate_last_days}
    )
    updates: dict[str, Any] = {
        "root": workdir,
        "data_source": "synthetic",
        "warehouse_backend": "duckdb",
        "drift": drift,
        "cache_enabled": True,
        "gcp_project": None,
        "llm_api_key": None,
    }
    if profile.splits is not None:
        updates["splits"] = profile.splits
    return base.model_copy(update=updates)


def timed(result: DemoResult, name: str, label: str, step: Callable[[], Any]) -> Any:
    print(f"[{len(result.timings) + 1}/6] {label} ...", flush=True)
    started = time.perf_counter()
    value = step()
    result.timings[name] = time.perf_counter() - started
    print(f"      done in {result.timings[name]:.1f} s", flush=True)
    return value


# ---------------------------------------------------------------------------------------------
# Steps


def step_data(cfg: Config, profile: Profile, result: DemoResult) -> pd.DataFrame:
    raw = generate(n_days=profile.n_days, rows_per_day=profile.rows_per_day, seed=DEFAULT_SEED)
    write_parquet(raw, cfg.synthetic_dir / OUTPUT_FILENAME)
    result.row_counts["transactions"] = len(raw)
    result.check(
        "data generated",
        len(raw) == profile.n_days * profile.rows_per_day,
        f"{len(raw)} rows, fraud rate {raw[schema.LABEL_COLUMN].mean():.2%}, seed {DEFAULT_SEED}",
    )
    return raw


def step_train(cfg: Config, raw: pd.DataFrame, result: DemoResult) -> None:
    result.metrics = train_all(cfg, raw=raw)
    current = get_current(cfg.models_dir)
    result.check("models trained", set(result.metrics) == {"v1", "v2"}, f"CURRENT={current}")


def step_gate(cfg: Config, raw: pd.DataFrame, result: DemoResult) -> None:
    champion = get_current(cfg.models_dir)
    gate = run_gate("v2", champion, cfg, raw=raw)
    result.gate = gate
    blockers = ", ".join(c.name for c in gate.failed_blockers) or "none"
    result.check(
        "release gate v2 vs " + champion,
        gate.passed,
        f"verdict {'PASS' if gate.passed else 'FAIL'}, blockers failed: {blockers}, "
        f"warnings: {len(gate.warnings)}",
    )


def _count(wh: Any, table: str) -> int:
    return int(wh.read_sql(f"SELECT count(*) AS n FROM {table}")["n"].iloc[0])


def _partition(wh: Any, day: date) -> pd.DataFrame:
    """The day's predictions without ``scored_at`` (the time of the run)."""
    return wh.read_sql(
        "SELECT TransactionID, score, decision, model_version, threshold "
        "FROM predictions_daily WHERE score_date = $day ORDER BY TransactionID",
        {"day": day},
    )


def step_backfill(cfg: Config, raw: pd.DataFrame, result: DemoResult) -> list[date]:
    wh = get_warehouse(cfg)
    first, last = dates_of_test_split(cfg)
    days = date_range(first, last)
    outcome = run_backfill(days, cfg, retries=0, raw=raw, warehouse=wh)
    result.check(
        "backfill",
        outcome.ok,
        f"{len(outcome.succeeded)} of {len(days)} days scored ({first} to {last}), "
        f"simulated drift on the last {cfg.drift.simulate_last_days}"
        + (f"; failed: {outcome.failed}" if outcome.failed else ""),
    )
    for table in ("features_daily", "predictions_daily"):
        result.row_counts[table] = _count(wh, table)
    day_index = raw[schema.TIME_COLUMN] // SECONDS_PER_DAY
    expected = int(
        ((day_index >= cfg.splits.test_start) & (day_index <= cfg.splits.test_end)).sum()
    )
    result.check(
        "row counts",
        result.row_counts["predictions_daily"] == expected
        and result.row_counts["features_daily"] == expected,
        f"predictions_daily {result.row_counts['predictions_daily']}, features_daily "
        f"{result.row_counts['features_daily']}, test-split transactions {expected}",
    )
    # Idempotency: run the first day again; the tables must not change.
    before = _partition(wh, first)
    run_backfill([first], cfg, retries=0, raw=raw, warehouse=wh)
    same_partition = before.equals(_partition(wh, first))
    same_counts = all(
        _count(wh, table) == result.row_counts[table]
        for table in ("features_daily", "predictions_daily")
    )
    result.check(
        "idempotent rerun",
        same_partition and same_counts,
        f"{first} scored twice: partition identical={same_partition}, row counts unchanged="
        f"{same_counts}",
    )
    return days


def step_drift(cfg: Config, days: list[date], result: DemoResult) -> None:
    wh = get_warehouse(cfg)
    failed = monitor.run_all(cfg, days, wh)
    monitor.write_report(cfg, wh)
    drift = monitor.read_drift(wh)
    result.drift_rows = drift
    result.row_counts["drift_daily"] = len(drift)
    result.check(
        "drift computed",
        not failed and not drift.empty,
        f"{len(drift)} rows, failed days: {failed}",
    )
    by_day = {day: group for day, group in drift.groupby("score_date")}
    simulated = [d for d, g in by_day.items() if bool(g["simulated"].any())]
    clean = [d for d in by_day if d not in simulated]
    missed = [
        d
        for d in simulated
        if STATUS_CRITICAL != by_day[d].set_index("feature").loc[SIMULATED_FEATURE, "status"]
    ]
    result.check(
        "simulated drift flagged",
        bool(simulated) and not missed,
        f"{SIMULATED_FEATURE} is critical on {len(simulated) - len(missed)} of "
        f"{len(simulated)} simulated days (labelled simulated)",
    )
    false_alarms = [d for d in clean if (by_day[d]["status"] == STATUS_CRITICAL).any()]
    result.check(
        "clean days not critical",
        bool(clean) and not false_alarms,
        f"{len(clean) - len(false_alarms)} of {len(clean)} clean days have no critical feature"
        + (f"; critical on {[str(d) for d in false_alarms]}" if false_alarms else ""),
    )


class FlakyRedis:
    """Delegates to ``inner`` unless ``broken`` is set (a stand-in for stopping Redis)."""

    def __init__(self, inner: Any, error: type[Exception]) -> None:
        self.inner = inner
        self.error = error
        self.broken = False

    def __getattr__(self, name: str) -> Any:
        if self.broken:

            def fail(*args: Any, **kwargs: Any) -> Any:
                raise self.error("Redis is down (demo)")

            return fail
        return getattr(self.inner, name)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def step_api(cfg: Config, raw: pd.DataFrame, result: DemoResult) -> None:
    import fakeredis
    import redis
    from fastapi.testclient import TestClient

    from riskplat.serving.app import create_app
    from riskplat.serving.redis_io import RedisGuard
    from riskplat.serving.schemas import payload_from_row

    day_index = raw[schema.TIME_COLUMN] // SECONDS_PER_DAY
    test_rows = raw[day_index >= cfg.splits.test_start].sort_values(schema.TIME_COLUMN)
    needed = API_NEW_REQUESTS + API_DEGRADED_REQUESTS + API_RECOVERY_REQUESTS
    payloads = [payload_from_row(row) for _, row in test_rows.head(needed).iterrows()]
    fresh = payloads[:API_NEW_REQUESTS]
    degraded_set = payloads[API_NEW_REQUESTS : API_NEW_REQUESTS + API_DEGRADED_REQUESTS]
    recovery_set = payloads[API_NEW_REQUESTS + API_DEGRADED_REQUESTS :]

    # The guard logs a warning each time Redis fails. Here that is the point of the step, not a
    # problem, so keep the demo output clean.
    redis_log = logging.getLogger("riskplat.serving.redis_io")
    previous_level = redis_log.level
    redis_log.setLevel(logging.ERROR)

    client_redis = FlakyRedis(
        fakeredis.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True),
        redis.ConnectionError,
    )
    clock = FakeClock()
    guard = RedisGuard(timeout_s=1.0, cooldown_s=REDIS_COOLDOWN_S, clock=clock)
    app = create_app(cfg, redis_client=client_redis, redis_guard=guard)
    try:
        with TestClient(app) as client:
            ready = client.get("/readyz").json()
            first_pass = [client.post("/score", json=body) for body in fresh]
            repeats = [client.post("/score", json=body) for body in fresh[:API_REPEATED_REQUESTS]]
            invalid = client.post("/score", json={**fresh[0], "transaction_amt": "a lot"})
            client_redis.broken = True
            degraded = [client.post("/score", json=body) for body in degraded_set]
            client_redis.broken = False
            clock.now += REDIS_COOLDOWN_S + 0.5  # let the circuit breaker try Redis again
            recovered = [client.post("/score", json=body) for body in recovery_set]
            stats = client.get("/metrics-lite").json()
    finally:
        redis_log.setLevel(previous_level)
    result.api_stats = stats

    first_json = [r.json() for r in first_pass]
    repeat_json = [r.json() for r in repeats]
    all_ok = all(r.status_code == 200 for r in [*first_pass, *repeats, *degraded, *recovered])
    result.check(
        "api answers",
        ready.get("status") == "ready" and all_ok and invalid.status_code == 422,
        f"readyz={ready.get('status')} (model {ready.get('model_version')}), "
        f"{stats['requests_total']} requests, bad input -> {invalid.status_code}",
    )
    same_scores = all(
        a["score"] == b["score"] for a, b in zip(first_json, repeat_json, strict=False)
    )
    result.check(
        "cache hit",
        all(r["cached"] for r in repeat_json)
        and not any(r["cached"] for r in first_json)
        and same_scores,
        f"{sum(r['cached'] for r in repeat_json)} of {len(repeat_json)} repeated requests "
        f"answered from cache with the same score; hit rate {stats['cache_hit_rate']:.0%}",
    )
    degraded_json = [r.json() for r in degraded]
    recovered_json = [r.json() for r in recovered]
    server_errors = {k: v for k, v in stats["errors_by_status"].items() if int(k) >= 500}
    result.check(
        "redis down -> degraded, no 5xx",
        all(r["degraded"] for r in degraded_json)
        and not any(r["degraded"] for r in recovered_json)
        and not server_errors,
        f"{sum(r['degraded'] for r in degraded_json)} of {len(degraded_json)} answers flagged "
        f"degraded while Redis was down; back to normal after it returned; 5xx: "
        f"{sum(server_errors.values())}",
    )


def step_loadtest(enabled: bool, result: DemoResult) -> None:
    """Optional: the real load test needs Docker, a running stack and the loadtest extra."""
    if not enabled:
        result.notes.append("load test: skipped (opt-in: --with-loadtest, needs `make up`)")
        return
    try:
        docker = subprocess.run(
            ["docker", "info"], capture_output=True, timeout=DOCKER_CHECK_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        docker = None
    if docker is None or docker.returncode != 0:
        result.notes.append("load test: skipped (Docker is not available)")
        return
    command = [
        sys.executable,
        str(REPO_ROOT / "loadtest" / "run.py"),
        "--duration",
        str(LOADTEST_DURATION_S),
        "--warmup",
        str(LOADTEST_WARMUP_S),
    ]
    outcome = subprocess.run(command, cwd=REPO_ROOT, check=False)
    result.notes.append(
        f"load test: exit code {outcome.returncode} (report under reports/loadtest/; it uses the "
        "repository's models and Docker stack, not the demo's)"
    )


# ---------------------------------------------------------------------------------------------
# Summary


def _metric_row(version: str, meta: dict[str, Any]) -> str:
    val, test = meta["metrics"]["val"], meta["metrics"]["test"]
    return (
        f"  {version} {meta['model_type']:<20} {val['pr_auc']:>10.3f} {test['pr_auc']:>11.3f} "
        f"{meta['threshold']:>10.3f} {test['expected_cost']:>11.0f}"
    )


def render_summary(result: DemoResult) -> str:
    lines = ["", "=" * 78, f"DEMO SUMMARY ({result.profile.name} profile, offline)", "=" * 78]
    lines.append("Models (synthetic data; cost ratio FN:FP assumed 10:1)")
    lines.append(
        f"  {'':<24} {'val PR-AUC':>10} {'test PR-AUC':>11} {'threshold':>10} {'test cost':>11}"
    )
    for version in sorted(result.metrics):
        lines.append(_metric_row(version, result.metrics[version]))
    if result.gate is not None:
        gate = result.gate
        lines += [
            "",
            f"Release gate: v2 vs {gate.champion}: " + ("PASS" if gate.passed else "FAIL"),
        ]
        lines.append(
            f"  checks {len(gate.checks)}, blockers failed {len(gate.failed_blockers)}, "
            f"warnings {len(gate.warnings)}"
        )
        if gate.report_path is not None:
            lines.append(f"  report: {_display(gate.report_path)}")
    if result.row_counts:
        counts = ", ".join(f"{k} {v}" for k, v in result.row_counts.items())
        lines += ["", f"Row counts: {counts}"]
    if result.drift_rows is not None and not result.drift_rows.empty:
        drift = result.drift_rows
        worst = drift.groupby("score_date")["status"].agg(
            lambda s: STATUS_CRITICAL if (s == STATUS_CRITICAL).any() else "warn/ok"
        )
        simulated = drift.groupby("score_date")["simulated"].any()
        lines += ["", "Drift (PSI vs the training split)"]
        lines.append(
            f"  days: {len(worst)}, SIMULATED days: {int(simulated.sum())} "
            f"(critical on {int(((worst == STATUS_CRITICAL) & simulated).sum())}), clean days "
            f"critical: {int(((worst == STATUS_CRITICAL) & ~simulated).sum())}"
        )
        drift_report = result.workdir / "reports" / "drift" / "drift_summary.md"
        status_counts = drift["status"].value_counts().to_dict()
        lines.append(
            "  rows by status: " + ", ".join(f"{k} {v}" for k, v in sorted(status_counts.items()))
        )
        lines.append(f"  report: {_display(drift_report)}")
    if result.api_stats:
        stats = result.api_stats
        latency = stats["latency_ms"]
        lines += ["", "API (in-process test client, fake Redis; latencies are not a benchmark)"]
        lines.append(
            f"  requests {stats['requests_total']}, scored {stats['scored_requests']}, "
            f"cache hits {stats['cache_hits']}, misses {stats['cache_misses']}, "
            f"degraded {stats['degraded_requests']}, errors {stats['errors_by_status'] or 'none'}"
        )
        lines.append(
            f"  latency ms: p50 {latency['p50']:.1f}, p95 {latency['p95']:.1f}, "
            f"max {latency['max']:.1f}"
        )
    lines += ["", "Checks"]
    for check in result.checks:
        lines.append(f"  [{'PASS' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
    for note in result.notes:
        lines.append(f"  [note] {note}")
    total = sum(result.timings.values())
    lines += ["", f"Total time {total:.0f} s. Work folder: {result.workdir}"]
    failed = [c for c in result.checks if not c.ok]
    lines.append(
        "DEMO PASS"
        if result.ok
        else f"DEMO FAIL ({len(failed)} of {len(result.checks)} checks failed)"
    )
    return "\n".join(lines)


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------------------------
# Entry point


def run_demo(
    profile: Profile = FULL, workdir: Path = DEFAULT_WORKDIR, *, with_loadtest: bool = False
) -> DemoResult:
    """Run every step in ``workdir`` (emptied first). Returns the result; never raises for a
    failed check, only for a crash in a step (the traceback then shows which one)."""
    prepare_workdir(workdir)
    cfg = build_config(workdir, profile)
    result = DemoResult(profile=profile, workdir=workdir)
    raw = timed(result, "data", "generate synthetic data", lambda: step_data(cfg, profile, result))
    timed(
        result,
        "train",
        "train v1 (logistic) and v2 (LightGBM)",
        lambda: step_train(cfg, raw, result),
    )
    timed(result, "gate", "release gate for v2", lambda: step_gate(cfg, raw, result))
    days = timed(
        result,
        "backfill",
        "batch backfill over the test days (DuckDB, simulated drift)",
        lambda: step_backfill(cfg, raw, result),
    )
    timed(result, "drift", "drift monitor", lambda: step_drift(cfg, days, result))
    timed(
        result, "api", "API sample (cache and degraded paths)", lambda: step_api(cfg, raw, result)
    )
    step_loadtest(with_loadtest, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline end-to-end demo of the platform.")
    parser.add_argument("--smoke", action="store_true", help="tiny dataset (20 days, 50 rows/day)")
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR, help="default data/demo")
    parser.add_argument(
        "--with-loadtest", action="store_true", help="also run `loadtest/run.py` if Docker is up"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    try:
        import fakeredis  # noqa: F401
        import fastapi  # noqa: F401
        import httpx2  # noqa: F401
    except ImportError as exc:
        print(f"Missing package ({exc.name}). Run `make setup` first.", file=sys.stderr)
        return 1
    result = run_demo(
        SMOKE if args.smoke else FULL, args.workdir.resolve(), with_loadtest=args.with_loadtest
    )
    print(render_summary(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
