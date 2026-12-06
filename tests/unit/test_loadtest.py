"""Load-test helpers: repeat traffic, per-scenario numbers, and the resilience checks of scenario C.

Docker, Locust and the API are not needed: samples are made up.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import SmallWorld

LOADTEST_DIR = Path(__file__).resolve().parents[2] / "loadtest"
sys.path.insert(0, str(LOADTEST_DIR))

import run as loadtest_run  # noqa: E402
import traffic  # noqa: E402

SAMPLE_DTYPE = [(name, "float64") for name in loadtest_run.SAMPLE_COLUMNS]


# traffic.py


def test_traffic_repeat_ratio_and_determinism() -> None:
    pool = [{"transaction_id": i} for i in range(5000)]
    source = traffic.TrafficSource(pool, repeat_ratio=0.3, recent_size=50, seed=7)
    drawn = [source.next() for _ in range(4000)]
    repeats = sum(is_repeat for _, is_repeat in drawn)
    assert repeats / len(drawn) == pytest.approx(0.3, abs=0.03)
    assert source.new_requests == len(drawn) - repeats
    again = traffic.TrafficSource(pool, repeat_ratio=0.3, recent_size=50, seed=7)
    assert [again.next() for _ in range(4000)] == drawn


def test_traffic_repeats_are_recent_bodies_and_new_bodies_are_unique() -> None:
    pool = [{"transaction_id": i} for i in range(1000)]
    source = traffic.TrafficSource(pool, repeat_ratio=0.5, recent_size=10, seed=1)
    recent: list[dict] = []
    seen_new: set[int] = set()
    for _ in range(500):
        body, is_repeat = source.next()
        if is_repeat:
            assert body in recent[-10:]
        else:
            assert body["transaction_id"] not in seen_new
            seen_new.add(body["transaction_id"])
            recent.append(body)
    assert not source.wrapped


def test_traffic_pool_wrap_is_reported_and_bad_input_rejected() -> None:
    source = traffic.TrafficSource([{"a": 1}, {"a": 2}], repeat_ratio=0.0)
    for _ in range(3):
        source.next()
    assert source.wrapped
    with pytest.raises(ValueError, match="empty"):
        traffic.TrafficSource([])
    with pytest.raises(ValueError, match="repeat_ratio"):
        traffic.TrafficSource([{"a": 1}], repeat_ratio=1.0)


def test_payloads_come_from_validation_days_and_round_trip(
    small_world: SmallWorld, tmp_path: Path
) -> None:
    cfg = small_world.cfg.model_copy(update={"root": tmp_path})
    from riskplat.data.synthetic import OUTPUT_FILENAME, write_parquet

    write_parquet(small_world.raw, cfg.synthetic_dir / OUTPUT_FILENAME)
    payloads = traffic.build_payloads(cfg, n=200, seed=3)
    assert len(payloads) == 200
    assert payloads == traffic.build_payloads(cfg, n=200, seed=3)
    days = {p["transaction_dt"] // 86_400 for p in payloads}
    assert min(days) >= cfg.splits.val_start and max(days) <= cfg.splits.val_end
    path = tmp_path / "payloads.jsonl"
    traffic.write_payloads(payloads, path)
    assert traffic.read_payloads(path) == payloads
    assert len(traffic.read_payload_lines(path)) == 200
    assert "isFraud" not in path.read_text(encoding="utf-8")  # the label is never sent


# run.py numbers and checks


def make_samples(rows: list[tuple[float, float, int, int, int, int, int]]) -> np.ndarray:
    return np.array(rows, dtype=SAMPLE_DTYPE)


def test_summarize_percentiles_and_shares() -> None:
    rows = [(1000.0 + i, float(i + 1), 200, i % 2, 0, 0, 0) for i in range(100)]
    rows[0] = (1000.0, 1.0, 503, 0, 0, 0, 1)
    summary = loadtest_run.summarize(make_samples(rows), duration_s=50)
    assert summary["requests"] == 100
    assert summary["rps"] == 2.0
    assert summary["p50"] == pytest.approx(50.5)
    assert summary["p95"] == pytest.approx(95.05)
    assert summary["failures"] == 1
    assert summary["cached_share"] == pytest.approx(0.5)
    assert loadtest_run.summarize(make_samples([]), duration_s=1) == {"requests": 0}


def scenario_c_result(
    *,
    failures_after: int,
    degraded_after: float,
    api_degraded: int,
    fail_every: int = 25,
    failure_status: int = 503,
):
    stop_began, stop_done = 1030.0, 1032.0
    rows = []
    for i in range(300):
        ts = 1000.0 + i * 0.2  # 60 s
        after = ts >= stop_done
        failed = after and i % fail_every == 0 and failures_after > 0
        degraded = int(after and (i % 100) < degraded_after * 100)
        rows.append((ts, 20.0, failure_status if failed else 200, 0, degraded, 0, int(failed)))
    samples = make_samples(rows)
    result = loadtest_run.Result(
        scenario=loadtest_run.SCENARIOS[2],
        samples=samples,
        locust_requests=300,
        locust_failures=int(samples["error"].sum()),
        api_delta={
            "requests_total": 300,
            "scored_requests": 300,
            "cache_hits": 0,
            "cache_misses": 300,
            "degraded_requests": api_degraded,
            "errors_by_status": {},
        },
        redis_stop_began_at=stop_began,
        redis_stopped_at=stop_done,
    )
    return result, int(samples["degraded"].sum())


def plain_result(key: str, cache: bool) -> loadtest_run.Result:
    latency = 12.0 if cache else 30.0  # a working cache makes everything faster here
    rows = [
        (1000.0 + i * 0.2, latency, 200, int(cache and i % 3 == 0), 0, 0, 0) for i in range(300)
    ]
    return loadtest_run.Result(
        scenario=next(s for s in loadtest_run.SCENARIOS if s.key == key),
        samples=make_samples(rows),
        api_delta={
            "requests_total": 300,
            "scored_requests": 300,
            "cache_hits": 100 * cache,
            "cache_misses": 300 - 100 * cache,
            "degraded_requests": 0,
            "errors_by_status": {},
        },
    )


@pytest.fixture
def report_env(monkeypatch: pytest.MonkeyPatch, small_world: SmallWorld):
    monkeypatch.setattr(loadtest_run, "hardware_summary", lambda: {"CPU": "test cpu"})
    monkeypatch.setattr(
        loadtest_run, "http_json", lambda path: {"model_version": "v1", "data_source": "synthetic"}
    )
    settings = loadtest_run.Settings(
        users=10, spawn_rate=5, target_rps=20.0, duration_s=60, warmup_s=10,
        stop_redis_after_s=20, repeat_ratio=0.3, seed=1, pool_size=100,
    )  # fmt: skip
    return small_world.cfg, settings


def write(results, report_env, tmp_path: Path) -> tuple[list[str], str]:
    cfg, settings = report_env
    path = tmp_path / "report.md"
    failed = loadtest_run.write_report(results, settings, cfg, datetime.now(UTC), path)
    return failed, path.read_text(encoding="utf-8")


def test_report_passes_when_every_request_after_the_stop_is_degraded_200(
    report_env, tmp_path: Path
) -> None:
    c, seen = scenario_c_result(failures_after=0, degraded_after=1.0, api_degraded=0)
    c.api_delta["degraded_requests"] = seen
    failed, text = write(
        [plain_result("A", False), plain_result("B", True), c], report_env, tmp_path
    )
    assert failed == []
    assert "| A: cache disabled |" in text and "| B: cache enabled |" in text
    assert "after Redis was down" in text and "100.0%" in text
    assert "answers from the cache took p50" in text
    assert "## Checks" in text and "Failed checks" not in text


def test_report_flags_other_failures_and_missing_degradation_after_the_stop(
    report_env, tmp_path: Path
) -> None:
    c, seen = scenario_c_result(
        failures_after=1, degraded_after=0.5, api_degraded=0, failure_status=0
    )
    c.api_delta["degraded_requests"] = seen
    failed, text = write(
        [plain_result("A", False), plain_result("B", True), c], report_env, tmp_path
    )
    assert any("something other than 503" in item for item in failed)
    assert any("only" in item and "degraded" in item for item in failed)
    assert "## Failed checks" in text


def test_a_few_503s_are_tolerated_but_a_burst_of_them_is_not(report_env, tmp_path: Path) -> None:
    few, seen = scenario_c_result(
        failures_after=1, degraded_after=1.0, api_degraded=0, fail_every=100
    )
    few.api_delta["degraded_requests"] = seen
    failed, _ = write(
        [plain_result("A", False), plain_result("B", True), few], report_env, tmp_path
    )
    assert failed == []  # under 2% of the requests after the stop
    many, seen = scenario_c_result(
        failures_after=1, degraded_after=1.0, api_degraded=0, fail_every=10
    )
    many.api_delta["degraded_requests"] = seen
    failed, _ = write(
        [plain_result("A", False), plain_result("B", True), many], report_env, tmp_path
    )
    assert any("got 503" in item for item in failed)


def test_report_flags_api_and_locust_counters_that_disagree(report_env, tmp_path: Path) -> None:
    c, seen = scenario_c_result(failures_after=0, degraded_after=1.0, api_degraded=0)
    c.api_delta["degraded_requests"] = seen // 2
    failed, _ = write([plain_result("A", False), plain_result("B", True), c], report_env, tmp_path)
    assert any("API counted" in item for item in failed)


def test_report_says_so_when_the_cache_does_not_lower_p95(report_env, tmp_path: Path) -> None:
    a, b = plain_result("A", False), plain_result("B", False)
    c, seen = scenario_c_result(failures_after=0, degraded_after=1.0, api_degraded=0)
    c.api_delta["degraded_requests"] = seen
    _, text = write([a, b, c], report_env, tmp_path)
    assert "did **not** lower p95" in text
    _, text = write([a, plain_result("B", True), c], report_env, tmp_path)
    assert "Caching lowered p95" in text
