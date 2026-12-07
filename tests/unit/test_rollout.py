"""Rollout: stable card routing, shadow logging, hot reload and rollback without a restart."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from tests.conftest import SmallWorld

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")
from fastapi.testclient import TestClient  # noqa: E402

from riskplat.config import DEFAULT_CONFIG_PATH, Config, load_config  # noqa: E402
from riskplat.features import compute_features  # noqa: E402
from riskplat.models.registry import get_current, set_current  # noqa: E402
from riskplat.serving import rollout as rollout_module  # noqa: E402
from riskplat.serving import service as service_module  # noqa: E402
from riskplat.serving.app import create_app  # noqa: E402
from riskplat.serving.rollout import (  # noqa: E402
    Rollout,
    RolloutState,
    ShadowLog,
    canary_bucket,
)
from riskplat.serving.schemas import payload_from_row  # noqa: E402
from riskplat.serving.scorer import Scorer  # noqa: E402

LOCAL = ("127.0.0.1", 50_000)


# Helpers


def stub(version: str) -> Any:
    return SimpleNamespace(version=version)


def state(mode: str, percent: int = 10) -> RolloutState:
    return RolloutState(stub("v1"), stub("v2"), mode, percent)  # type: ignore[arg-type]


class Deployment:
    """A throw-away repository root: ``config/default.yaml``, a private copy of the trained
    models, and helpers to change them the way an operator would."""

    def __init__(self, root: Path, world: SmallWorld) -> None:
        self.root = root
        shutil.copytree(world.models_dir, root / "models")
        (root / "reports").mkdir()
        self.config_path = root / "config" / "default.yaml"
        self.config_path.parent.mkdir()
        self._base = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        self._base["reload_seconds"] = 1
        self.configure()

    def configure(self, **rollout: Any) -> None:
        settings = {"stable": "v1", "challenger": "v2", "mode": "off", "canary_percent": 10}
        settings.update(rollout)
        data = {**self._base, "rollout": settings}
        self.config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    def set_current(self, version: str) -> None:
        set_current(version, self.root / "models")

    def load_config(self) -> Config:
        return load_config(self.config_path, env={})

    @property
    def shadow_log(self) -> Path:
        return self.root / "reports" / "shadow" / "shadow_log.jsonl"

    def read_shadow_log(self) -> list[dict[str, Any]]:
        if not self.shadow_log.is_file():
            return []
        return [json.loads(line) for line in self.shadow_log.read_text("utf-8").splitlines()]


@pytest.fixture
def deployment(tmp_path: Path, small_world: SmallWorld) -> Deployment:
    return Deployment(tmp_path, small_world)


@pytest.fixture
def make_client(deployment: Deployment, fake_redis: Any) -> Iterator[Callable[..., TestClient]]:
    opened: list[TestClient] = []

    def build(**kwargs: Any) -> TestClient:
        app = create_app(
            deployment.load_config(),
            redis_client=fake_redis,
            config_loader=deployment.load_config,
            **kwargs,
        )
        client = TestClient(app, client=LOCAL)
        client.__enter__()
        opened.append(client)
        return client

    yield build
    for client in opened:
        client.__exit__(None, None, None)


def distinct_card_payloads(world: SmallWorld, n: int) -> list[dict[str, Any]]:
    """``n`` payloads that belong to ``n`` different cards."""
    uids = compute_features(world.raw)["card_uid"]
    first_rows = uids.drop_duplicates().index[:n]
    assert len(first_rows) == n
    return [payload_from_row(world.raw.loc[i]) for i in first_rows]


def versions_of(client: TestClient, payloads: list[dict[str, Any]]) -> list[str]:
    out = []
    for payload in payloads:
        response = client.post("/score", json=payload)
        assert response.status_code == 200, response.text
        out.append(response.json()["model_version"])
    return out


def wait_for(condition: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


# Canary routing


def test_request_card_id_equals_the_feature_module_card_id(small_world: SmallWorld) -> None:
    """Routing uses the card id before any DataFrame exists; it must be the batch card id."""
    from riskplat.features import make_card_uid
    from riskplat.serving.schemas import ScoreRequest

    raw = small_world.raw
    expected = make_card_uid(raw)
    for position in range(0, len(raw), 37):
        request = ScoreRequest.model_validate(payload_from_row(raw.iloc[position]))
        assert Scorer.card_uid(request) == expected.iloc[position]


def test_bucket_is_sha256_modulo_100() -> None:
    uid = "13926_361_visa_315"
    assert canary_bucket(uid) == int(hashlib.sha256(uid.encode()).hexdigest(), 16) % 100
    assert 0 <= canary_bucket("") < 100


@pytest.mark.parametrize("percent", [1, 10, 25, 50, 90])
def test_canary_share_over_10k_cards_is_within_two_points(percent: int) -> None:
    canary = state("canary", percent)
    cards = [f"card-{n}" for n in range(10_000)]
    share = 100 * sum(canary.choose_model(c) == "v2" for c in cards) / len(cards)
    assert abs(share - percent) <= 2.0


def test_canary_share_on_realistic_card_ids() -> None:
    canary = state("canary", 10)
    cards = [f"{card1}_{card2}.0_visa_{addr}" for card1 in range(100) for card2 in range(10)
             for addr in (315, 204, 299, 325, 441, 330, 387, 264, 204.5, 100)]  # fmt: skip
    assert len(set(cards)) == 10_000
    share = 100 * sum(canary.choose_model(c) == "v2" for c in cards) / len(cards)
    assert abs(share - 10) <= 2.0


def test_same_card_always_gets_the_same_model() -> None:
    first = state("canary", 30)
    second = state("canary", 30)  # a different object, as after a reload
    for n in range(500):
        uid = f"card-{n}"
        answers = {first.choose_model(uid) for _ in range(5)} | {second.choose_model(uid)}
        assert len(answers) == 1


def test_canary_is_monotone_in_the_percent() -> None:
    """Raising the percent only moves more cards to the challenger, never back."""
    low, high = state("canary", 10), state("canary", 40)
    for n in range(2000):
        uid = f"card-{n}"
        if low.choose_model(uid) == "v2":
            assert high.choose_model(uid) == "v2"


def test_percent_zero_and_hundred_are_all_or_nothing() -> None:
    cards = [f"card-{n}" for n in range(300)]
    assert {state("canary", 0).choose_model(c) for c in cards} == {"v1"}
    assert {state("canary", 100).choose_model(c) for c in cards} == {"v2"}


def test_off_and_shadow_always_answer_with_the_stable_model() -> None:
    for mode in ("off", "shadow"):
        assert {state(mode, 100).choose_model(f"card-{n}") for n in range(200)} == {"v1"}


def test_route_has_a_shadow_model_only_in_shadow_mode() -> None:
    assert state("off").route("c").shadow is None
    assert state("canary", 100).route("c").shadow is None
    shadow = state("shadow").route("c")
    assert shadow.primary.version == "v1"
    assert shadow.shadow is not None
    assert shadow.shadow.version == "v2"


# Shadow mode


def test_shadow_never_changes_the_response_and_writes_the_log(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    payloads = distinct_card_payloads(small_world, 12)
    deployment.configure(mode="off")
    with_off = make_client()
    expected = [with_off.post("/score", json=p).json() for p in payloads]

    deployment.configure(mode="shadow")
    deployment.shadow_log.parent.mkdir(parents=True, exist_ok=True)
    shadowed = make_client()
    assert shadowed.get("/readyz").json()["rollout"]["mode"] == "shadow"
    shadowed.app.state.service.cache.enabled = False  # a fresh miss for every request
    actual = [shadowed.post("/score", json=p).json() for p in payloads]

    for before, after in zip(expected, actual, strict=True):
        assert after["model_version"] == "v1"
        assert after["score"] == before["score"]
        assert after["decision"] == before["decision"]
        assert set(after) == set(before)
    assert wait_for(lambda: len(deployment.read_shadow_log()) == len(payloads))


def test_shadow_log_records_both_scores(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    deployment.configure(mode="shadow")
    client = make_client()
    payload = distinct_card_payloads(small_world, 1)[0]
    answer = client.post("/score", json=payload).json()
    assert wait_for(lambda: len(deployment.read_shadow_log()) == 1)
    (record,) = deployment.read_shadow_log()
    assert set(record) == {
        "ts",
        "transaction_id",
        "stable_version",
        "stable_score",
        "challenger_version",
        "challenger_score",
    }
    assert record["transaction_id"] == payload["transaction_id"]
    assert (record["stable_version"], record["challenger_version"]) == ("v1", "v2")
    assert record["stable_score"] == answer["score"]
    assert 0.0 <= record["challenger_score"] <= 1.0
    cfg = deployment.load_config()
    from riskplat.serving.schemas import ScoreRequest

    v2 = Scorer.load(cfg, "v2")
    request = ScoreRequest.model_validate(payload)
    assert record["challenger_score"] == pytest.approx(v2.score(request, {}).score, abs=1e-12)
    assert record["ts"].endswith("+00:00")


def test_a_cached_answer_is_not_shadow_scored(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    deployment.configure(mode="shadow")
    client = make_client()
    payload = distinct_card_payloads(small_world, 1)[0]
    first = client.post("/score", json=payload).json()
    assert wait_for(lambda: len(deployment.read_shadow_log()) == 1)
    second = client.post("/score", json=payload).json()
    assert second["cached"] is True
    assert second["score"] == first["score"]
    time.sleep(0.3)
    assert len(deployment.read_shadow_log()) == 1


def test_an_unwritable_shadow_log_does_not_fail_requests(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    deployment.configure(mode="shadow")
    blocker = deployment.root / "reports" / "shadow"
    blocker.write_text("this is a file, so the log folder cannot be created", encoding="utf-8")
    client = make_client()
    payloads = distinct_card_payloads(small_world, 3)
    assert versions_of(client, payloads) == ["v1"] * 3
    assert wait_for(lambda: client.get("/metrics-lite").json()["shadow"]["failed"] == 3)
    assert client.get("/metrics-lite").json()["shadow"]["logged"] == 0


def test_a_failing_challenger_does_not_fail_requests(
    deployment: Deployment,
    make_client: Callable[..., TestClient],
    small_world: SmallWorld,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment.configure(mode="shadow")
    client = make_client()

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("challenger exploded")

    challenger = client.app.state.service.rollout.state.challenger
    monkeypatch.setattr(challenger, "score", boom)
    payloads = distinct_card_payloads(small_world, 3)
    assert versions_of(client, payloads) == ["v1"] * 3
    assert wait_for(lambda: client.get("/metrics-lite").json()["shadow"]["failed"] == 3)
    assert deployment.read_shadow_log() == []


def test_a_backlog_of_shadow_work_is_dropped_and_counted(
    deployment: Deployment,
    make_client: Callable[..., TestClient],
    small_world: SmallWorld,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(service_module, "SHADOW_MAX_PENDING", 0)
    deployment.configure(mode="shadow")
    client = make_client()
    assert versions_of(client, distinct_card_payloads(small_world, 2)) == ["v1", "v1"]
    assert client.get("/metrics-lite").json()["shadow"]["dropped"] == 2
    assert deployment.read_shadow_log() == []


def test_shadow_log_survives_concurrent_writers(tmp_path: Path) -> None:
    import threading

    log = ShadowLog(tmp_path / "x" / "log.jsonl")

    def write(start: int) -> None:
        for n in range(start, start + 50):
            assert log.append(n, "v1", 0.1, "v2", 0.2)

    threads = [threading.Thread(target=write, args=(k * 50,)) for k in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lines = (tmp_path / "x" / "log.jsonl").read_text("utf-8").splitlines()
    assert sorted(json.loads(line)["transaction_id"] for line in lines) == list(range(200))


# Hot reload and rollback


def test_canary_serves_both_models_and_a_card_keeps_its_model(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    deployment.configure(mode="canary", canary_percent=50)
    client = make_client()
    payloads = distinct_card_payloads(small_world, 40)
    first = versions_of(client, payloads)
    assert set(first) == {"v1", "v2"}
    assert versions_of(client, payloads) == first  # same card, same model (second pass is cached)
    rollout_state = client.app.state.service.rollout.state
    assert rollout_state.stable.version == "v1"
    assert rollout_state.challenger.version == "v2"  # both held in memory
    assert rollout_state.stable is not rollout_state.challenger


def test_canary_answers_match_the_hash_rule(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    from riskplat.serving.schemas import ScoreRequest

    deployment.configure(mode="canary", canary_percent=30)
    client = make_client()
    payloads = distinct_card_payloads(small_world, 40)
    answered = versions_of(client, payloads)
    for payload, version in zip(payloads, answered, strict=True):
        uid = Scorer.card_uid(ScoreRequest.model_validate(payload))
        assert version == ("v2" if canary_bucket(uid) < 30 else "v1")


def test_rollback_to_off_and_previous_current_without_restart(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    # v2 was promoted (CURRENT=v2) and v1 runs as the canary on half of the cards.
    deployment.set_current("v2")
    deployment.configure(stable="v2", challenger="v1", mode="canary", canary_percent=50)
    client = make_client()
    payloads = distinct_card_payloads(small_world, 40)
    assert set(versions_of(client, payloads)) == {"v1", "v2"}
    assert client.get("/readyz").json()["model_version"] == "v2"

    # Rollback: config to off, CURRENT back to v1. Nothing is restarted.
    deployment.configure(stable="v2", challenger="v1", mode="off", canary_percent=50)
    deployment.set_current("v1")
    reply = client.post("/admin/reload")
    assert reply.status_code == 200
    # `changed` is not asserted: the 1 s reload timer may have applied the change first.

    assert set(versions_of(client, payloads)) == {"v1"}
    ready = client.get("/readyz").json()
    assert ready["model_version"] == "v1"
    assert ready["rollout"]["mode"] == "off"
    assert ready["rollout"]["challenger"] is None


def test_rollback_happens_on_its_own_when_the_timer_fires(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    deployment.configure(mode="canary", canary_percent=100)
    client = make_client()
    payloads = distinct_card_payloads(small_world, 8)
    assert set(versions_of(client, payloads)) == {"v2"}

    deployment.configure(mode="off")  # reload_seconds is 1 in the test config
    assert wait_for(lambda: client.get("/readyz").json()["rollout"]["mode"] == "off", timeout=15)
    assert set(versions_of(client, payloads)) == {"v1"}


def test_promotion_by_current_pointer(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    client = make_client()
    payloads = distinct_card_payloads(small_world, 5)
    assert set(versions_of(client, payloads)) == {"v1"}
    deployment.set_current("v2")
    assert client.post("/admin/reload").json()["stable"] == "v2"
    assert set(versions_of(client, payloads)) == {"v2"}
    assert get_current(deployment.root / "models") == "v2"


def test_reload_without_changes_does_not_reload_models(
    deployment: Deployment, small_world: SmallWorld
) -> None:
    loads: list[str] = []

    def counting_loader(cfg: Config, version: str) -> Scorer:
        loads.append(version)
        return Scorer.load(cfg, version)

    deployment.configure(mode="canary", canary_percent=10)
    roll = Rollout(
        deployment.load_config(),
        config_loader=deployment.load_config,
        loader=counting_loader,
    )
    assert roll.reload() is True
    assert sorted(loads) == ["v1", "v2"]
    assert roll.reload() is False
    assert roll.reload() is False
    assert sorted(loads) == ["v1", "v2"]
    deployment.configure(mode="canary", canary_percent=20)
    assert roll.reload() is True
    assert sorted(loads) == ["v1", "v2"]  # only the percent changed
    deployment.configure(mode="off")
    assert roll.reload() is True
    assert roll.state.challenger is None
    assert sorted(loads) == ["v1", "v2"]


def test_off_mode_does_not_load_the_challenger(deployment: Deployment) -> None:
    loads: list[str] = []

    def counting_loader(cfg: Config, version: str) -> Scorer:
        loads.append(version)
        return Scorer.load(cfg, version)

    roll = Rollout(deployment.load_config(), loader=counting_loader)
    roll.reload()
    assert loads == ["v1"]
    assert roll.state.challenger is None


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        ({"mode": "canary", "challenger": None}, "no challenger"),
        ({"mode": "shadow", "challenger": "v1"}, "challenger equals stable"),
    ],
)
def test_a_mode_without_a_usable_challenger_falls_back_to_off(
    deployment: Deployment, settings: dict[str, Any], reason: str
) -> None:
    deployment.configure(**settings)
    roll = Rollout(deployment.load_config())
    roll.reload()
    assert roll.state is not None, reason
    assert roll.state.mode == "off"
    assert roll.state.challenger is None


def test_stable_comes_from_current_not_from_the_config(deployment: Deployment) -> None:
    deployment.set_current("v2")
    deployment.configure(stable="v1", challenger="v1", mode="off")
    roll = Rollout(deployment.load_config())
    roll.reload()
    assert roll.state.stable.version == "v2"


def test_missing_current_falls_back_to_the_configured_stable(deployment: Deployment) -> None:
    (deployment.root / "models" / "CURRENT").unlink()
    deployment.configure(stable="v2")
    roll = Rollout(deployment.load_config())
    roll.reload()
    assert roll.state.stable.version == "v2"


def test_a_broken_config_keeps_the_running_state(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    deployment.configure(mode="canary", canary_percent=100)
    client = make_client()
    payloads = distinct_card_payloads(small_world, 4)
    assert set(versions_of(client, payloads)) == {"v2"}
    deployment.config_path.write_text("rollout: [this is: not valid", encoding="utf-8")
    reply = client.post("/admin/reload")
    assert reply.status_code == 200
    assert reply.json()["changed"] is False
    assert reply.json()["mode"] == "canary"
    assert set(versions_of(client, payloads)) == {"v2"}
    assert client.app.state.service.rollout.reload_failures >= 1


def test_current_pointing_at_a_missing_model_keeps_the_running_state(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    client = make_client()
    (deployment.root / "models" / "CURRENT").write_text("v9\n", encoding="utf-8")
    reply = client.post("/admin/reload")
    assert reply.json()["changed"] is False
    assert reply.json()["stable"] == "v1"
    assert client.get("/readyz").json()["model_version"] == "v1"
    assert versions_of(client, distinct_card_payloads(small_world, 3)) == ["v1"] * 3


def test_a_challenger_that_cannot_load_leaves_the_stable_model_serving(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    deployment.configure(mode="canary", canary_percent=100, challenger="v7")
    client = make_client()
    ready = client.get("/readyz").json()
    assert ready["model_version"] == "v1"
    assert ready["rollout"]["mode"] == "off"
    assert "v7" in ready["rollout"]["note"]
    assert versions_of(client, distinct_card_payloads(small_world, 3)) == ["v1"] * 3


def test_the_app_starts_without_a_model_and_recovers_after_a_reload(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    current = deployment.root / "models" / "CURRENT"
    current.unlink()
    shutil.move(deployment.root / "models" / "v1", deployment.root / "v1_away")
    shutil.move(deployment.root / "models" / "v2", deployment.root / "v2_away")
    client = make_client()
    payload = distinct_card_payloads(small_world, 1)[0]
    assert client.get("/readyz").status_code == 503
    assert client.post("/score", json=payload).status_code == 503
    shutil.move(deployment.root / "v1_away", deployment.root / "models" / "v1")
    shutil.move(deployment.root / "v2_away", deployment.root / "models" / "v2")
    current.write_text("v1\n", encoding="utf-8")
    assert client.post("/admin/reload").json()["status"] == "ok"
    assert client.post("/score", json=payload).status_code == 200


def test_cache_entries_of_one_model_are_not_served_by_another(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    client = make_client()
    payload = distinct_card_payloads(small_world, 1)[0]
    first = client.post("/score", json=payload).json()
    deployment.set_current("v2")
    client.post("/admin/reload")
    second = client.post("/score", json=payload).json()
    assert (first["model_version"], second["model_version"]) == ("v1", "v2")
    assert second["cached"] is False


# Endpoints


def test_admin_reload_is_for_localhost_only(deployment: Deployment, fake_redis: Any) -> None:
    app = create_app(deployment.load_config(), redis_client=fake_redis)
    with TestClient(app, client=("10.1.2.3", 4000)) as remote:
        assert remote.post("/admin/reload").status_code == 403
    with TestClient(app, client=("203.0.113.9", 4000)) as remote:
        assert remote.post("/admin/reload").status_code == 403
    for host in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        with TestClient(app, client=(host, 4000)) as local:
            assert local.post("/admin/reload").status_code == 200, host


def test_admin_reload_only_accepts_post(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    assert client.get("/admin/reload").status_code == 405


def test_readyz_names_the_version_and_the_rollout(
    deployment: Deployment, make_client: Callable[..., TestClient]
) -> None:
    deployment.configure(mode="canary", canary_percent=15)
    ready = make_client().get("/readyz").json()
    assert ready["status"] == "ready"
    assert ready["model_version"] == "v1"
    assert ready["rollout"] == {
        "mode": "canary",
        "stable": "v1",
        "challenger": "v2",
        "canary_percent": 15,
        "note": None,
    }


def test_metrics_count_requests_per_model_version(
    deployment: Deployment, make_client: Callable[..., TestClient], small_world: SmallWorld
) -> None:
    deployment.configure(mode="canary", canary_percent=50)
    client = make_client()
    payloads = distinct_card_payloads(small_world, 30)
    answered = versions_of(client, payloads)
    per_version = client.get("/metrics-lite").json()["by_model_version"]
    for version in ("v1", "v2"):
        assert per_version[version]["scored"] == answered.count(version)
        assert per_version[version]["blocked"] <= per_version[version]["scored"]
        assert per_version[version]["degraded"] == 0


def test_an_injected_scorer_is_never_replaced(
    deployment: Deployment, fake_redis: Any, small_world: SmallWorld
) -> None:
    deployment.configure(mode="canary", canary_percent=100)
    pinned = Scorer.load(deployment.load_config(), "v1")
    app = create_app(deployment.load_config(), scorer=pinned, redis_client=fake_redis)
    with TestClient(app, client=LOCAL) as client:
        assert client.post("/admin/reload").json()["changed"] is False
        assert versions_of(client, distinct_card_payloads(small_world, 5)) == ["v1"] * 5


def test_the_default_shadow_log_path_is_under_reports_shadow(deployment: Deployment) -> None:
    cfg = deployment.load_config()
    assert rollout_module.shadow_log_path(cfg) == deployment.shadow_log
