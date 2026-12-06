"""Shared fixtures. Heavy ones are session-scoped so they are built once per test run."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from riskplat.batch.backfill import date_range, run_backfill
from riskplat.config import DEFAULT_CONFIG_PATH, Config, SplitsConfig, load_config
from riskplat.data.synthetic import OUTPUT_FILENAME, generate, write_parquet
from riskplat.drift import monitor
from riskplat.features import compute_features
from riskplat.models.train import train_all
from riskplat.release.gate import GateContext

SMALL_SPLITS = SplitsConfig(
    train_start=0, train_end=9, val_start=10, val_end=14, test_start=15, test_end=19
)


def small_config(root: Path, **updates: object) -> Config:
    """A config rooted in ``root`` with short splits (20 days) for fast tests."""
    values = {"root": root, "splits": SMALL_SPLITS, "data_source": "synthetic", **updates}
    return load_config(env={}).model_copy(update=values)


@dataclass
class SmallWorld:
    """Synthetic data (20 days) with v1 and v2 trained on it, all inside a temp directory."""

    cfg: Config
    raw: pd.DataFrame
    models_dir: Path


@pytest.fixture(scope="session")
def small_world(tmp_path_factory: pytest.TempPathFactory) -> SmallWorld:
    cfg = small_config(tmp_path_factory.mktemp("small_world"))
    raw = generate(n_days=20, rows_per_day=300, seed=4)
    train_all(cfg, raw=raw)
    return SmallWorld(cfg=cfg, raw=raw, models_dir=cfg.models_dir)


SMALL_TEST_DAYS = date_range(date(2017, 12, 16), date(2017, 12, 20))


@pytest.fixture(scope="session")
def scored_world(small_world: SmallWorld, tmp_path_factory: pytest.TempPathFactory) -> Config:
    """``small_world`` scored with its current model (v1) over the test days 2017-12-16 to
    2017-12-20 and monitored for drift, with simulated drift on the last two days.

    It has its own data and warehouse folders and only reads the shared models folder, so tests
    must not change the models.
    """
    root = tmp_path_factory.mktemp("scored_world")
    paths = small_world.cfg.paths.model_copy(update={"models": str(small_world.models_dir)})
    drift = small_world.cfg.drift.model_copy(update={"simulate": True, "simulate_last_days": 2})
    cfg = small_world.cfg.model_copy(update={"root": root, "paths": paths, "drift": drift})
    write_parquet(small_world.raw, cfg.synthetic_dir / OUTPUT_FILENAME)
    assert run_backfill(SMALL_TEST_DAYS, cfg, retry_delay_seconds=0).ok
    assert monitor.run_all(cfg) == {}
    return cfg


@pytest.fixture(scope="session")
def server_config(
    scored_world: Config, small_world: SmallWorld, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A config file, in its own folder tree, whose paths point at ``scored_world``.

    For `python -m riskplat.mcp_server.server --config <file>` started as a subprocess.
    """
    root = tmp_path_factory.mktemp("mcp_server_config")
    settings = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    settings["data_source"] = "synthetic"
    settings["splits"] = small_world.cfg.splits.model_dump()
    settings["paths"] = {
        "data_raw": str(scored_world.raw_dir),
        "data_synthetic": str(scored_world.synthetic_dir),
        "data_processed": str(scored_world.processed_dir),
        "warehouse_file": str(scored_world.warehouse_path),
        "models": str(scored_world.models_dir),
        "reports": str(scored_world.reports_dir),
    }
    path = root / "config" / "default.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


@pytest.fixture
def make_ctx(small_world: SmallWorld) -> Callable[..., GateContext]:
    """Factory for a fresh ``GateContext`` on the small world (safe to modify in a test)."""

    def build(
        candidate: str = "v2",
        champion: str | None = "v1",
        feature_fn: Callable[..., pd.DataFrame] = compute_features,
    ) -> GateContext:
        return GateContext(
            cfg=small_world.cfg,
            candidate=candidate,
            champion=champion,
            models_dir=small_world.models_dir,
            raw=small_world.raw,
            feature_fn=feature_fn,
        )

    return build


@pytest.fixture
def batch_cfg(small_world: SmallWorld, tmp_path: Path) -> Config:
    """Config with its own data, processed and warehouse folders; shares the trained models.

    The models folder is only read, so tests must not change ``CURRENT`` or the model files.
    """
    paths = small_world.cfg.paths.model_copy(update={"models": str(small_world.models_dir)})
    config = small_world.cfg.model_copy(update={"root": tmp_path, "paths": paths})
    write_parquet(small_world.raw, config.synthetic_dir / OUTPUT_FILENAME)
    return config


@pytest.fixture
def fake_redis() -> Iterator[Any]:
    """An in-memory Redis that is empty at the start of every test."""
    fakeredis = pytest.importorskip("fakeredis")
    client = fakeredis.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True)
    yield client
    client.close()


@pytest.fixture
def redis_guard() -> Iterator[Any]:
    """The Redis deadline/circuit guard with a generous deadline (nothing is slow in tests)."""
    from riskplat.serving.redis_io import RedisGuard

    guard = RedisGuard(timeout_s=1.0)
    yield guard
    guard.close()
