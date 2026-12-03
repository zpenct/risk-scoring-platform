"""Shared fixtures. Heavy ones are session-scoped so they are built once per test run."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from riskplat.config import Config, SplitsConfig, load_config
from riskplat.data.synthetic import generate
from riskplat.models.train import train_all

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
