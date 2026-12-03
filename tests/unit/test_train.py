import logging
from pathlib import Path

import pytest

from riskplat.config import Config, SplitsConfig, load_config
from riskplat.data.synthetic import generate
from riskplat.models import registry
from riskplat.models import train as train_module
from riskplat.models.train import train_all


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, dict, Path]:
    cfg = load_config(env={}).model_copy(update={"root": tmp_path_factory.mktemp("train")})
    raw = generate()
    first = train_all(cfg, raw=raw, models_dir=cfg.models_dir / "run1")
    second = train_all(cfg, raw=raw, models_dir=cfg.models_dir / "run2")
    return first, second, cfg.models_dir


def test_v2_beats_v1_beats_base_rate_on_validation(two_runs) -> None:
    first, _, _ = two_runs
    v1 = first["v1"]["metrics"]["val"]
    v2 = first["v2"]["metrics"]["val"]
    assert v2["pr_auc"] > v1["pr_auc"] > v1["fraud_rate"]
    assert v1["pr_auc"] > 2 * v1["fraud_rate"]


def test_training_is_deterministic(two_runs) -> None:
    first, second, _ = two_runs
    for version in ("v1", "v2"):
        assert first[version]["metrics"] == second[version]["metrics"]
    assert first["v2"]["best_iteration"] == second["v2"]["best_iteration"]


def test_current_points_at_v1_after_training(two_runs) -> None:
    _, _, models_dir = two_runs
    assert registry.get_current(models_dir / "run1") == "v1"


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory: pytest.TempPathFactory) -> Config:
    splits = SplitsConfig(
        train_start=0, train_end=9, val_start=10, val_end=14, test_start=15, test_end=19
    )
    root = tmp_path_factory.mktemp("small_train")
    return load_config(env={}).model_copy(update={"root": root, "splits": splits})


def test_early_stopping_decides_the_number_of_trees(small_cfg: Config, caplog) -> None:
    raw = generate(n_days=20, rows_per_day=200, seed=4)
    with caplog.at_level(logging.WARNING, logger=train_module.logger.name):
        result = train_all(small_cfg, raw=raw, models_dir=small_cfg.models_dir / "free")
    v2 = result["v2"]
    assert v2["early_stopped"] is True
    assert v2["best_iteration"] < train_module.LIGHTGBM_PARAMS["n_estimators"]
    assert "early_stopping_not_reached" not in caplog.text
    assert v2["threshold_selected_on"] == "val"
    assert result["v1"]["threshold_selected_on"] == "val"


def test_warning_when_the_tree_limit_holds_training_back(
    small_cfg: Config, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    monkeypatch.setitem(train_module.LIGHTGBM_PARAMS, "n_estimators", 3)
    raw = generate(n_days=20, rows_per_day=200, seed=4)
    with caplog.at_level(logging.WARNING, logger=train_module.logger.name):
        result = train_all(small_cfg, raw=raw, models_dir=small_cfg.models_dir / "capped")
    assert result["v2"]["early_stopped"] is False
    assert result["v2"]["best_iteration"] == 3
    assert "early_stopping_not_reached" in caplog.text
