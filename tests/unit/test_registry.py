import json
from pathlib import Path

import numpy as np
import pytest

from riskplat.config import Config, SplitsConfig, load_config
from riskplat.data.synthetic import generate
from riskplat.features import compute_features
from riskplat.models import registry
from riskplat.models.registry import RegistryError
from riskplat.models.train import train_all


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory: pytest.TempPathFactory) -> Config:
    splits = SplitsConfig(
        train_start=0, train_end=9, val_start=10, val_end=14, test_start=15, test_end=19
    )
    root = tmp_path_factory.mktemp("registry")
    return load_config(env={}).model_copy(update={"root": root, "splits": splits})


@pytest.fixture(scope="module")
def small_raw():
    return generate(n_days=20, rows_per_day=200, seed=4)


@pytest.fixture(scope="module")
def trained(small_cfg: Config, small_raw) -> dict:
    return train_all(small_cfg, raw=small_raw)


def test_train_writes_both_versions_and_current(small_cfg: Config, trained: dict) -> None:
    models_dir = small_cfg.models_dir
    assert registry.list_versions(models_dir) == ["v1", "v2"]
    assert registry.get_current(models_dir) == "v1"
    assert (models_dir / "CURRENT").read_text(encoding="utf-8").strip() == "v1"
    for version in ("v1", "v2"):
        for name in ("model.joblib", "encoders.joblib", "metadata.json"):
            assert (models_dir / version / name).is_file()


def test_metadata_fields(small_cfg: Config, trained: dict) -> None:
    for version, model_type in (("v1", "logistic_regression"), ("v2", "lightgbm")):
        meta = json.loads((small_cfg.models_dir / version / "metadata.json").read_text("utf-8"))
        assert meta == registry.read_metadata(version, small_cfg.models_dir)
        assert meta["version"] == version
        assert meta["model_type"] == model_type
        assert meta["train_days"] == [0, 9]
        assert meta["val_days"] == [10, 14]
        assert meta["test_days"] == [15, 19]
        assert meta["cost_ratio"] == 10
        assert meta["data_source"] == "synthetic"
        assert meta["git_sha"]
        assert meta["trained_at"]
        assert meta["features"]
        assert 0 < meta["metrics"]["val"]["pr_auc"] <= 1


def test_both_versions_load_and_score_in_unit_interval(
    small_cfg: Config, small_raw, trained: dict
) -> None:
    features = compute_features(small_raw)
    for version in ("v1", "v2"):
        bundle = registry.load_model(version, small_cfg.models_dir)
        assert bundle.version == version
        scores = bundle.score(features)
        assert scores.shape == (len(features),)
        assert np.isfinite(scores).all()
        assert scores.min() >= 0.0
        assert scores.max() <= 1.0


def test_loaded_model_scores_are_reproducible(small_cfg: Config, small_raw, trained: dict) -> None:
    features = compute_features(small_raw).iloc[:500]
    first = registry.load_model("v2", small_cfg.models_dir).score(features)
    second = registry.load_model("v2", small_cfg.models_dir).score(features)
    np.testing.assert_array_equal(first, second)


def test_list_versions_orders_numerically(tmp_path: Path) -> None:
    for name in ("v10", "v2", "v1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metadata.json").write_text("{}", encoding="utf-8")
    (tmp_path / "v3").mkdir()  # no metadata: not a version
    (tmp_path / "notes").mkdir()
    assert registry.list_versions(tmp_path) == ["v1", "v2", "v10"]
    assert registry.list_versions(tmp_path / "missing") == []


def test_set_and_get_current(tmp_path: Path) -> None:
    registry.write_metadata("v1", {"version": "v1"}, tmp_path)
    registry.write_metadata("v2", {"version": "v2"}, tmp_path)
    registry.set_current("v2", tmp_path)
    assert registry.get_current(tmp_path) == "v2"
    registry.set_current("v1", tmp_path)
    assert registry.get_current(tmp_path) == "v1"
    assert not list(tmp_path.glob("*.tmp"))


def test_errors_are_clear(tmp_path: Path) -> None:
    with pytest.raises(RegistryError, match="CURRENT"):
        registry.get_current(tmp_path)
    with pytest.raises(RegistryError, match="no such model"):
        registry.set_current("v7", tmp_path)
    with pytest.raises(RegistryError, match="make train"):
        registry.load_model("v1", tmp_path)
    (tmp_path / "CURRENT").write_text("../etc\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="invalid"):
        registry.get_current(tmp_path)


@pytest.mark.parametrize("version", ["", "1", "v", "v1/../x", "../v1", "V1", "v1 "])
def test_invalid_version_names_rejected(tmp_path: Path, version: str) -> None:
    with pytest.raises(RegistryError, match="Invalid model version"):
        registry.read_metadata(version, tmp_path)
    with pytest.raises(RegistryError, match="Invalid model version"):
        registry.save_model(version, {"model": 1, "preprocessor": 2}, {}, tmp_path)


def test_incomplete_model_folder_is_reported(tmp_path: Path) -> None:
    registry.write_metadata("v1", {"version": "v1"}, tmp_path)
    with pytest.raises(RegistryError, match="incomplete"):
        registry.load_model("v1", tmp_path)


def test_save_requires_model_and_preprocessor(tmp_path: Path) -> None:
    with pytest.raises(RegistryError, match="preprocessor"):
        registry.save_model("v1", {"model": object()}, {}, tmp_path)
