from pathlib import Path

import pytest

from riskplat.config import load_config
from riskplat.data.synthetic import generate
from riskplat.models import registry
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
