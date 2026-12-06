from datetime import date
from pathlib import Path

import pytest

from riskplat.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, ConfigError, load_config


def test_defaults_from_yaml() -> None:
    cfg = load_config(env={})
    assert cfg.data_source == "synthetic"
    assert cfg.start_date == date(2017, 12, 1)
    assert cfg.cost_ratio == 10
    assert cfg.warehouse_backend == "duckdb"
    assert (cfg.splits.train_end, cfg.splits.val_end, cfg.splits.test_end) == (119, 149, 181)
    assert cfg.redis_timeout_ms == 50
    assert cfg.cache_enabled is True
    assert cfg.rollout.mode == "off"
    assert (cfg.drift.warn_threshold, cfg.drift.critical_threshold) == (0.1, 0.25)
    assert cfg.release.parity_sample_size == 500
    assert cfg.release.pr_auc_tolerance == 0.0
    assert (cfg.release.alert_rate_min, cfg.release.alert_rate_max) == (0.001, 0.20)
    assert cfg.llm_api_key is None


def test_env_overrides_yaml_for_cost_ratio_and_backend() -> None:
    cfg = load_config(env={"COST_RATIO": "25", "WAREHOUSE_BACKEND": "bigquery"})
    assert cfg.cost_ratio == 25
    assert cfg.warehouse_backend == "bigquery"


def test_env_overrides_nested_and_bool_values() -> None:
    cfg = load_config(
        env={"ROLLOUT_MODE": "canary", "ROLLOUT_CANARY_PERCENT": "20", "CACHE_ENABLED": "false"}
    )
    assert cfg.rollout.mode == "canary"
    assert cfg.rollout.canary_percent == 20
    assert cfg.cache_enabled is False


def test_process_env_beats_dotenv_file(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("COST_RATIO=5\nBQ_DATASET=from_dotenv\n", encoding="utf-8")
    cfg = load_config(env={"COST_RATIO": "7"}, dotenv_path=dotenv)
    assert cfg.cost_ratio == 7
    assert cfg.bq_dataset == "from_dotenv"


def test_empty_values_are_ignored() -> None:
    cfg = load_config(env={"COST_RATIO": "", "GCP_PROJECT": "", "LLM_API_KEY": ""})
    assert cfg.cost_ratio == 10
    assert cfg.gcp_project is None
    assert cfg.llm_api_key is None


def test_secret_is_not_printed() -> None:
    cfg = load_config(env={"LLM_API_KEY": "sk-secret-value"})
    assert cfg.llm_api_key is not None
    assert cfg.llm_api_key.get_secret_value() == "sk-secret-value"
    assert "sk-secret-value" not in repr(cfg)


def test_invalid_backend_raises_clear_error() -> None:
    with pytest.raises(ConfigError) as info:
        load_config(env={"WAREHOUSE_BACKEND": "foo"})
    message = str(info.value)
    assert "WAREHOUSE_BACKEND" in message
    assert "foo" in message
    assert "duckdb" in message


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("COST_RATIO", "0"),
        ("COST_RATIO", "abc"),
        ("REDIS_TIMEOUT_MS", "-5"),
        ("CACHE_ENABLED", "maybe"),
        ("START_DATE", "not-a-date"),
        ("REDIS_URL", "http://localhost"),
        ("ROLLOUT_MODE", "full"),
        ("ROLLOUT_CANARY_PERCENT", "150"),
    ],
)
def test_invalid_values_name_the_variable(name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=name):
        load_config(env={name: value})


def test_inconsistent_drift_thresholds_rejected(tmp_path: Path) -> None:
    original = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    bad = original.replace("warn_threshold: 0.1", "warn_threshold: 0.5")
    assert bad != original
    path = tmp_path / "config" / "default.yaml"
    path.parent.mkdir()
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError, match="warn_threshold must be < critical_threshold"):
        load_config(path, env={})


def test_unquoted_off_in_yaml_means_off(tmp_path: Path) -> None:
    original = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    bare = original.replace('mode: "off"', "mode: off")
    assert bare != original
    path = tmp_path / "config" / "default.yaml"
    path.parent.mkdir()
    path.write_text(bare, encoding="utf-8")
    assert load_config(path, env={}).rollout.mode == "off"


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "config" / "missing.yaml", env={})


def test_derived_paths_are_absolute_under_root() -> None:
    cfg = load_config(env={})
    assert cfg.root == PROJECT_ROOT
    assert cfg.raw_dir == PROJECT_ROOT / "data" / "raw"
    assert cfg.synthetic_dir == PROJECT_ROOT / "data" / "synthetic"
    assert cfg.processed_dir == PROJECT_ROOT / "data" / "processed"
    assert cfg.warehouse_path == PROJECT_ROOT / "data" / "warehouse.duckdb"
    assert cfg.models_dir == PROJECT_ROOT / "models"
    assert cfg.reports_dir == PROJECT_ROOT / "reports"


def test_inconsistent_alert_rate_band_rejected(tmp_path: Path) -> None:
    original = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    bad = original.replace("alert_rate_min: 0.001", "alert_rate_min: 0.5")
    assert bad != original
    path = tmp_path / "config" / "default.yaml"
    path.parent.mkdir()
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError, match="alert_rate_min must be < alert_rate_max"):
        load_config(path, env={})


def test_llm_defaults_point_at_deepseek_and_the_url_is_checked() -> None:
    cfg = load_config(env={})
    assert cfg.llm_base_url == "https://api.deepseek.com/anthropic"
    assert cfg.llm_model == "deepseek-flash"
    assert cfg.llm_api_key is None
    assert cfg.agent.max_tool_calls == 6
    with pytest.raises(ConfigError, match="LLM_BASE_URL"):
        load_config(env={"LLM_BASE_URL": "ftp://example.com"})
    claude = load_config(env={"LLM_BASE_URL": "https://api.anthropic.com/", "LLM_MODEL": "m"})
    assert claude.llm_base_url == "https://api.anthropic.com"
    assert claude.llm_model == "m"
