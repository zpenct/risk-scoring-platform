"""Typed configuration.

Precedence, lowest to highest: ``config/default.yaml``, ``.env`` file, process environment.
Environment variable names are listed in ``ENV_VARS`` and in docs/ARCHITECTURE.md section 11.
Empty environment values (for example ``GCP_PROJECT=`` copied from ``.env.example``) are ignored.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

# Environment variable name -> location in the config tree.
ENV_VARS: dict[str, tuple[str, ...]] = {
    "DATA_SOURCE": ("data_source",),
    "START_DATE": ("start_date",),
    "WAREHOUSE_BACKEND": ("warehouse_backend",),
    "GCP_PROJECT": ("gcp_project",),
    "BQ_DATASET": ("bq_dataset",),
    "GOOGLE_APPLICATION_CREDENTIALS": ("google_application_credentials",),
    "REDIS_URL": ("redis_url",),
    "REDIS_TIMEOUT_MS": ("redis_timeout_ms",),
    "CACHE_ENABLED": ("cache_enabled",),
    "CACHE_TTL_SECONDS": ("cache_ttl_seconds",),
    "INFERENCE_TIMEOUT_MS": ("inference_timeout_ms",),
    "RELOAD_SECONDS": ("reload_seconds",),
    "COST_RATIO": ("cost_ratio",),
    "ROLLOUT_STABLE": ("rollout", "stable"),
    "ROLLOUT_CHALLENGER": ("rollout", "challenger"),
    "ROLLOUT_MODE": ("rollout", "mode"),
    "ROLLOUT_CANARY_PERCENT": ("rollout", "canary_percent"),
    "SIMULATE_DRIFT": ("drift", "simulate"),
    "LLM_API_KEY": ("llm_api_key",),
    "LLM_BASE_URL": ("llm_base_url",),
    "LLM_MODEL": ("llm_model",),
}

_SECRET_LOCATIONS = {("llm_api_key",)}


class ConfigError(ValueError):
    """Raised when the configuration cannot be loaded or is invalid."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitsConfig(_Section):
    """Inclusive day_index ranges for the time-based split."""

    train_start: int = Field(ge=0)
    train_end: int = Field(ge=0)
    val_start: int = Field(ge=0)
    val_end: int = Field(ge=0)
    test_start: int = Field(ge=0)
    test_end: int = Field(ge=0)

    @model_validator(mode="after")
    def _contiguous_and_ordered(self) -> SplitsConfig:
        if self.train_end < self.train_start:
            raise ValueError("train_end must be >= train_start")
        if self.val_start != self.train_end + 1:
            raise ValueError("val_start must equal train_end + 1 (no gap, no overlap)")
        if self.val_end < self.val_start:
            raise ValueError("val_end must be >= val_start")
        if self.test_start != self.val_end + 1:
            raise ValueError("test_start must equal val_end + 1 (no gap, no overlap)")
        if self.test_end < self.test_start:
            raise ValueError("test_end must be >= test_start")
        return self


class RolloutConfig(_Section):
    stable: str = Field(min_length=1)
    challenger: str | None = None
    mode: Literal["off", "shadow", "canary"]
    canary_percent: int = Field(ge=0, le=100)

    @field_validator("mode", mode="before")
    @classmethod
    def _yaml_bare_off(cls, value: object) -> object:
        # YAML 1.1 reads an unquoted `off` as the boolean False.
        return "off" if value is False else value


class DriftConfig(_Section):
    warn_threshold: float = Field(gt=0)
    critical_threshold: float = Field(gt=0)
    simulate: bool
    simulate_last_days: int = Field(ge=1)
    simulate_amount_factor: float = Field(gt=0)

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> DriftConfig:
        if self.warn_threshold >= self.critical_threshold:
            raise ValueError("warn_threshold must be < critical_threshold")
        return self


class ReleaseConfig(_Section):
    """Settings of the release gate (`make validate`)."""

    parity_sample_size: int = Field(gt=0)
    distribution_sample_size: int = Field(gt=0)
    pr_auc_tolerance: float = Field(ge=0)
    alert_rate_min: float = Field(ge=0, le=1)
    alert_rate_max: float = Field(gt=0, le=1)
    shuffle_margin: float = Field(ge=0)
    random_split_margin: float = Field(ge=0)
    leak_auc_threshold: float = Field(gt=0.5, le=1)
    future_check_cuts: int = Field(gt=0)

    @model_validator(mode="after")
    def _alert_band_ordered(self) -> ReleaseConfig:
        if self.alert_rate_min >= self.alert_rate_max:
            raise ValueError("alert_rate_min must be < alert_rate_max")
        return self


class AgentConfig(_Section):
    """Limits of the analyst agent (`make agent`, `make agent-eval`)."""

    max_tool_calls: int = Field(ge=1)  # tool calls executed per question
    max_tokens: int = Field(ge=1)  # per LLM reply
    temperature: float | None = Field(default=None, ge=0, le=2)  # None: not sent to the LLM
    timeout_seconds: float = Field(gt=0)  # per LLM request
    max_citation_reminders: int = Field(ge=0)  # times the agent may be asked to add citations


class PathsConfig(_Section):
    """Paths relative to the repository root."""

    data_raw: str = Field(min_length=1)
    data_synthetic: str = Field(min_length=1)
    data_processed: str = Field(min_length=1)
    warehouse_file: str = Field(min_length=1)
    models: str = Field(min_length=1)
    reports: str = Field(min_length=1)


class Config(_Section):
    root: Path

    data_source: Literal["synthetic", "real"]
    start_date: date
    splits: SplitsConfig
    cost_ratio: float = Field(gt=0)

    warehouse_backend: Literal["duckdb", "bigquery"]
    gcp_project: str | None = None
    bq_dataset: str = Field(min_length=1)
    google_application_credentials: Path | None = None

    redis_url: str
    redis_timeout_ms: int = Field(gt=0)
    cache_enabled: bool
    cache_ttl_seconds: int = Field(gt=0)
    inference_timeout_ms: int = Field(gt=0)
    reload_seconds: int = Field(gt=0)

    rollout: RolloutConfig
    drift: DriftConfig
    release: ReleaseConfig

    llm_api_key: SecretStr | None = None
    llm_base_url: str
    llm_model: str = Field(min_length=1)
    agent: AgentConfig

    paths: PathsConfig

    @field_validator("redis_url")
    @classmethod
    def _redis_scheme(cls, value: str) -> str:
        if not value.startswith(("redis://", "rediss://", "unix://")):
            raise ValueError("must start with redis://, rediss:// or unix://")
        return value

    @field_validator("llm_base_url")
    @classmethod
    def _llm_url_scheme(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")

    # Derived paths (absolute)

    def _path(self, relative: str) -> Path:
        return self.root / relative

    @property
    def raw_dir(self) -> Path:
        return self._path(self.paths.data_raw)

    @property
    def synthetic_dir(self) -> Path:
        return self._path(self.paths.data_synthetic)

    @property
    def processed_dir(self) -> Path:
        return self._path(self.paths.data_processed)

    @property
    def warehouse_path(self) -> Path:
        return self._path(self.paths.warehouse_file)

    @property
    def models_dir(self) -> Path:
        return self._path(self.paths.models)

    @property
    def reports_dir(self) -> Path:
        return self._path(self.paths.reports)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file is not valid YAML: {path}\n{exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config file must contain a mapping at the top level: {path}")
    return data


def _apply_env(data: dict[str, Any], variables: Mapping[str, str]) -> dict[tuple[str, ...], str]:
    """Write environment overrides into ``data``; return which variable set which location."""
    applied: dict[tuple[str, ...], str] = {}
    for name, location in ENV_VARS.items():
        value = variables.get(name)
        if value is None or not value.strip():
            continue
        node = data
        for key in location[:-1]:
            child = node.get(key)
            if not isinstance(child, dict):
                child = {}
                node[key] = child
            node = child
        node[location[-1]] = value.strip()
        applied[location] = name
    return applied


def _format_errors(exc: ValidationError, applied: dict[tuple[str, ...], str]) -> str:
    lines = ["Invalid configuration:"]
    for error in exc.errors():
        location = tuple(str(part) for part in error["loc"])
        env_name = applied.get(location)
        label = f"{env_name} ({'.'.join(location)})" if env_name else ".".join(location)
        label = label or "config"
        message = error["msg"]
        if env_name and location not in _SECRET_LOCATIONS:
            lines.append(f"  - {label}: {message} (got {error['input']!r})")
        else:
            lines.append(f"  - {label}: {message}")
    return "\n".join(lines)


def load_config(
    config_path: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | str | None = None,
) -> Config:
    """Load, merge and validate the configuration.

    Args:
        config_path: YAML file. Defaults to ``config/default.yaml`` in the repository.
            The repository root is the parent of the file's directory.
        env: Environment mapping. Defaults to ``os.environ``.
        dotenv_path: ``.env`` file. Defaults to ``<root>/.env`` when ``env`` is not given;
            when ``env`` is given, no ``.env`` file is read unless this is set.

    Raises:
        ConfigError: file missing, YAML malformed, or a value is invalid. The message names
            the environment variable that caused the error when there is one.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    root = path.resolve().parent.parent

    data = _read_yaml(path)
    data["root"] = root

    if dotenv_path is None and env is None:
        dotenv_path = root / ".env"
    variables: dict[str, str] = {}
    if dotenv_path is not None:
        variables.update({k: v for k, v in dotenv_values(dotenv_path).items() if v is not None})
    variables.update(os.environ if env is None else env)

    applied = _apply_env(data, variables)
    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_errors(exc, applied)) from None
