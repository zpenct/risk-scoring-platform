"""Versioned model folders and the ``CURRENT`` pointer.

Layout (docs/ARCHITECTURE.md section 5)::

    models/
      CURRENT            one line, for example "v1"
      v1/ model.joblib  encoders.joblib  metadata.json  reference_stats.json
      v2/ ...

``model.joblib`` and ``encoders.joblib`` are git-ignored; ``metadata.json`` may be committed.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from riskplat.models.preprocess import Preprocessor

VERSION_PATTERN = re.compile(r"^v(\d+)$")
MODEL_FILE = "model.joblib"
ENCODERS_FILE = "encoders.joblib"
METADATA_FILE = "metadata.json"
REFERENCE_STATS_FILE = "reference_stats.json"
CURRENT_FILE = "CURRENT"


class RegistryError(Exception):
    """Raised when a model version or the CURRENT pointer is missing or invalid."""


@dataclass
class ModelBundle:
    """A loaded model version: estimator, fitted preprocessor and metadata."""

    version: str
    model: Any
    preprocessor: Preprocessor
    metadata: dict[str, Any]

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Fraud probability in [0, 1] for each row of a feature DataFrame."""
        matrix = self.preprocessor.transform(features)
        return np.asarray(self.model.predict_proba(matrix)[:, 1], dtype="float64")


def _check_version(version: str) -> str:
    if not isinstance(version, str) or not VERSION_PATTERN.match(version):
        raise RegistryError(f"Invalid model version {version!r}; expected a name like 'v1'")
    return version


def _version_dir(models_dir: Path, version: str) -> Path:
    return Path(models_dir) / _check_version(version)


def save_model(
    version: str, artifacts: dict[str, Any], metadata: dict[str, Any], models_dir: Path
) -> Path:
    """Write ``models/<version>/`` and return the folder.

    ``artifacts`` needs the keys ``"model"`` and ``"preprocessor"``. An existing folder for the
    same version is overwritten file by file; ``metadata.json`` is written last.
    """
    missing = {"model", "preprocessor"} - set(artifacts)
    if missing:
        raise RegistryError(f"artifacts is missing {sorted(missing)}")
    folder = _version_dir(models_dir, version)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts["model"], folder / MODEL_FILE)
    joblib.dump(artifacts["preprocessor"], folder / ENCODERS_FILE)
    write_metadata(version, metadata, models_dir)
    return folder


def write_metadata(version: str, metadata: dict[str, Any], models_dir: Path) -> Path:
    """Write ``metadata.json`` of an existing or new version folder (replaces the file)."""
    folder = _version_dir(models_dir, version)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / METADATA_FILE
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)
    return path


def read_metadata(version: str, models_dir: Path) -> dict[str, Any]:
    path = _version_dir(models_dir, version) / METADATA_FILE
    if not path.is_file():
        raise RegistryError(f"Model {version} not found in {models_dir}. Run `make train` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def write_reference_stats(version: str, stats: dict[str, Any], models_dir: Path) -> Path:
    """Write ``reference_stats.json`` (drift reference of the training split; replaces the file)."""
    folder = _version_dir(models_dir, version)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / REFERENCE_STATS_FILE
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)
    return path


def read_reference_stats(version: str, models_dir: Path) -> dict[str, Any]:
    path = _version_dir(models_dir, version) / REFERENCE_STATS_FILE
    if not path.is_file():
        raise RegistryError(
            f"{path} does not exist. Run `make train` to create the drift reference of {version}."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(version: str, models_dir: Path) -> ModelBundle:
    """Load a model version. Raises ``RegistryError`` if it or one of its files is missing."""
    folder = _version_dir(models_dir, version)
    metadata = read_metadata(version, models_dir)
    for name in (MODEL_FILE, ENCODERS_FILE):
        if not (folder / name).is_file():
            raise RegistryError(f"Model {version} is incomplete: {folder / name} is missing")
    return ModelBundle(
        version=version,
        model=joblib.load(folder / MODEL_FILE),
        preprocessor=joblib.load(folder / ENCODERS_FILE),
        metadata=metadata,
    )


def list_versions(models_dir: Path) -> list[str]:
    """Versions that have a ``metadata.json``, ordered by number (v2 before v10)."""
    root = Path(models_dir)
    if not root.is_dir():
        return []
    found = [
        (int(match.group(1)), entry.name)
        for entry in root.iterdir()
        if entry.is_dir()
        and (match := VERSION_PATTERN.match(entry.name))
        and (entry / METADATA_FILE).is_file()
    ]
    return [name for _, name in sorted(found)]


def get_current(models_dir: Path) -> str:
    """Return the version named in ``models/CURRENT``."""
    path = Path(models_dir) / CURRENT_FILE
    if not path.is_file():
        raise RegistryError(f"{path} does not exist. Run `make train` to create it.")
    version = path.read_text(encoding="utf-8").strip()
    try:
        return _check_version(version)
    except RegistryError as exc:
        raise RegistryError(f"{path} contains an invalid version: {version!r}") from exc


def set_current(version: str, models_dir: Path) -> None:
    """Point ``models/CURRENT`` at an existing version (atomic replace)."""
    _check_version(version)
    if version not in list_versions(models_dir):
        raise RegistryError(f"Cannot set CURRENT to {version}: no such model in {models_dir}")
    path = Path(models_dir) / CURRENT_FILE
    temp = path.with_suffix(".tmp")
    temp.write_text(version + "\n", encoding="utf-8")
    os.replace(temp, path)
