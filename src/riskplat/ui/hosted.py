"""Public hosting of the dashboard on the results of a local run (Streamlit Community Cloud).

The data, the models and the warehouse are git-ignored, so the hosted app cannot rebuild them.
Instead:

* ``make bundle`` (your machine) packs ``models/``, the DuckDB warehouse and the reports into
  one ``tar.gz`` with a manifest of SHA-256 checksums, and uploads it to a **private** Hugging
  Face dataset repository. It refuses to upload to a public one.
* The app, started with ``UI_HOSTED=true``, downloads the bundle with a read token, checks every
  checksum, unpacks it into a temporary folder and writes a config file rooted there. From then
  on it is the normal read-only dashboard.

Settings (environment variables, or Streamlit secrets on Community Cloud):

* ``UI_HOSTED``: ``true`` turns hosted mode on.
* ``HF_BUNDLE_REPO``: the dataset repository, for example ``user/risk-scoring-bundle``.
* ``HF_TOKEN``: a Hugging Face token (write access for ``make bundle``, read access for the app).
* ``UI_BUNDLE_PATH``: a local bundle file used instead of downloading (tests, local checks).

    python -m riskplat.ui.hosted                 # build and upload (normal config)
    python -m riskplat.ui.hosted --no-upload     # only build data/bundle/bundle.tar.gz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

from riskplat.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, ConfigError, load_config
from riskplat.models.registry import RegistryError, get_current, read_metadata

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = 1
BUNDLE_FILENAME = "bundle.tar.gz"
MANIFEST_NAME = "manifest.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "bundle" / BUNDLE_FILENAME
HOSTED_DIR = Path(tempfile.gettempdir()) / "riskplat-hosted"
CONFIG_IN_ROOT = Path("config") / "default.yaml"
REPO_TYPE = "dataset"
HASH_CHUNK_BYTES = 1 << 20
TRUE_VALUES = {"1", "true", "yes", "on"}
ENV_HOSTED = "UI_HOSTED"
ENV_REPO = "HF_BUNDLE_REPO"
ENV_TOKEN = "HF_TOKEN"
ENV_BUNDLE_PATH = "UI_BUNDLE_PATH"
REPORT_FOLDERS = ("releases", "drift", "loadtest", "agent")
# Repository files the app needs. The hosted package is installed into site-packages, where
# PROJECT_ROOT does not point at the repository, so the bundle carries them.
REPO_FILES = (CONFIG_IN_ROOT, Path("docs") / "examples" / "score_request.json")


class BundleError(Exception):
    """The bundle cannot be built, uploaded, downloaded or trusted."""


@dataclass(frozen=True)
class Manifest:
    built_at: str
    git_commit: str
    data_source: str | None
    current_model: str | None
    start_date: str
    files: dict[str, str]

    @classmethod
    def read(cls, path: Path) -> Manifest:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("format") != BUNDLE_FORMAT:
            raise BundleError(f"Unsupported bundle format {raw.get('format')!r}")
        return cls(
            built_at=raw["built_at"],
            git_commit=raw["git_commit"],
            data_source=raw.get("data_source"),
            current_model=raw.get("current_model"),
            start_date=raw["start_date"],
            files=dict(raw["files"]),
        )


def setting(name: str, env: dict[str, str] | None = None) -> str | None:
    """A setting from ``env`` (default: the process environment, then the repository's .env)."""
    if env is not None:
        value = env.get(name)
    else:
        value = os.environ.get(name)
        if not value:
            dotenv = PROJECT_ROOT / ".env"
            value = dotenv_values(dotenv).get(name) if dotenv.is_file() else None
    return value.strip() if value and value.strip() else None


def hosted_enabled(env: dict[str, str] | None = None) -> bool:
    return (setting(ENV_HOSTED, env) or "").lower() in TRUE_VALUES


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_members(cfg: Config) -> dict[str, Path]:
    """Path inside the bundle -> file on disk. Raises ``BundleError`` if a part is missing."""
    if not cfg.models_dir.is_dir():
        raise BundleError(f"No models in {cfg.models_dir}. Run `make train`.")
    if not cfg.warehouse_path.is_file():
        raise BundleError(f"No warehouse at {cfg.warehouse_path}. Run `make backfill`.")
    wal = cfg.warehouse_path.with_name(cfg.warehouse_path.name + ".wal")
    if wal.exists():
        raise BundleError(f"{wal} exists: a process is writing the warehouse. Stop it first.")
    members: dict[str, Path] = {}
    for path in sorted(p for p in cfg.models_dir.rglob("*") if p.is_file()):
        members[f"models/{path.relative_to(cfg.models_dir).as_posix()}"] = path
    members["data/warehouse.duckdb"] = cfg.warehouse_path
    for folder in REPORT_FOLDERS:
        for path in sorted((cfg.reports_dir / folder).glob("*.md")):
            members[f"reports/{folder}/{path.name}"] = path
    for path in sorted((cfg.reports_dir / "figures").glob("*.png")):
        members[f"reports/figures/{path.name}"] = path
    for relative in REPO_FILES:
        members[relative.as_posix()] = PROJECT_ROOT / relative
    return members


def _git_commit() -> str:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip() or "unknown"


def build_bundle(cfg: Config, out: Path = DEFAULT_OUT) -> Path:
    """Write the bundle (models, warehouse, reports, manifest) to ``out``."""
    members = bundle_members(cfg)
    try:
        current: str | None = get_current(cfg.models_dir)
        data_source = read_metadata(current, cfg.models_dir).get("data_source")
    except RegistryError:
        current, data_source = None, None
    manifest = {
        "format": BUNDLE_FORMAT,
        "built_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "git_commit": _git_commit(),
        "data_source": data_source,
        "current_model": current,
        "start_date": cfg.start_date.isoformat(),
        "files": {name: sha256_of(path) for name, path in members.items()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out.with_name(MANIFEST_NAME)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with tarfile.open(out, "w:gz") as archive:
        archive.add(manifest_path, arcname=MANIFEST_NAME)
        for name, path in members.items():
            archive.add(path, arcname=name)
    manifest_path.unlink()
    logger.info("bundle_built path=%s files=%d bytes=%d", out, len(members), out.stat().st_size)
    return out


def upload_bundle(path: Path, repo_id: str, token: str, api: Any | None = None) -> str:
    """Upload ``path`` to the private dataset ``repo_id``; the repo is created private if it
    does not exist. Refuses a public repository. Returns the commit URL."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    api.create_repo(repo_id, token=token, private=True, repo_type=REPO_TYPE, exist_ok=True)
    info = api.repo_info(repo_id, repo_type=REPO_TYPE, token=token)
    if not getattr(info, "private", False):
        raise BundleError(
            f"{repo_id} is public. The bundle holds real data; make the repository private "
            "on Hugging Face (Settings > Change visibility) and run again."
        )
    commit = api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=BUNDLE_FILENAME,
        repo_id=repo_id,
        repo_type=REPO_TYPE,
        token=token,
        commit_message=f"bundle {path.stat().st_size} bytes",
    )
    return str(getattr(commit, "commit_url", commit))


def download_bundle(repo_id: str, token: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, BUNDLE_FILENAME, repo_type=REPO_TYPE, token=token))


def unpack_bundle(bundle: Path, root: Path) -> Manifest:
    """Extract ``bundle`` into ``root`` and verify every checksum of the manifest."""
    root.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(bundle, "r:gz") as archive:
            archive.extractall(root, filter="data")  # no absolute paths, links or "..": safe
    except (tarfile.TarError, OSError) as exc:
        raise BundleError(f"The bundle could not be unpacked: {exc}") from exc
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise BundleError("The bundle has no manifest.")
    manifest = Manifest.read(manifest_path)
    for name, expected in manifest.files.items():
        path = root / name
        if not path.is_file() or sha256_of(path) != expected:
            raise BundleError(f"Checksum mismatch or missing file in the bundle: {name}")
    return manifest


def write_hosted_config(root: Path, manifest: Manifest) -> Path:
    """Config file that makes ``root`` the repository root (read-only DuckDB, no agent)."""
    path = root / CONFIG_IN_ROOT
    source = path if path.is_file() else DEFAULT_CONFIG_PATH  # bundles before REPO_FILES
    settings = yaml.safe_load(source.read_text(encoding="utf-8"))
    settings["data_source"] = manifest.data_source or settings["data_source"]
    settings["warehouse_backend"] = "duckdb"
    settings["start_date"] = manifest.start_date
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return path


def prepare_hosted(
    env: dict[str, str] | None = None, base: Path | None = None
) -> tuple[Path, Manifest]:
    """Get the bundle (local file or Hugging Face), unpack, verify; return (config, manifest).

    Each bundle unpacks into its own folder named by its checksum, so a new bundle never mixes
    with an old one.
    """
    local = setting(ENV_BUNDLE_PATH, env)
    if local:
        bundle = Path(local)
        if not bundle.is_file():
            raise BundleError(f"{ENV_BUNDLE_PATH}={local} does not exist.")
    else:
        repo, token = setting(ENV_REPO, env), setting(ENV_TOKEN, env)
        if not repo or not token:
            raise BundleError(
                f"Hosted mode needs {ENV_REPO} and {ENV_TOKEN} (Streamlit secrets or env)."
            )
        try:
            bundle = download_bundle(repo, token)
        except Exception as exc:  # noqa: BLE001 - network, auth or missing file: one message
            raise BundleError(f"The bundle could not be downloaded from {repo}: {exc}") from exc
    root = (HOSTED_DIR if base is None else base) / sha256_of(bundle)[:16]
    manifest = unpack_bundle(bundle, root)
    return write_hosted_config(root, manifest), manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build (and upload) the hosted-app bundle.")
    parser.add_argument("--config", type=Path, help="config file (default: the normal one)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="default data/bundle/")
    parser.add_argument("--no-upload", action="store_true", help="only build the file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        cfg = load_config(args.config) if args.config else load_config()
        path = build_bundle(cfg, args.out)
        if args.no_upload:
            return 0
        repo, token = setting(ENV_REPO), setting(ENV_TOKEN)
        if not repo or not token:
            raise BundleError(f"Set {ENV_REPO} and {ENV_TOKEN} in .env to upload.")
        url = upload_bundle(path, repo, token)
        logger.info("bundle_uploaded repo=%s commit=%s", repo, url)
    except (BundleError, ConfigError) as exc:
        logger.error("bundle_failed reason=%s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001 - Hugging Face errors (auth, network) are reported
        logger.error("bundle_failed reason=%s: %s", type(exc).__name__, exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
