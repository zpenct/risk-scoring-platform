"""Results bundle for the hosted dashboard: build, verify, unpack, upload rules (offline)."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from riskplat.config import Config, load_config
from riskplat.ui import data, hosted


@pytest.fixture(scope="module")
def bundle(scored_world: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("bundle") / hosted.BUNDLE_FILENAME
    return hosted.build_bundle(scored_world, out)


def test_bundle_holds_models_warehouse_reports_and_a_manifest(
    bundle: Path, scored_world: Config
) -> None:
    with tarfile.open(bundle, "r:gz") as archive:
        names = set(archive.getnames())
    assert hosted.MANIFEST_NAME in names
    assert "data/warehouse.duckdb" in names
    assert "models/CURRENT" in names and "models/v1/model.joblib" in names
    assert not any(name.startswith("data/raw") or name.endswith(".parquet") for name in names)


def test_unpacked_bundle_shows_the_same_results(
    bundle: Path, scored_world: Config, tmp_path: Path
) -> None:
    manifest = hosted.unpack_bundle(bundle, tmp_path)
    assert manifest.current_model == "v1"
    assert manifest.data_source == "synthetic"
    cfg = load_config(hosted.write_hosted_config(tmp_path, manifest), env={})
    assert cfg.root == tmp_path.resolve()
    assert cfg.start_date == scored_world.start_date
    original = data.overview(scored_world, data.open_tools(scored_world))
    unpacked = data.overview(cfg, data.open_tools(cfg))
    assert (unpacked.rows_scored, unpacked.days_scored, unpacked.simulated_days) == (
        original.rows_scored,
        original.days_scored,
        original.simulated_days,
    )


def _rewrite(bundle: Path, out: Path, replace: dict[str, bytes]) -> Path:
    with tarfile.open(bundle, "r:gz") as src, tarfile.open(out, "w:gz") as dst:
        for member in src.getmembers():
            payload = src.extractfile(member).read() if member.isfile() else None
            if member.name in replace:
                payload = replace[member.name]
                member.size = len(payload)
            dst.addfile(member, io.BytesIO(payload) if payload is not None else None)
    return out


def test_a_changed_file_is_rejected(bundle: Path, tmp_path: Path) -> None:
    tampered = _rewrite(bundle, tmp_path / "t.tar.gz", {"models/CURRENT": b"v2"})
    with pytest.raises(hosted.BundleError, match="models/CURRENT"):
        hosted.unpack_bundle(tampered, tmp_path / "out")


def test_paths_outside_the_target_are_rejected(tmp_path: Path) -> None:
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as archive:
        info = tarfile.TarInfo("../outside.txt")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(hosted.BundleError):
        hosted.unpack_bundle(evil, tmp_path / "out")
    assert not (tmp_path / "outside.txt").exists()


def test_the_bundle_works_without_the_repository(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Streamlit Cloud the installed package cannot read the repository's files."""
    monkeypatch.setattr(hosted, "DEFAULT_CONFIG_PATH", tmp_path / "missing.yaml")
    monkeypatch.setattr(data, "PROJECT_ROOT", tmp_path / "no-repo")
    path, _ = hosted.prepare_hosted({hosted.ENV_BUNDLE_PATH: str(bundle)}, base=tmp_path)
    cfg = load_config(path, env={})
    assert data.example_request(cfg.root)["transaction_id"] > 0


def test_prepare_uses_a_local_bundle_and_needs_settings_otherwise(
    bundle: Path, tmp_path: Path
) -> None:
    path, manifest = hosted.prepare_hosted({hosted.ENV_BUNDLE_PATH: str(bundle)}, base=tmp_path)
    assert path.is_file() and manifest.files
    again, _ = hosted.prepare_hosted({hosted.ENV_BUNDLE_PATH: str(bundle)}, base=tmp_path)
    assert again == path  # same bundle, same folder
    with pytest.raises(hosted.BundleError, match="HF_BUNDLE_REPO"):
        hosted.prepare_hosted({}, base=tmp_path)
    with pytest.raises(hosted.BundleError, match="does not exist"):
        hosted.prepare_hosted({hosted.ENV_BUNDLE_PATH: str(tmp_path / "no.tar.gz")})


def test_missing_parts_stop_the_build(scored_world: Config, tmp_path: Path) -> None:
    empty = scored_world.model_copy(update={"root": tmp_path})
    paths = empty.paths.model_copy(update={"models": "models"})
    with pytest.raises(hosted.BundleError, match="make train"):
        hosted.build_bundle(empty.model_copy(update={"paths": paths}), tmp_path / "b.tar.gz")


class FakeApi:
    def __init__(self, private: bool) -> None:
        self.private = private
        self.created: list[dict] = []
        self.uploaded: list[dict] = []

    def create_repo(self, repo_id: str, **kwargs: object) -> None:
        self.created.append({"repo_id": repo_id, **kwargs})

    def repo_info(self, repo_id: str, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(private=self.private)

    def upload_file(self, **kwargs: object) -> SimpleNamespace:
        self.uploaded.append(kwargs)
        return SimpleNamespace(commit_url="https://huggingface.co/datasets/u/r/commit/1")


def test_upload_creates_a_private_repo_and_refuses_a_public_one(bundle: Path) -> None:
    api = FakeApi(private=True)
    url = hosted.upload_bundle(bundle, "u/r", "token", api=api)
    assert url.endswith("/commit/1")
    assert api.created[0]["private"] is True and api.created[0]["repo_type"] == "dataset"
    assert api.uploaded[0]["path_in_repo"] == hosted.BUNDLE_FILENAME
    public = FakeApi(private=False)
    with pytest.raises(hosted.BundleError, match="public"):
        hosted.upload_bundle(bundle, "u/r", "token", api=public)
    assert public.uploaded == []


def test_hosted_flag_parsing() -> None:
    assert hosted.hosted_enabled({"UI_HOSTED": "true"})
    assert hosted.hosted_enabled({"UI_HOSTED": " Yes "})
    assert not hosted.hosted_enabled({"UI_HOSTED": "false"})
    assert not hosted.hosted_enabled({})
