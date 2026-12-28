"""The Streamlit dashboard, run headless with Streamlit's AppTest (no browser, no network)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from riskplat.config import Config

pytest.importorskip("streamlit")
pytest.importorskip("fakeredis")
pytest.importorskip("fastapi")

from streamlit.testing.v1 import AppTest  # noqa: E402

import riskplat.config as config_module  # noqa: E402

APP = str(Path(__file__).resolve().parents[2] / "src" / "riskplat" / "ui" / "app.py")
TIMEOUT_S = 120
PAGES = (
    "Overview",
    "Models and release gate",
    "Batch results",
    "Drift",
    "Score a transaction",
    "Ask the agent",
)


def _checksums(cfg: Config) -> dict[str, str]:
    files = [cfg.warehouse_path, *sorted(p for p in cfg.models_dir.rglob("*") if p.is_file())]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


@pytest.fixture
def app(server_config: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """The dashboard on ``scored_world``. Without an LLM key anywhere: the repository's
    ``.env`` is not read, because the fallback config is pointed at the test config too."""
    import streamlit as st

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", server_config)
    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=TIMEOUT_S)
    at.session_state["config_path"] = str(server_config)
    at.run()
    yield at
    st.cache_resource.clear()


def _go(at: AppTest, page: str) -> AppTest:
    return at.sidebar.radio[0].set_value(page).run()


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_every_page_renders_without_errors(app: AppTest, scored_world: Config) -> None:
    before = _checksums(scored_world)
    assert list(app.sidebar.radio[0].options) == list(PAGES)
    for page in PAGES:
        _go(app, page)
        assert not app.exception, f"{page}: {[e.value for e in app.exception]}"
        assert not app.error, f"{page}: {[e.value for e in app.error]}"
        assert app.header[0].value
    assert _checksums(scored_world) == before


def test_overview_shows_the_warehouse_totals(app: AppTest) -> None:
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Active model"] == "v1"
    assert metrics["Days scored"] == "5"
    assert int(metrics["Transactions scored"].replace(",", "")) > 0


def test_drift_page_labels_simulated_drift(app: AppTest) -> None:
    _go(app, "Drift")
    days = list(app.select_slider[0].options)
    app.select_slider[0].set_value(days[-1]).run()  # the last test day carries simulated drift
    assert any("SIMULATED DRIFT" in w.value for w in app.warning)


def test_scoring_page_uses_the_api_cache_history_and_degraded_path(
    app: AppTest, scored_world: Config
) -> None:
    before = _checksums(scored_world)
    _go(app, "Score a transaction")
    _button(app, "Score").click().run()
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Cached"] == "no" and metrics["Degraded"] == "no"
    _button(app, "Send the same again").click().run()
    assert {m.label: m.value for m in app.metric}["Cached"] == "yes"
    _button(app, "Next payment, same card (+1 min)").click().run()
    assert any("1 earlier payments" in c.value for c in app.caption)
    app.toggle[0].set_value(True).run()
    _button(app, "Next payment, same card (+1 min)").click().run()
    assert {m.label: m.value for m in app.metric}["Degraded"] == "yes"
    assert not app.exception
    assert _checksums(scored_world) == before


def test_a_risky_transaction_opens_in_the_playground(app: AppTest) -> None:
    _go(app, "Batch results")
    _button(app, "Score it again online").click().run()
    assert app.sidebar.radio[0].value == "Score a transaction"
    assert any("Loaded transaction" in i.value for i in app.info)
    _button(app, "Score").click().run()
    assert {m.label for m in app.metric} >= {"Score", "Cached", "Degraded"}
    assert not app.exception


def test_agent_page_without_a_key_explains_what_to_do(app: AppTest) -> None:
    _go(app, "Ask the agent")
    assert any("LLM_API_KEY" in w.value for w in app.warning)
    assert not app.chat_input


@pytest.fixture
def hosted_app(scored_world: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """The dashboard in hosted mode on a bundle of ``scored_world`` (no download)."""
    import streamlit as st

    from riskplat.ui import data as ui_data
    from riskplat.ui import hosted

    bundle = hosted.build_bundle(scored_world, tmp_path / hosted.BUNDLE_FILENAME)
    monkeypatch.setattr(hosted, "HOSTED_DIR", tmp_path / "unpacked")
    # As on Streamlit Cloud: the package is installed into site-packages, so the repository's
    # files (config/default.yaml, docs/examples) are not reachable through PROJECT_ROOT.
    missing = tmp_path / "no-repo"
    monkeypatch.setattr(hosted, "DEFAULT_CONFIG_PATH", missing / "config" / "default.yaml")
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", missing / "config" / "default.yaml")
    monkeypatch.setattr(ui_data, "PROJECT_ROOT", missing)
    monkeypatch.setenv("UI_HOSTED", "true")
    monkeypatch.setenv("UI_BUNDLE_PATH", str(bundle))
    monkeypatch.setenv("LLM_API_KEY", "a-key-the-hosted-app-must-not-use")
    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=TIMEOUT_S)
    at.run()
    yield at
    st.cache_resource.clear()


def test_hosted_mode_shows_the_bundle_and_turns_the_agent_off(
    hosted_app: AppTest, scored_world: Config
) -> None:
    before = _checksums(scored_world)
    assert not hosted_app.exception, [e.value for e in hosted_app.exception]
    assert {m.label: m.value for m in hosted_app.metric}["Days scored"] == "5"
    assert any("Public demo" in c.value for c in hosted_app.sidebar.caption)
    _go(hosted_app, "Ask the agent")
    assert any("off in this public demo" in i.value for i in hosted_app.info)
    assert not hosted_app.chat_input
    _go(hosted_app, "Score a transaction")
    _button(hosted_app, "Score").click().run()
    assert {m.label for m in hosted_app.metric} >= {"Score", "Cached", "Degraded"}
    assert not hosted_app.exception
    assert _checksums(scored_world) == before


def test_agent_page_with_a_key_offers_the_chat(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

    monkeypatch.setenv("LLM_API_KEY", "test-key-not-used")
    st.cache_resource.clear()  # the config is cached; read it again with the key
    _go(app, "Ask the agent")
    assert app.chat_input  # nothing is sent until a question is asked
    assert not any("LLM_API_KEY" in w.value for w in app.warning)
