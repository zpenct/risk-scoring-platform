"""Offline helpers of scripts/bq_live.py (the live run itself needs a GCP project)."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "bq_live.py"


@pytest.fixture(scope="module")
def bq_live():
    spec = importlib.util.spec_from_file_location("bq_live_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_last_test_day_lands_on_today(bq_live) -> None:
    today = date(2026, 12, 27)
    start = bq_live.shifted_start_date(today, 181)
    assert (today - start).days == 181
    assert start == date(2026, 6, 29)


def test_workdir_is_created_with_a_marker_and_can_be_reused(bq_live, tmp_path: Path) -> None:
    workdir = tmp_path / "run"
    bq_live.prepare_workdir(workdir)
    (workdir / "old.txt").write_text("x")
    bq_live.prepare_workdir(workdir)
    assert (workdir / bq_live.WORKDIR_MARKER).is_file()
    assert not (workdir / "old.txt").exists()


def test_a_foreign_non_empty_folder_is_never_deleted(bq_live, tmp_path: Path) -> None:
    (tmp_path / "precious.txt").write_text("keep")
    with pytest.raises(SystemExit):
        bq_live.prepare_workdir(tmp_path)
    assert (tmp_path / "precious.txt").read_text() == "keep"


def _frame(score: float, decision: str = "allow", ids: tuple[int, ...] = (1, 2)) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionID": list(ids),
            "score": [score] * len(ids),
            "decision": [decision] * len(ids),
            "model_version": ["v1"] * len(ids),
        }
    )


def test_prediction_comparison_accepts_float_noise_and_rejects_real_differences(bq_live) -> None:
    assert bq_live._same_predictions(_frame(0.5), _frame(0.5 + 1e-15))
    assert not bq_live._same_predictions(_frame(0.5), _frame(0.5001))
    assert not bq_live._same_predictions(_frame(0.5), _frame(0.5, decision="block"))
    assert not bq_live._same_predictions(_frame(0.5), _frame(0.5, ids=(1, 3)))
    assert not bq_live._same_predictions(_frame(0.5), _frame(0.5, ids=(1,)))
