from datetime import date

import pandas as pd
import pytest

from riskplat.calendar import (
    SECONDS_PER_DAY,
    date_for_day_index,
    date_for_day_index_series,
    day_index,
    day_index_for_date,
    day_index_for_date_series,
    day_index_series,
    split_for_day,
    split_for_day_series,
    to_date,
    to_date_series,
)
from riskplat.config import Config, SplitsConfig, load_config

START = date(2017, 12, 1)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(env={})


# Scalar


def test_day_index_examples() -> None:
    assert day_index(SECONDS_PER_DAY * 5 + 10) == 5
    assert day_index(0) == 0
    assert day_index(SECONDS_PER_DAY - 1) == 0
    assert day_index(SECONDS_PER_DAY) == 1
    assert day_index(86400.0 * 5 + 10.5) == 5


def test_day_index_rejects_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        day_index(-1)


def test_to_date() -> None:
    assert to_date(0, START) == date(2017, 12, 1)
    assert to_date(SECONDS_PER_DAY * 31 + 5, START) == date(2018, 1, 1)


def test_round_trip_date_and_day_index() -> None:
    for i in (0, 1, 30, 119, 120, 149, 150, 181):
        assert day_index_for_date(date_for_day_index(i, START), START) == i
    d = date(2018, 4, 28)
    assert date_for_day_index(day_index_for_date(d, START), START) == d


def test_split_boundaries_from_default_config(cfg: Config) -> None:
    assert split_for_day(0, cfg) == "train"
    assert split_for_day(119, cfg) == "train"
    assert split_for_day(120, cfg) == "val"
    assert split_for_day(149, cfg) == "val"
    assert split_for_day(150, cfg) == "test"
    assert split_for_day(181, cfg) == "test"


@pytest.mark.parametrize("day", [-1, 182])
def test_split_outside_range_raises(cfg: Config, day: int) -> None:
    with pytest.raises(ValueError, match="outside the configured splits"):
        split_for_day(day, cfg)


def test_split_boundaries_follow_config(cfg: Config) -> None:
    custom = cfg.model_copy(
        update={
            "splits": SplitsConfig(
                train_start=0, train_end=9, val_start=10, val_end=14, test_start=15, test_end=19
            )
        }
    )
    assert split_for_day(9, custom) == "train"
    assert split_for_day(10, custom) == "val"
    assert split_for_day(14, custom) == "val"
    assert split_for_day(15, custom) == "test"
    assert split_for_day(119, cfg) == "train"
    with pytest.raises(ValueError):
        split_for_day(20, custom)


# Vectorized


def test_day_index_series_matches_scalar() -> None:
    dt = pd.Series([0, 86399, 86400, 86400 * 5 + 10, 86400 * 181], index=[10, 11, 12, 13, 14])
    result = day_index_series(dt)
    assert result.tolist() == [0, 0, 1, 5, 181]
    assert result.dtype == "int64"
    assert result.index.tolist() == [10, 11, 12, 13, 14]
    assert result.tolist() == [day_index(v) for v in dt]


def test_day_index_series_rejects_negative_and_missing() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        day_index_series(pd.Series([1, -5]))
    with pytest.raises(ValueError, match="missing"):
        day_index_series(pd.Series([1.0, float("nan")]))


def test_to_date_series_matches_scalar() -> None:
    dt = pd.Series([0, SECONDS_PER_DAY * 31 + 5, SECONDS_PER_DAY * 181])
    result = to_date_series(dt, START)
    assert result.tolist() == [to_date(v, START) for v in dt]
    assert result.iloc[1] == date(2018, 1, 1)
    assert all(isinstance(v, date) for v in result)


def test_date_series_round_trip() -> None:
    days = pd.Series([0, 1, 119, 120, 149, 150, 181])
    dates = date_for_day_index_series(days, START)
    back = day_index_for_date_series(dates, START)
    assert back.tolist() == days.tolist()
    assert [day_index_for_date(d, START) for d in dates] == days.tolist()


def test_split_for_day_series_boundaries(cfg: Config) -> None:
    days = pd.Series([0, 119, 120, 149, 150, 181], index=list("abcdef"))
    result = split_for_day_series(days, cfg)
    assert result.tolist() == ["train", "train", "val", "val", "test", "test"]
    assert result.index.tolist() == list("abcdef")
    assert result.tolist() == [split_for_day(d, cfg) for d in days]


def test_split_for_day_series_outside_range_raises(cfg: Config) -> None:
    with pytest.raises(ValueError, match="outside the configured splits"):
        split_for_day_series(pd.Series([5, 182]), cfg)


def test_split_for_day_series_follows_config(cfg: Config) -> None:
    custom = cfg.model_copy(
        update={
            "splits": SplitsConfig(
                train_start=0, train_end=9, val_start=10, val_end=14, test_start=15, test_end=19
            )
        }
    )
    result = split_for_day_series(pd.Series([9, 10, 14, 15, 19]), custom)
    assert result.tolist() == ["train", "val", "val", "test", "test"]
