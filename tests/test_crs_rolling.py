"""Tes src/crs_rolling.py (rolling window varian CRS, notebook-crs/21)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crs_rolling as R  # noqa: E402


def test_rolling_years():
    assert R.rolling_years(2023, 3, 2016) == [2020, 2021, 2022]
    assert R.rolling_years(2022, 6, 2016) == list(range(2016, 2022))      # = model beku nb 12
    with pytest.raises(ValueError):
        R.rolling_years(2018, 3, 2016)


def test_short_blocks_monthly_causal_and_length():
    days = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    b = R.short_blocks(days, window_days=60, lag_days=2, freq="M")
    assert len(b) == 12 and b["n_test_days"].sum() == 365
    assert ((b["train_end"] - b["train_start"]).dt.days + 1 == 60).all()
    assert ((b["block_start"] - b["train_end"]).dt.days == 2).all()
    jan = b.iloc[0]
    assert jan["train_end"] == pd.Timestamp("2022-12-30") and jan["train_start"] == pd.Timestamp("2022-11-01")


def test_short_blocks_cover_each_day_once():
    days = pd.date_range("2026-01-01", "2026-03-10", freq="D")
    for freq in ("M", "W", 10):
        b = R.short_blocks(days, 60, 2, freq)
        blk = R.block_of_day(pd.Series(days), b)
        assert (blk >= 0).all()
        assert np.bincount(blk).tolist() == b["n_test_days"].tolist()


def test_lag_below_two_rejected_and_causality_check():
    days = pd.date_range("2023-01-01", periods=40, freq="D")
    with pytest.raises(ValueError):
        R.short_blocks(days, 60, 1)
    b = R.short_blocks(days, 60, 2)
    b.loc[0, "train_end"] = b.loc[0, "block_start"]
    with pytest.raises(AssertionError):
        R.assert_causal(b, 2)


def test_day_mask():
    s = pd.Series(pd.to_datetime(["2023-01-01", "2023-01-05", "2023-01-10"]))
    assert R.day_mask(s, "2023-01-02", "2023-01-10").tolist() == [False, True, True]


def test_choose_epoch_matches_19b():
    v1 = [[3, 2, 1.5, 1.6, 1.7], [3, 2.2, 1.4, 1.3, 1.8]]
    m1 = np.mean(v1, axis=0)
    assert R.choose_epoch(v1) == int(np.argmin(m1)) + 1 == 3
    v2 = [[2, 1, 1.2, 1.4, 1.5], [2, 1, 1.1, 1.5, 1.6]]
    m2 = np.mean(v2, axis=0)
    exp = int(np.argmin((m1 / m1.min() + m2 / m2.min()) / 2)) + 1
    assert R.choose_epoch(v1, v2) == exp


def test_comparisons():
    c = R.comparisons({"r3": ["rf", "lstm"], "r60": ["rf"]}, extra=[("r3", "lstm", "exp4b")])
    assert len(c) == 7 and ("r60", "rf", "exp") in c and c[-1] == ("r3", "lstm", "exp4b")
