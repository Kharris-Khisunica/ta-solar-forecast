"""Tes src/crs_baru.py (uji data baru 2026) tanpa akses internet."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import crs as CR  # noqa: E402
import crs_baru as B  # noqa: E402
from test_crs import fake_csv  # noqa: E402


def test_month_chunks_cut_at_last_and_rename_when_last_moves():
    a = B.month_chunks("2025-12-31", "2026-02-10")
    assert a == [("2025-12-31", "2025-12-31"), ("2026-01-01", "2026-01-31"), ("2026-02-01", "2026-02-10")]
    b = B.month_chunks("2025-12-31", "2026-02-20")
    assert b[:2] == a[:2] and b[2] == ("2026-02-01", "2026-02-20")     # bulan belum lengkap → nama berkas baru


def test_next_segment_and_gdex_date():
    assert B.next_segment([], "2025-12-31", "2026-03-01") == ("2025-12-31", "2026-03-01")
    assert B.next_segment([("2025-12-31", "2026-03-01")], "2025-12-31", "2026-05-10") == ("2026-03-02", "2026-05-10")
    assert B.next_segment([("2025-12-31", "2026-03-01")], "2025-12-31", "2026-03-01") is None
    assert B.gdex_date("2025-12-31", "2026-03-01") == "202512310000/to/202603010000"


def test_crs_hourly_table_columns_and_extend_keeps_old():
    raw, _ = CR.parse(fake_csv("2026-01-01", "2026-01-02"))
    h = B.crs_hourly_table(raw, -6.8899, 107.61, 770, "15min", 3, 85)
    assert list(h.columns) == ["ghi", "kc", "ghi_cs", "solar_zenith_angle", "interp_frac", "reliability_mean", "n_samples"]
    assert np.isclose(h["ghi"].dropna().iloc[0], 400.0) and (h["interp_frac"].dropna() == 0).all()
    old = h.iloc[:5].copy(); old["ghi"] = -1.0
    ext = B.extend_hourly(old, h)
    assert len(ext) == len(h) and (ext["ghi"].iloc[:5] == -1).all()      # label lama tidak ditimpa


def test_last_complete_day_requires_full_day():
    idx = pd.date_range("2026-01-01 01:00", "2026-01-03 00:00", freq="h", tz="UTC")   # 3 Jan hanya s.d. 07 WIB
    z = np.where(((idx.hour + 7) % 24 >= 7) & ((idx.hour + 7) % 24 <= 18), 40.0, 95.0)
    h = pd.DataFrame({"ghi": 300.0, "solar_zenith_angle": z}, index=idx)
    assert B.last_complete_day(h, 85) == pd.Timestamp("2026-01-02")


def test_feature_drift_flags_shift_and_nan():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 500), "b": rng.normal(0, 1, 500)})
    new = pd.DataFrame({"a": rng.normal(1, 1, 200), "b": np.r_[rng.normal(0, 1, 180), [np.nan] * 20]})
    d = B.feature_drift(ref, new, ["a", "b", "c"])
    assert d.loc["a", "tanda"] == "⚠ bergeser" and d.loc["b", "tanda"] == "⚠ banyak NaN"
    assert d.loc["c", "%NaN_baru"] == 100
