"""Tes src/crs_stasiun.py (unduh API terpecah, metrik sumber vs stasiun)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crs_stasiun as CS  # noqa: E402


def _fake_api(limit=1000):
    """API palsu: data per menit; respons > limit baris dipotong dan diberi tanda truncated."""
    calls = []

    def get(p):
        calls.append(p)
        t = pd.date_range(p["from"], p["to"], freq="1min")
        trunc = len(t) > limit
        t = t[:limit]
        return {"t": [x.strftime("%Y-%m-%dT%H:%M:%S") for x in t], "avg": {"solarRad": list(range(len(t)))},
                "truncated": trunc}
    return get, calls


def test_fetch_range_splits_until_complete():
    get, calls = _fake_api(1000)
    d = CS.fetch_range(pd.Timestamp("2023-01-01 00:00"), pd.Timestamp("2023-01-02 23:59"), get, pause_s=0, log=lambda *_: None)
    assert len(d) == 2 * 1440 and d["time"].is_unique and len(calls) > 1


def test_download_months_resumes(tmp_path):
    get, calls = _fake_api(10**6)
    CS.download_months(tmp_path, "2023-01-01", "2023-02-01", get, pause_s=0, log=lambda *_: None)
    n1 = len(calls)
    out = CS.download_months(tmp_path, "2023-01-01", "2023-03-01", get, pause_s=0, log=lambda *_: None)
    assert len(calls) == n1 + 1 and list(out["sumber"]) == ["cache", "cache", "API"]


def _table(n_days=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01 01:00", periods=24 * n_days, freq="h", tz="UTC")
    cs = np.clip(1000 * np.sin(np.pi * ((idx.hour + 7) % 24 - 6) / 12), 0, None)
    st = cs * rng.uniform(0.2, 1.0, len(idx))
    H = pd.DataFrame({"ghi": st, "st_ok": cs > 50, "ghi_cs": cs, "zenith": np.where(cs > 0, 40.0, 95.0)}, index=idx)
    good = pd.Series(st * 1.1 + rng.normal(0, 20, len(idx)), index=idx)      # sesuai pola, bias skala
    bad = pd.Series(st + rng.normal(0, 120, len(idx)), index=idx)            # tanpa bias, banyak derau
    ok = pd.Series(True, index=idx)
    return CS.build_table(H, {"a": (good, ok), "b": (bad, ok)})


def test_compare_matches_direct_and_crmse():
    T = _table()
    m = T["st_ok"].to_numpy()
    c = CS.compare(T, m, ["a"])
    e = T.loc[m, "a_ghi"] - T.loc[m, "st_ghi"]
    assert np.isclose(c.loc["a", "RMSE"], np.sqrt((e ** 2).mean()))
    assert np.isclose(c.loc["a", "MBE"], e.mean())
    assert np.isclose(c.loc["a", "cRMSE"], e.std(ddof=0))
    assert np.isclose(c.loc["a", "r"], np.corrcoef(T.loc[m, "a_ghi"], T.loc[m, "st_ghi"])[0, 1])


def test_boot_diff_prefers_pattern_over_bias():
    T = _table()
    D = CS.boot_diff(T, T["st_ok"], "a", "b", "ghi", n_boot=200)
    assert D.loc["r", "ci_low"] > 0 and D.loc["cRMSE", "ci_high"] < 0        # a lebih selaras walau berbias
    assert D.loc["absMBE", "selisih"] > 0                                    # tetapi bias a lebih besar


def test_sky_agreement_scale():
    T = _table()
    s1 = CS.sky_agreement(T, T["st_ok"], ["a"])
    s2 = CS.sky_agreement(T, T["st_ok"], ["a"], scale=1 / 1.1)
    assert s2.loc["a", "akurasi"] >= s1.loc["a", "akurasi"]
