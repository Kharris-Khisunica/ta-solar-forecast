"""Tes src/crs_ablasi.py (ablasi physical consistency varian CRS, notebook-crs/20)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crs_ablasi as AB  # noqa: E402
import crs_model as C  # noqa: E402


def _df(n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-01-01", periods=n_days, freq="D")
    d = pd.DataFrame({"target_day": np.repeat(days, 24), "target_hour_wib": np.tile(np.arange(1, 25), n_days)})
    d["is_day"] = d["target_hour_wib"].between(7, 18)
    d["f1"] = rng.normal(size=len(d))
    d["kc_clim"] = 0.6
    d["ghi_cs"] = np.where(d["is_day"], 800.0, 0.0)
    d["y_kc"] = np.where(d["is_day"], 0.5 + 0.02 * d["target_hour_wib"] + 0.1 * d["f1"], np.nan)
    d["y_ghi"] = d["y_kc"] * d["ghi_cs"]
    return d


P = {"n_estimators": 10, "max_depth": 2}


def test_fit_tree_target_kc_identical_to_crs_model():
    d = _df(); f = ["f1", "kc_clim", "ghi_cs"]
    for strat in ("satu_model", "h_model"):
        a = C.predict_kc(C.fit_tree("xgb", strat, P, d, f, d["is_day"], 3), d, f)
        b = C.predict_kc(AB.fit_tree_target("xgb", strat, P, d, f, d["is_day"], 3, "y_kc"), d, f)
        assert np.array_equal(a, b, equal_nan=True)


def test_fit_tree_target_ghi_scale_and_fallback():
    d = _df(); f = ["f1", "kc_clim", "ghi_cs"]
    m = AB.fit_tree_target("xgb", "h_model", P, d, f, d["is_day"], 0, "y_ghi", min_rows=61)   # semua jam < 61 baris
    p = C.predict_kc(m, d, f)
    assert isinstance(m, AB.HourModelGHI) and not m.models
    assert np.allclose(p, 0.6 * d["ghi_cs"])                     # fallback kc_clim · GHI_cs
    m2 = AB.fit_tree_target("rf", "h_model", P, d, f, d["is_day"], 0, "y_ghi")
    p2 = C.predict_kc(m2, d, f)[d["is_day"].to_numpy()]
    assert 300 < p2.mean() < 800                                  # satuan W/m², bukan k_c


def test_lstm_targets():
    d = _df(n_days=3)
    A = {"y": np.nan_to_num(d["y_kc"].to_numpy().reshape(3, 24)), "row_index": d.index.to_numpy().reshape(3, 24),
         "w_train": d["is_day"].to_numpy().reshape(3, 24).astype(float)}
    A["w_eval"] = A["w_train"].copy()
    y, w, _ = AB.lstm_targets(A, d, "kc")
    assert y is A["y"] and w is A["w_train"]
    d.loc[5 + 24, "y_ghi"] = np.nan; d.loc[10, "y_ghi"] = np.nan
    y, w, we = AB.lstm_targets(A, d, "ghi")
    assert np.isclose(y[0, 11], d.loc[11, "y_ghi"] / AB.GHI_SCALE) and w[0, 10] == 0 and w[0, 11] == 1


def test_boot_rmse_mbe_estimate_matches_direct():
    d = _df()
    d = d[d["is_day"]].copy()
    rng = np.random.default_rng(1)
    d["a"] = d["y_ghi"] + rng.normal(10, 30, len(d))
    d["b"] = d["y_ghi"] + rng.normal(0, 30, len(d))
    t = AB.boot_rmse_mbe(d, ["a", "b"], lambda R, B: {"R_a": R["a"], "B_a": B["a"], "dB": B["a"] - B["b"]}, n_boot=200)
    e = d["a"] - d["y_ghi"]
    assert np.isclose(t.loc["R_a", "estimasi"], np.sqrt((e ** 2).mean())) and np.isclose(t.loc["B_a", "estimasi"], e.mean())
    assert t.loc["dB", "CI_tanpa_0"] and t.loc["dB", "ci_low"] > 0


def test_dm_pairs_identical_and_holm():
    d = _df(); d = d[d["is_day"]].copy()
    d["a"] = d["y_ghi"] + 5; d["b"] = d["a"]; d["c"] = d["y_ghi"] + 50
    t = AB.holm_by(AB.dm_pairs(d, [("a", "b"), ("a", "c")], {"famili": "x"}), "famili")
    assert t.loc[0, "identik"] and t.loc[0, "p"] == 1.0 and t.loc[0, "signifikansi"] == "identik"
    assert t.loc[1, "DM"] < 0 and t.loc[1, "p_holm"] < 0.05


def test_violation_and_changed():
    d = _df(n_days=2)
    d["zenith"] = 30.0
    kz = {"edges": [0, 90], "values": [1.0]}
    raw = d["ghi_cs"].to_numpy() * 1.2              # semua jam siang di atas k_max
    raw[~d["is_day"].to_numpy()] = 5.0             # malam ≠ 0 → pelanggaran di "semua jam"
    assert AB.violation_pct(raw, d, kz, day_only=True) == 100
    assert AB.violation_pct(raw, d, kz, day_only=False) == 100
    assert AB.n_changed(raw, np.minimum(raw, d["ghi_cs"]), d["is_day"]) == int(d["is_day"].sum())
