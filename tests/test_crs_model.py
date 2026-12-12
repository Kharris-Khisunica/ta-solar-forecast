"""Tes src/crs_model.py (varian CRS: H-model, ensemble, statistik uji)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crs_model as C  # noqa: E402


class Const:
    def __init__(self, v):
        self.v = v

    def predict(self, X):
        return np.full(len(X), self.v, float)


def _df(n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-01-01", periods=n_days, freq="D")
    d = pd.DataFrame({"target_day": np.repeat(days, 24), "target_hour_wib": np.tile(np.arange(1, 25), n_days)})
    d["is_day"] = d["target_hour_wib"].between(7, 18)
    d["f1"] = rng.normal(size=len(d))
    d["kc_clim"] = 0.6
    d["y_kc"] = np.where(d["is_day"], 0.5 + 0.02 * d["target_hour_wib"] + 0.1 * d["f1"], np.nan)
    d["ghi_cs"] = np.where(d["is_day"], 800.0, 0.0)
    d["y_ghi"] = d["y_kc"] * d["ghi_cs"]
    return d


def test_hour_model_routes_by_hour_and_falls_back():
    hm = C.HourModel({7: Const(0.1), 8: Const(0.2)})
    X = pd.DataFrame({"kc_clim": [0.5, 0.5, 0.5]})
    out = hm.predict(X, [8, 7, 9])
    assert np.allclose(out, [0.2, 0.1, 0.5]) and hm.n_fallback == 1


def test_fit_tree_h_model_one_model_per_day_hour():
    d = _df()
    tr = d["is_day"]
    hm = C.fit_tree("xgb", "h_model", {"n_estimators": 10, "max_depth": 2}, d, ["f1", "kc_clim"], tr, seed=0)
    assert sorted(hm.models) == list(range(7, 19))
    p = C.predict_kc(hm, d, ["f1", "kc_clim"])
    assert np.isfinite(p).all()
    # model jam 12 belajar level jam 12, berbeda dengan jam 7
    m7 = p[(d["target_hour_wib"] == 7).to_numpy()].mean(); m12 = p[(d["target_hour_wib"] == 12).to_numpy()].mean()
    assert m12 - m7 > 0.05


def test_ensemble_is_mean_and_bound_hours_repeats():
    ens = C.Ensemble([C.SingleModel(Const(0.2)), C.SingleModel(Const(0.4))])
    assert np.allclose(ens.predict(pd.DataFrame({"a": [1, 2]})), 0.3)
    hm = C.HourModel({7: Const(1.0), 8: Const(2.0)})
    b = C.BoundHours(hm, [7, 8])
    assert np.allclose(b.predict(pd.DataFrame({"a": range(4)})), [1, 1, 2, 2])   # K = 2 latar per sampel
    assert np.allclose(b.predict(pd.DataFrame({"a": range(2)})), [1, 2])


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(C.holm(p), [0.04, 0.09, 0.09, 0.2])


def test_bootstrap_days_and_h2_rule():
    d = _df(100)
    rng = np.random.default_rng(1)
    m = d["is_day"]
    for k, s_long, s_short in (("rf", 50, 60), ("xgb", 50, 60), ("lstm", 50, 90)):
        d[f"pred_{k}"] = d["y_ghi"] + rng.normal(0, s_long, len(d))
        d[f"pred_{k}_pendek"] = d["y_ghi"] + rng.normal(0, s_short, len(d))
    long = {k: f"pred_{k}" for k in ("rf", "xgb", "lstm")}
    short = {k: f"{v}_pendek" for k, v in long.items()}
    tab = C.bootstrap_days(d, list(long.values()) + list(short.values()), m, C.h2_stats(long, short), 300, 0)
    assert tab.loc["delta_lstm", "estimasi"] > tab.loc["delta_rf", "estimasi"]
    assert C.h2_verdict(tab) == "DIDUKUNG"
    assert tab["n_hari"].iloc[0] == 100
    # tanpa beda kecepatan → tidak didukung
    d["pred_lstm_pendek"] = d["y_ghi"] + rng.normal(0, 60, len(d))
    tab2 = C.bootstrap_days(d, list(long.values()) + list(short.values()), m, C.h2_stats(long, short), 300, 0)
    assert C.h2_verdict(tab2) == "TIDAK DIDUKUNG"


def test_member_cache_roundtrip(tmp_path):
    idx = pd.RangeIndex(5)
    c = C.MemberCache(tmp_path / "m.parquet", idx)
    c.put("rf_satu", 42, np.arange(5)); c.put("rf_satu", 1, np.arange(5) + 2)
    c2 = C.MemberCache(tmp_path / "m.parquet", idx)
    assert c2.has("rf_satu", 42) and not c2.has("rf_satu", 3)
    assert np.allclose(c2.ensemble("rf_satu", [42, 1]), np.arange(5) + 1)
    with pytest.raises(ValueError):
        C.MemberCache(tmp_path / "m.parquet", pd.RangeIndex(6))


def test_rank_agreement_identical_is_one():
    rng = np.random.default_rng(0)
    g = ["a", "b", "c", "d"]
    A = pd.DataFrame(np.abs(rng.normal(size=(50, 4))) * [4, 3, 2, 1], columns=g)
    r = C.rank_agreement(A, A.copy(), g, n_boot=50)
    assert r["rho"] == pytest.approx(1.0) and r["jaccard_top3"] == 1.0
