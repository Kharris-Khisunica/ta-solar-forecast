"""Ablasi physical consistency varian CRS (notebook-crs/20): target GHI langsung vs k_c, dan efek clipping k_max(θ_z).

Analisis tambahan pasca-hasil. Modul ini tidak menulis berkas apa pun; cache diatur notebook.

- fit_tree_target : seperti crs_model.fit_tree, tetapi kolom target bisa y_kc atau y_ghi.
                    Dengan ycol="y_kc" hasilnya identik dengan crs_model.fit_tree (dicek di notebook dan tes).
- HourModelGHI    : H-model bertarget GHI; jam tanpa model → kc_clim · GHI_cs (padanan fallback kc_clim).
- lstm_targets    : target & bobot LSTM untuk k_c (= build_arrays) atau GHI/SKALA.
- boot_rmse_mbe   : bootstrap per HARI untuk RMSE dan MBE sekaligus (crs_model.bootstrap_days hanya RMSE).
- dm_pairs        : DM per hari (Newey–West) untuk daftar pasangan, Holm per famili.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import crs_model as C
import evaluate as E
import models as M

GHI_SCALE = 1000.0        # W/m²; target LSTM GHI = y_ghi / GHI_SCALE (penskalaan linear tetap, tanpa informasi fisika)


class GhiCache(C.MemberCache):
    """Cache prediksi GHI mentah (W/m²) tiap anggota; nama kolom ghi__<nama>__s<seed>."""

    @staticmethod
    def col(name: str, seed: int) -> str:
        return f"ghi__{name}__s{seed}"


class HourModelGHI(C.HourModel):
    """H-model bertarget GHI. Jam tanpa model (data latih < MIN_ROWS_HOUR) → kc_clim · ghi_cs."""

    def predict(self, X: pd.DataFrame, hours) -> np.ndarray:
        assert hours is not None, "H-model butuh jam target untuk setiap baris"
        hours = np.asarray(hours).astype(int)
        assert len(hours) == len(X)
        out = np.full(len(X), np.nan)
        for h in np.unique(hours):
            i = np.where(hours == h)[0]
            if h in self.models:
                out[i] = self.models[h].predict(X.iloc[i])
            elif {"kc_clim", "ghi_cs"} <= set(X.columns):
                out[i] = (X["kc_clim"].to_numpy(float) * X["ghi_cs"].fillna(0).to_numpy(float))[i]
                self.n_fallback += len(i)
        return out


def fit_tree_target(kind: str, strategy: str, params: dict, df: pd.DataFrame, feats, train_mask, seed: int,
                    ycol: str = "y_kc", min_rows: int = C.MIN_ROWS_HOUR):
    """Latih RF/XGB pada kolom target `ycol` (y_kc atau y_ghi), jam siang latih yang targetnya ada.
    Keluaran predict() dalam satuan target (k_c atau W/m²)."""
    assert ycol in ("y_kc", "y_ghi"), ycol
    tr = train_mask & df[ycol].notna()
    if strategy == "satu_model":
        return C.SingleModel(M.make_model(kind, params, seed).fit(df.loc[tr, feats], df.loc[tr, ycol]))
    if strategy != "h_model":
        raise ValueError(strategy)
    models = {}
    for h, idx in df.index[tr].groupby(df.loc[tr, "target_hour_wib"]).items():
        if len(idx) >= min_rows:
            models[int(h)] = M.make_model(kind, params, seed).fit(df.loc[idx, feats], df.loc[idx, ycol])
    return C.HourModel(models) if ycol == "y_kc" else HourModelGHI(models)


def lstm_targets(A: dict, df: pd.DataFrame, target: str, scale: float = GHI_SCALE):
    """(y, w_train, w_eval) berbentuk [hari, 24]. target="kc" → persis array build_arrays.
    target="ghi" → y = y_ghi / scale; bobot dibatasi ke jam yang y_ghi-nya ada."""
    if target == "kc":
        return A["y"], A["w_train"], A["w_eval"]
    assert target == "ghi", target
    g = df["y_ghi"].reindex(A["row_index"].ravel()).to_numpy(float).reshape(A["row_index"].shape)
    ok = np.isfinite(g).astype(float)
    return np.nan_to_num(g / scale), A["w_train"] * ok, A["w_eval"] * ok


def violation_pct(raw, df: pd.DataFrame, kz: dict, day_only: bool) -> float:
    """% pelanggaran batas fisis [0, k_max(z)·GHI_cs] (definisi evaluate.violation_rate)."""
    raw = np.asarray(raw, float)
    k, cs = M.kmax_array(df, kz), df["ghi_cs"].fillna(0).to_numpy()
    if day_only:
        m = df["is_day"].to_numpy(bool)
        raw, k, cs = raw[m], k[m], cs[m]
    return E.violation_rate(raw, cs, k)["pct_total"]


def boot_rmse_mbe(d: pd.DataFrame, cols, stat_fn, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Bootstrap per HARI target pada baris `d` (sudah dimask). stat_fn(R, B) → dict besaran, dengan
    R = {kolom: RMSE} dan B = {kolom: MBE}. Keluaran: estimasi + CI 95% persentil + n_hari, n_jam."""
    cols = list(cols)
    e = d[cols].to_numpy(float) - d["y_ghi"].to_numpy(float)[:, None]
    key = d["target_day"].to_numpy()
    g = pd.DataFrame(np.hstack([e ** 2, e]), index=key).groupby(level=0)
    s = g.sum().to_numpy()
    n = g.size().to_numpy().astype(float)
    k = len(cols)

    def stats(w):
        tot = w @ s
        nn = w @ n
        R = dict(zip(cols, np.sqrt(tot[:k] / nn)))
        B = dict(zip(cols, tot[k:] / nn))
        return stat_fn(R, B)

    nd = len(n)
    est = stats(np.ones(nd))
    rng = np.random.default_rng(seed)
    boots = [stats(np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(float)) for _ in range(n_boot)]
    Bt = pd.DataFrame(boots)
    out = pd.DataFrame({"estimasi": pd.Series(est), "ci_low": Bt.quantile(0.025), "ci_high": Bt.quantile(0.975)})
    out["CI_tanpa_0"] = (out["ci_low"] > 0) | (out["ci_high"] < 0)
    out["n_hari"], out["n_jam"] = nd, len(d)
    return out


def dm_pairs(d: pd.DataFrame, pairs, label: dict | None = None) -> pd.DataFrame:
    """DM per hari untuk pasangan (a, b) pada baris `d` (sudah dimask). stat < 0 → a lebih akurat.
    Pasangan yang galatnya identik di semua baris → DM = 0, p = 1, ditandai `identik`."""
    cols = sorted({c for p in pairs for c in p})
    se = pd.DataFrame({c: (d[c] - d["y_ghi"]) ** 2 for c in cols})
    Ls = se.groupby(d["target_day"]).mean()
    rows = []
    for a, b in pairs:
        same = bool(np.allclose(d[a].to_numpy(float), d[b].to_numpy(float), rtol=0, atol=1e-9))
        r = E.diebold_mariano(Ls[a], Ls[b])
        rows.append({**(label or {}), "a": a, "b": b, "identik": same, **r})
    return pd.DataFrame(rows)


def holm_by(df: pd.DataFrame, family_col: str) -> pd.DataFrame:
    df = df.copy()
    df["p_holm"] = df.groupby(family_col)["p"].transform(lambda s: C.holm(s.to_numpy()))
    df["signifikansi"] = np.where(df["identik"], "identik", df["p_holm"].map(C.star))
    return df


def n_changed(a, b, mask) -> int:
    """Jumlah baris (di mask) yang nilainya diubah clipping."""
    m = np.asarray(mask, bool)
    return int((np.abs(np.asarray(a, float)[m] - np.asarray(b, float)[m]) > 1e-9).sum())
