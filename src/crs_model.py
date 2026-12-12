"""Varian CRS (target CAMS Radiation Service): strategi H-model, ensemble seed, tuning yang bisa dilanjutkan,
dan statistik uji. Dipakai notebook-crs/12_crs_train dan notebook-crs/13_crs_test_xai.

Spesifikasi beku: configs/crs_spec.yaml (penjelasan: docs/spesifikasi_varian_crs.md).

Antarmuka model seragam: setiap prediktor punya `predict(X, hours)` yang mengembalikan k_c.
- SingleModel : satu model, jam sebagai fitur (hours diabaikan).
- HourModel   : satu model per jam target WIB (H-model, strategi direct); hours wajib.
- Ensemble    : rata-rata k_c beberapa anggota (5 seed).
- BoundHours  : mengikat vektor jam ke prediktor supaya bisa dipakai fungsi XAI yang hanya memanggil predict(X).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import models as M

SEEDS = [42, 1, 2, 3, 4]
MIN_ROWS_HOUR = 30            # H-model: jam dengan < 30 baris latih tidak dibuatkan model (fallback kc_clim)
CONFIGS = {"rf_satu": ("rf", "satu_model"), "rf_h": ("rf", "h_model"),
           "xgb_satu": ("xgb", "satu_model"), "xgb_h": ("xgb", "h_model"),
           "lstm": ("lstm", "seq2seq_mimo")}


# ---------------------------------------------------------------- spesifikasi beku
def spec_md5(path) -> str:
    """md5 berkas dengan akhir baris dinormalisasi ke LF (Git di Windows bisa mengubah ke CRLF)."""
    return hashlib.md5(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_spec(root) -> tuple[dict, str]:
    """Muat configs/crs_spec.yaml dan pastikan md5-nya tercatat di decisions.md. Gagal → AssertionError."""
    import yaml
    root = Path(root)
    p = root / "configs" / "crs_spec.yaml"
    spec = yaml.safe_load(open(p, encoding="utf-8"))
    md5 = spec_md5(p)
    dec = (root / "decisions.md").read_text(encoding="utf-8", errors="replace")
    assert md5 in dec, (f"md5 spesifikasi {md5} belum tercatat di decisions.md — spesifikasi berubah atau belum dibekukan. "
                        "Jangan lanjut sebelum ini jelas.")
    return spec, md5


# ---------------------------------------------------------------- prediktor
class SingleModel:
    def __init__(self, model):
        self.model = model

    def predict(self, X: pd.DataFrame, hours=None) -> np.ndarray:
        return np.asarray(self.model.predict(X), float)


class HourModel:
    """Satu model per jam target WIB. Jam tanpa model (data latih < MIN_ROWS_HOUR) → k_c = kolom kc_clim."""

    def __init__(self, models: dict, fallback_col: str = "kc_clim"):
        self.models = {int(h): m for h, m in models.items()}
        self.fallback_col = fallback_col
        self.n_fallback = 0

    def predict(self, X: pd.DataFrame, hours) -> np.ndarray:
        assert hours is not None, "H-model butuh jam target untuk setiap baris"
        hours = np.asarray(hours).astype(int)
        assert len(hours) == len(X), f"jumlah jam ({len(hours)}) ≠ jumlah baris ({len(X)})"
        out = np.full(len(X), np.nan)
        for h in np.unique(hours):
            i = np.where(hours == h)[0]
            if h in self.models:
                out[i] = self.models[h].predict(X.iloc[i])
            elif self.fallback_col in X:
                out[i] = X[self.fallback_col].to_numpy(float)[i]
                self.n_fallback += len(i)
        return out


class Ensemble:
    """Rata-rata k_c anggota (spesifikasi §5: rata-rata prediksi k_c kelima seed, lalu clipping)."""

    def __init__(self, members: list):
        self.members = list(members)

    def predict(self, X: pd.DataFrame, hours=None) -> np.ndarray:
        return np.mean([m.predict(X, hours) for m in self.members], axis=0)


class BoundHours:
    """Prediktor dengan jam terikat, untuk fungsi XAI yang hanya memanggil predict(X).
    Bila len(X) = k·len(hours), jam diulang per blok (baris i*k + j → jam ke-i), sesuai xai.tabular_value_fn_bg."""

    def __init__(self, predictor, hours):
        self.predictor, self.hours = predictor, np.asarray(hours).astype(int)

    def predict(self, X) -> np.ndarray:
        n = len(X)
        if n == len(self.hours):
            h = self.hours
        else:
            assert n % len(self.hours) == 0, "jumlah baris bukan kelipatan jumlah jam"
            h = np.repeat(self.hours, n // len(self.hours))
        return self.predictor.predict(X, h)


def fit_tree(kind: str, strategy: str, params: dict, df: pd.DataFrame, feats, train_mask, seed: int,
             min_rows: int = MIN_ROWS_HOUR):
    """Latih RF/XGB pada target k_c (jam siang latih). strategy ∈ {satu_model, h_model}."""
    if strategy == "satu_model":
        return SingleModel(M.fit_model(kind, params, df, feats, train_mask, "kc", seed))
    if strategy != "h_model":
        raise ValueError(strategy)
    tr = train_mask & df["y_kc"].notna()
    models = {}
    for h, idx in df.index[tr].groupby(df.loc[tr, "target_hour_wib"]).items():
        if len(idx) >= min_rows:
            models[int(h)] = M.make_model(kind, params, seed).fit(df.loc[idx, feats], df.loc[idx, "y_kc"])
    return HourModel(models)


def predict_kc(predictor, df: pd.DataFrame, feats) -> np.ndarray:
    return predictor.predict(df[feats], df["target_hour_wib"].to_numpy())


def kc_to_ghi(kc, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(kc, float) * df["ghi_cs"].fillna(0).to_numpy()


def kc_days_to_rows(kc_days: np.ndarray, rows: np.ndarray, index) -> np.ndarray:
    """Keluaran LSTM [hari, 24] → vektor per baris tabel (urutan index)."""
    return pd.Series(np.asarray(kc_days).ravel(), index=np.asarray(rows).ravel()).reindex(index).to_numpy()


def rmse_mask(pred, y, mask) -> float:
    m = np.asarray(mask, bool)
    e = np.asarray(pred, float)[m] - np.asarray(y, float)[m]
    return float(np.sqrt(np.nanmean(e ** 2)))


# ---------------------------------------------------------------- simpan / muat
def save_predictor(obj, path) -> Path:
    import joblib
    p = Path(path).with_suffix(".joblib")
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, p)
    return p


def load_predictor(path):
    import joblib
    return joblib.load(Path(path).with_suffix(".joblib"))


# ---------------------------------------------------------------- Optuna yang bisa dilanjutkan
def run_study(objective, n_trials: int, seed: int, storage_path, study_name: str):
    """Study Optuna di SQLite: bila notebook terputus, menjalankan ulang melanjutkan sampai n_trials selesai.
    Catatan: urutan saran TPE setelah dilanjutkan bisa berbeda dengan run tanpa jeda (tidak memengaruhi validitas)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{Path(storage_path).resolve().as_posix()}"
    study = optuna.create_study(direction="minimize", study_name=study_name, storage=storage, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=seed))
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if n_trials - done > 0:
        study.optimize(objective, n_trials=n_trials - done)
    return study


def tree_objective(kind, strategy, df, feats, train_mask, val_mask, kz, seed):
    """Objektif spesifikasi: RMSE GHI validasi (mask evaluasi) setelah clipping, seed 42."""
    vm = np.asarray(val_mask, bool)
    y = df["y_ghi"].to_numpy()

    def obj(trial):
        p = M.search_space(trial, kind)
        model = fit_tree(kind, strategy, p, df, feats, train_mask, seed)
        pred = M.finalize(kc_to_ghi(predict_kc(model, df, feats), df), df, kz, do_clip=True)
        return rmse_mask(pred, y, vm)
    return obj


# ---------------------------------------------------------------- cache prediksi anggota ensemble
class MemberCache:
    """k_c tiap anggota (konfigurasi × seed) untuk semua baris, disimpan setelah setiap anggota selesai."""

    def __init__(self, path, index):
        self.path, self.index = Path(path), index
        self.df = pd.read_parquet(self.path) if self.path.exists() else pd.DataFrame(index=index)
        if len(self.df) and not self.df.index.equals(index):
            raise ValueError(f"{self.path} punya indeks berbeda dengan tabel fitur — hapus berkas itu lalu ulangi")

    @staticmethod
    def col(name: str, seed: int) -> str:
        return f"kc__{name}__s{seed}"

    def has(self, name, seed) -> bool:
        return self.col(name, seed) in self.df

    def put(self, name, seed, kc):
        self.df[self.col(name, seed)] = np.asarray(kc, float)
        self.df.to_parquet(self.path)

    def get(self, name, seed) -> np.ndarray:
        return self.df[self.col(name, seed)].to_numpy()

    def ensemble(self, name, seeds=SEEDS) -> np.ndarray:
        return np.mean([self.get(name, s) for s in seeds], axis=0)


# ---------------------------------------------------------------- statistik uji
def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order, m = np.argsort(p), len(p)
    adj, run = np.empty(m), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return adj


def star(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "tidak signifikan"


def common_mask(df: pd.DataFrame, cols, mask) -> pd.Series:
    return mask & df[list(cols)].notna().all(axis=1)


def bootstrap_days(df: pd.DataFrame, cols, mask, stat_fn, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Bootstrap per HARI target. stat_fn(dict kolom → RMSE) → dict besaran.
    Mengembalikan estimasi (data penuh) + CI 95% persentil untuk tiap besaran."""
    m = common_mask(df, cols, mask)
    d = df[m]
    se = pd.DataFrame({c: (d[c] - d["y_ghi"]) ** 2 for c in cols})
    day_sum = se.groupby(d["target_day"]).sum().to_numpy()
    day_n = d.groupby("target_day").size().to_numpy()
    cols = list(cols)

    def stats(pick):
        r = np.sqrt(day_sum[pick].sum(axis=0) / day_n[pick].sum())
        return stat_fn(dict(zip(cols, r)))

    est = stats(np.arange(len(day_n)))
    rng = np.random.default_rng(seed)
    boots = [stats(rng.integers(0, len(day_n), len(day_n))) for _ in range(n_boot)]
    B = pd.DataFrame(boots)
    out = pd.DataFrame({"estimasi": pd.Series(est), "ci_low": B.quantile(0.025), "ci_high": B.quantile(0.975)})
    out["n_hari"], out["n_jam"] = len(day_n), int(m.sum())
    return out


def skill_stats(models, refs):
    """stat_fn: RMSE tiap kolom + skill 1 − RMSE_model/RMSE_acuan."""
    def fn(r):
        out = {f"RMSE_{c}": r[c] for c in list(models) + list(refs)}
        for c in models:
            for b in refs:
                out[f"skill_{c}_vs_{b}"] = 1 - r[c] / r[b]
        return out
    return fn


def h2_stats(long: dict, short: dict):
    """stat_fn untuk H2. long/short: {'rf': kolom, 'xgb': kolom, 'lstm': kolom}.
    Δ_m = RMSE_pendek − RMSE_panjang; H2 didukung bila Δ_LSTM − Δ_RF > 0 dan Δ_LSTM − Δ_XGB > 0 (CI tidak memuat 0)."""
    def fn(r):
        d = {k: r[short[k]] - r[long[k]] for k in long}
        out = {f"delta_{k}": v for k, v in d.items()}
        out["delta_lstm_minus_rf"] = d["lstm"] - d["rf"]
        out["delta_lstm_minus_xgb"] = d["lstm"] - d["xgb"]
        return out
    return fn


def h2_verdict(tab: pd.DataFrame) -> str:
    ok = all(tab.loc[k, "ci_low"] > 0 for k in ("delta_lstm_minus_rf", "delta_lstm_minus_xgb"))
    return "DIDUKUNG" if ok else "TIDAK DIDUKUNG"


def rmse_by_year(df: pd.DataFrame, cols, mask) -> pd.DataFrame:
    m = common_mask(df, cols, mask)
    d = df[m]
    se = pd.DataFrame({c: (d[c] - d["y_ghi"]) ** 2 for c in cols})
    key = d["target_day"].dt.year.rename("tahun")
    res = np.sqrt(se.groupby(key).mean())
    res["n"] = d.groupby(key).size()
    return res


# ---------------------------------------------------------------- XAI
def lime_attrib_hours(predictor, X_train: pd.DataFrame, X: pd.DataFrame, hours, seed: int,
                      num_samples: int = 1000) -> pd.DataFrame:
    """Sama dengan xai.lime_attrib, tetapi setiap baris dijelaskan dengan jamnya sendiri (perlu untuk H-model)."""
    from lime.lime_tabular import LimeTabularExplainer
    med = X_train.median()
    ex = LimeTabularExplainer(X_train.fillna(med).to_numpy(), mode="regression", feature_names=list(X.columns),
                              discretize_continuous=False, random_state=seed)
    rows = []
    for (_, r), h in zip(X.fillna(med).iterrows(), np.asarray(hours).astype(int)):
        f = lambda a, h=h: predictor.predict(pd.DataFrame(a, columns=X.columns), np.full(len(a), h))  # noqa: E731
        e = ex.explain_instance(r.to_numpy(), f, num_features=X.shape[1], num_samples=num_samples)
        w = dict(e.as_map()[1])
        rows.append([w.get(i, 0.0) for i in range(X.shape[1])])
    return pd.DataFrame(rows, index=X.index, columns=X.columns)


def _tree_shap_one(model, X: pd.DataFrame, kind: str) -> pd.DataFrame:
    import xai
    return xai.xgb_shap(model, X) if kind == "xgb" else xai.rf_shap(model, X)


def tree_shap(predictor, X: pd.DataFrame, hours, kind: str) -> pd.DataFrame:
    """TreeSHAP pada skala k_c. Ensemble → rata-rata atribusi anggota (SHAP linear terhadap prediksi).
    H-model → atribusi tiap sampel dari model jam sampel itu; jam tanpa model → 0 (prediksi = kc_clim)."""
    if isinstance(predictor, Ensemble):
        return sum(tree_shap(m, X, hours, kind) for m in predictor.members) / len(predictor.members)
    if isinstance(predictor, SingleModel):
        return _tree_shap_one(predictor.model, X, kind)
    out = pd.DataFrame(0.0, index=X.index, columns=X.columns)
    hours = np.asarray(hours).astype(int)
    for h in np.unique(hours):
        if h in predictor.models:
            i = X.index[hours == h]
            out.loc[i] = _tree_shap_one(predictor.models[h], X.loc[i], kind).to_numpy()
    return out


def mean_value_fn(fns):
    """Fungsi nilai ensemble = rata-rata fungsi nilai anggota (nilai Shapley linear terhadap model)."""
    def fn(subsets):
        return np.mean([np.asarray(f(subsets)) for f in fns], axis=0)
    return fn


def drop_group_rerank(imp: pd.Series, groups) -> pd.Series:
    """Kepentingan kelompok dibatasi ke `groups` lalu diberi peringkat (1 = terpenting)."""
    return imp.reindex(groups).rank(ascending=False, method="average")


def rank_agreement(A: pd.DataFrame, B: pd.DataFrame, groups, n_boot: int = 1000, seed: int = 0) -> dict:
    """ρ Spearman dan Jaccard top-3 antara peringkat kelompok dua matriks |atribusi| (sampel × kelompok),
    CI 95% dengan bootstrap sampel kedua matriks secara independen (H4)."""
    from scipy.stats import spearmanr
    A, B = A[groups], B[groups]

    def jac(a, b):
        ta, tb = set(a.sort_values(ascending=False).index[:3]), set(b.sort_values(ascending=False).index[:3])
        return len(ta & tb) / len(ta | tb)

    rho = float(spearmanr(A.mean(), B.mean()).statistic)
    rng = np.random.default_rng(seed)
    rb, jb = [], []
    for _ in range(n_boot):
        a = A.iloc[rng.integers(0, len(A), len(A))].mean()
        b = B.iloc[rng.integers(0, len(B), len(B))].mean()
        rb.append(spearmanr(a, b).statistic)
        jb.append(jac(a, b))
    lo, hi = np.nanpercentile(rb, [2.5, 97.5])
    return {"rho": rho, "rho_ci_low": float(lo), "rho_ci_high": float(hi), "jaccard_top3": jac(A.mean(), B.mean()),
            "jaccard_top3_median_boot": float(np.median(jb)), "n_crs": len(A), "n_nsrdb": len(B)}


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
