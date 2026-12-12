# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 12 — Varian CRS: latih ulang semua model dengan target CAMS (spesifikasi beku v1)
#
# Melatih ulang RF, XGBoost, dan LSTM dengan **target k_c dari CAMS Radiation Service (CRS v4.6)**, sesuai
# `configs/crs_spec.yaml` (penjelasan: `docs/spesifikasi_varian_crs.md`). Masukan: keluaran notebook 11
# (`data/processed/crs/features_crs.parquet`, `data/interim/crs_hourly_kc.parquet`, `results/crs/feature_freeze_crs.json`).
#
# | Bagian | Isi |
# |---|---|
# | 0 | Setup + **cek spesifikasi beku** + cek fitur = pembekuan notebook 11 |
# | 1 | Baseline: klimatologi, persistence, GFS mentah, MOS (dari latih CRS 2016–2021) |
# | 2 | Tuning Optuna 30 trial × 5 konfigurasi (RF/XGB satu model & H-model, LSTM); objektif RMSE validasi 2022, seed 42 |
# | 3 | Ensemble 5 seed (42, 1, 2, 3, 4) untuk RF & XGB, kedua strategi |
# | 4 | Ensemble 5 seed untuk LSTM Seq2Seq |
# | 5 | Prediksi ensemble + seed 42, metrik **validasi 2022**, pemilihan strategi pohon |
# | 6 | Latih pendek 2019–2021 (untuk H2): `kc_clim`, MOS, normalizer dihitung ulang dari subset; hyperparameter tetap |
# | 7 | Simpan prediksi + cek berkas NSRDB tidak tersentuh + baris `decisions.md` |
#
# **Integritas:** notebook ini **tidak menghitung statistik apa pun pada 2023–2025**. Prediksi untuk baris uji
# disimpan (dibutuhkan notebook 13), tetapi metrik hanya di validasi 2022. Uji dibuka sekali di notebook 13.
#
# **Waktu jalan:** panjang (tuning 5 × 30 trial + 25 pelatihan ensemble + 15 pelatihan latih pendek). Semua langkah
# **bisa dilanjutkan**: study Optuna disimpan di SQLite (`models/crs/optuna_crs.db`), model dan prediksi tiap
# anggota disimpan begitu selesai. Kalau terputus, jalankan ulang notebook dari atas; langkah yang sudah selesai dilewati.

# %% [markdown]
# ## 0. Setup + cek spesifikasi beku

# %%
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, yaml

ROOT = Path.cwd().parent if Path.cwd().name in ("notebooks", "notebook-crs") else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import importlib, evaluate as E, models as M, lstm as L, features as F, clearsky, crs_model as C
for mod in (clearsky, E, M, L, F, C): importlib.reload(mod)
from utils import set_seed

QUICK = os.environ.get("CRS_QUICK") == "1"        # HANYA untuk uji asap; angka laporan wajib QUICK = False
SPEC, SPEC_MD5 = C.check_spec(ROOT)
print(f"✓ Spesifikasi beku v{SPEC['versi']} ({SPEC['tanggal_ditetapkan']}), md5 {SPEC_MD5} tercatat di decisions.md")

CFG = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
PROC_C, RES_C, FIG_C = ROOT / "data/processed/crs", ROOT / "results/crs", ROOT / "figures/crs"
MOD_C = ROOT / "models" / "crs"
RES_BASE = RES_C
if QUICK:                                     # keluaran uji asap dipisah supaya tidak tercampur dengan run resmi
    RES_C, FIG_C, MOD_C = RES_C / "quick", FIG_C / "quick", MOD_C / "quick"
for d in (RES_C, FIG_C, MOD_C): d.mkdir(parents=True, exist_ok=True)
SEED = set_seed(CFG["seed"])
assert SEED == 42 == SPEC["ensemble"]["seed"][0]

FREEZE = json.loads((RES_BASE / "feature_freeze_crs.json").read_text(encoding="utf-8"))
assert FREEZE["spec_md5"] == SPEC_MD5, "feature_freeze_crs.json dibuat dengan spesifikasi lain — jalankan ulang notebook 11"
KZ = FREEZE["k_max_by_zenith"]                                         # k_max(z) dari latih CRS (notebook 11)
SEEDS = list(SPEC["ensemble"]["seed"])
N_TRIALS = dict(SPEC["tuning"]["trial"])
SHORT_YEARS = list(SPEC["split"]["latih_pendek"])
EPOCHS = {}                                                            # default lstm.train (150, patience 12)
if QUICK:
    SEEDS, N_TRIALS, EPOCHS = SEEDS[:2], {k: 2 for k in N_TRIALS}, {"max_epochs": 3, "patience": 2}
    print("⚠ QUICK = True — hanya uji asap, JANGAN dipakai untuk laporan")

df = pd.read_parquet(PROC_C / "features_crs.parquet")
hourly = pd.read_parquet(ROOT / "data/interim/crs_hourly_kc.parquet")
FEATS = M.feature_list(df, with_phys=True)
assert FEATS == FREEZE["fitur"] and len(FEATS) == SPEC["fitur"]["jumlah"], "Daftar fitur ≠ pembekuan notebook 11"
assert hashlib.md5((PROC_C / "features_crs.parquet").read_bytes()).hexdigest() == FREEZE["md5_features_crs"], \
    "features_crs.parquet berubah sejak notebook 11"
assert sorted(df["split"].dropna().unique()) == ["test", "train", "val"]
assert set(df.loc[df["split"] == "train", "target_day"].dt.year) == set(SPEC["split"]["latih"])
assert set(df.loc[df["split"] == "val", "target_day"].dt.year) == set(SPEC["split"]["validasi"])

TRAIN = (df["split"] == "train") & df["is_day"]
VALM = E.masks(df)["valid"] & (df["split"] == "val")                    # mask evaluasi validasi 2022
Y = df["y_ghi"].to_numpy()
CS = df["ghi_cs"].fillna(0).to_numpy()
OPTUNA_DB = MOD_C / "optuna_crs.db"
CACHE = C.MemberCache(PROC_C / ("kc_members_quick.parquet" if QUICK else "kc_members.parquet"), df.index)

# md5 berkas NSRDB sebelum mulai (dicek lagi di akhir)
NSRDB_FILES = [ROOT / "data/processed/features_all.parquet", ROOT / "data/processed/predictions.parquet",
               ROOT / "models/best_params.json"]
MD5_BEFORE = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in NSRDB_FILES if p.exists()}
print(f"{len(df):,} baris | {len(FEATS)} fitur | latih siang {int(TRAIN.sum()):,} | validasi valid {int(VALM.sum()):,}")
print(f"seed ensemble {SEEDS} | trial {N_TRIALS} | k_max(z) CRS {KZ['values']}")

# %% [markdown]
# ## 1. Baseline (MOS dan klimatologi dari latih CRS 2016–2021)

# %%
B = M.baselines(df, TRAIN)
P = df[["target_day", "target_hour_wib", "target_time_utc", "split", "y_ghi", "y_kc", "ghi_cs", "zenith",
        "is_day", "eval_valid"]].copy().join(B)
print(list(B))

# %% [markdown]
# ## 2. Tuning (Optuna, 30 trial per konfigurasi, validasi 2022, seed 42)
#
# Ruang cari sama dengan NSRDB (`models.search_space`, `lstm.search_space`). H-model memakai **satu set
# hyperparameter bersama** untuk semua jam; objektifnya RMSE gabungan semua jam. Hasil tersimpan di
# `models/crs/best_params_crs.json`; kalau berkas itu sudah ada untuk suatu konfigurasi, tuning dilewati.

# %%
BP_PATH = MOD_C / "best_params_crs.json"
BEST = json.loads(BP_PATH.read_text()) if BP_PATH.exists() else {}
TRIAL_KEY = {"rf_satu": "rf", "rf_h": "rf_h_model", "xgb_satu": "xgb", "xgb_h": "xgb_h_model", "lstm": "lstm"}

for name, (kind, strategy) in C.CONFIGS.items():
    if name == "lstm" or name in BEST:
        continue
    t0 = time.time()
    obj = C.tree_objective(kind, strategy, df, FEATS, TRAIN, VALM, KZ, SEED)
    st = C.run_study(obj, N_TRIALS[TRIAL_KEY[name]], SEED, OPTUNA_DB, f"crs_{name}")
    BEST[name] = st.best_params
    st.trials_dataframe().to_csv(RES_C / f"optuna_{name}.csv", index=False)
    BP_PATH.write_text(json.dumps(BEST, indent=2))
    print(f"{name}: {len(st.trials)} trial, RMSE val terbaik {st.best_value:.2f} W/m² ({time.time() - t0:.0f} dtk)")

# --- LSTM: susun tensor, normalizer dari hari latih CRS
A = L.build_arrays(hourly, df)
assert (A["seq_last_label"] == A["issue"]).all(), "Sekuens observasi melewati waktu penerbitan!"
assert A["seq_ch"] == ["kc_f", "kc_ok", "cos_zen", "hour_sin", "hour_cos"], f"kanal sekuens ≠ spesifikasi: {A['seq_ch']}"
TR, VA = (np.where(A["split"] == s)[0] for s in ("train", "val"))
NORM = L.Normalizer().fit(A, TR)
NORM.save(MOD_C / "lstm_normalizer.npz")
XS, XT = NORM.transform(A)
ROWS = A["row_index"]

if "lstm" not in BEST:
    vm = VALM.to_numpy()

    def lstm_obj(trial):
        p = L.search_space(trial)
        net, _ = L.train(p, XS, XT, A["y"], A["w_train"], A["w_eval"], TR, VA, SEED, **EPOCHS)
        kc = C.kc_days_to_rows(L.predict(net, XS, XT), ROWS, df.index)
        return C.rmse_mask(M.finalize(C.kc_to_ghi(kc, df), df, KZ, True), Y, vm)

    t0 = time.time()
    st = C.run_study(lstm_obj, N_TRIALS["lstm"], SEED, OPTUNA_DB, "crs_lstm")
    BEST["lstm"] = st.best_params
    st.trials_dataframe().to_csv(RES_C / "optuna_lstm.csv", index=False)
    BP_PATH.write_text(json.dumps(BEST, indent=2))
    print(f"lstm: {len(st.trials)} trial, RMSE val terbaik {st.best_value:.2f} W/m² ({time.time() - t0:.0f} dtk)")

display(pd.DataFrame({k: pd.Series(v) for k, v in BEST.items()}).T)

# %% [markdown]
# ## 3. Ensemble RF & XGB (5 seed × 2 strategi)

# %%
for name, (kind, strategy) in C.CONFIGS.items():
    if kind == "lstm":
        continue
    for s in SEEDS:
        path = MOD_C / f"{name}_s{s}"
        if CACHE.has(name, s) and path.with_suffix(".joblib").exists():
            continue
        t0 = time.time()
        model = C.fit_tree(kind, strategy, BEST[name], df, FEATS, TRAIN, s)
        C.save_predictor(model, path)
        CACHE.put(name, s, C.predict_kc(model, df, FEATS))
        extra = f", {len(model.models)} model jam" if strategy == "h_model" else ""
        print(f"{name} seed {s}: {time.time() - t0:.0f} dtk{extra}")
print("✓ RF & XGB selesai:", sorted(c for c in CACHE.df if not c.startswith("kc__lstm")))

# %% [markdown]
# ## 4. Ensemble LSTM (5 seed)

# %%
import torch
EPOCH_LOG = {}
for s in SEEDS:
    path = MOD_C / f"lstm_s{s}.pt"
    if CACHE.has("lstm", s) and path.exists():
        continue
    t0 = time.time()
    net, hist = L.train(BEST["lstm"], XS, XT, A["y"], A["w_train"], A["w_eval"], TR, VA, s, **EPOCHS)
    torch.save(net.state_dict(), path)
    CACHE.put("lstm", s, C.kc_days_to_rows(L.predict(net, XS, XT), ROWS, df.index))
    EPOCH_LOG[s] = len(hist)
    print(f"lstm seed {s}: {len(hist)} epoch, {time.time() - t0:.0f} dtk")

# %% [markdown]
# ## 5. Prediksi ensemble, metrik validasi 2022, pemilihan strategi pohon
#
# Prediksi utama = rata-rata k_c kelima seed → × GHI_cs → clipping `[0, k_max(z)·GHI_cs]`, malam = 0.
# Aturan pemilihan (spesifikasi §5): untuk RF dan XGB masing-masing, strategi dengan RMSE validasi 2022
# (ensemble) lebih kecil menjadi konfigurasi **utama**.

# %%
for name in C.CONFIGS:
    raw = C.kc_to_ghi(CACHE.ensemble(name, SEEDS), df)
    P[f"raw_{name}"] = raw
    P[f"pred_{name}"] = M.finalize(raw, df, KZ, do_clip=True)
    P[f"pred_{name}__s42"] = M.finalize(C.kc_to_ghi(CACHE.get(name, SEED), df), df, KZ, do_clip=True)

BASE = ["pred_clim", "pred_persist", "pred_gfs_raw", "pred_mos"]
CFG_COLS = [f"pred_{n}" for n in C.CONFIGS]
V = P[P["split"] == "val"]
tab_val = E.add_skill(E.evaluate(V, BASE + CFG_COLS + [f"{c}__s42" for c in CFG_COLS], mask_names=("valid",)),
                      refs=("pred_clim", "pred_persist", "pred_gfs_raw", "pred_mos"))
display(tab_val.loc["valid"].round(3))
tab_val.round(4).to_csv(RES_C / "val_main_crs.csv")

SEL = {}
for kind in ("rf", "xgb"):
    r = {st: tab_val.loc[("valid", f"pred_{kind}_{st}"), "RMSE"] for st in ("satu", "h")}
    SEL[kind] = min(r, key=r.get)
    print(f"{kind.upper()}: RMSE val 2022 satu model {r['satu']:.2f} | H-model {r['h']:.2f} → utama: "
          f"{'satu model' if SEL[kind] == 'satu' else 'H-model'}")
MAIN = {"rf": f"rf_{SEL['rf']}", "xgb": f"xgb_{SEL['xgb']}", "lstm": "lstm"}
for k, name in MAIN.items():
    P[f"pred_{k}"], P[f"raw_{k}"] = P[f"pred_{name}"], P[f"raw_{name}"]
C.write_json(RES_C / "strategy_selection.json",
             {"tanggal": str(pd.Timestamp.today().date()), "spec_md5": SPEC_MD5, "aturan": SPEC["pemilihan_strategi_pohon"]["aturan"],
              "rmse_val_2022": {n: float(tab_val.loc[("valid", f"pred_{n}"), "RMSE"]) for n in C.CONFIGS},
              "utama": MAIN, "seeds": SEEDS, "quick": QUICK})

# noise antar seed di validasi (pembanding untuk ensemble)
seed_rmse = pd.DataFrame({n: {s: C.rmse_mask(M.finalize(C.kc_to_ghi(CACHE.get(n, s), df), df, KZ, True), Y, VALM)
                              for s in SEEDS} for n in C.CONFIGS})
seed_rmse.index.name = "seed"
display(seed_rmse.describe().loc[["mean", "std", "min", "max"]].round(2))
seed_rmse.round(3).to_csv(RES_C / "val_seed_rmse_crs.csv")

# %% [markdown]
# ## 6. Latih pendek 2019–2021 (bahan H2)
#
# Seperti skema A di B6: hyperparameter **tetap** dari latih panjang; yang bergantung pada data latih dihitung ulang
# dari 2019–2021 saja (`kc_clim` fitur, MOS, normalizer LSTM). k_max(z) tetap dari latih panjang (ditetapkan di 11).
# Untuk RF dan XGB hanya strategi **utama** (dipilih di bagian 5) yang dilatih pendek. Ensemble 5 seed sama.

# %%
ZMAX = CFG["physics"]["zenith_max_deg"]
d2 = F.add_climatology(df.copy(), hourly, SHORT_YEARS, ZMAX)
TRAIN_S = TRAIN & d2["target_day"].dt.year.isin(SHORT_YEARS)
P["pred_mos_pendek"] = M.baselines(d2, TRAIN_S)["pred_mos"]
for kind in ("rf", "xgb"):
    name = MAIN[kind]
    for s in SEEDS:
        path = MOD_C / f"{name}_pendek_s{s}"
        if CACHE.has(f"{kind}_pendek", s) and path.with_suffix(".joblib").exists():
            continue
        t0 = time.time()
        model = C.fit_tree(kind, C.CONFIGS[name][1], BEST[name], d2, FEATS, TRAIN_S, s)
        C.save_predictor(model, path)
        CACHE.put(f"{kind}_pendek", s, C.predict_kc(model, d2, FEATS))
        print(f"{kind}_pendek ({name}) seed {s}: {time.time() - t0:.0f} dtk")

A2 = L.build_arrays(hourly, d2)
assert np.array_equal(A2["row_index"], ROWS), "urutan baris LSTM berubah"
TR_S = TR[np.isin(A2["days"][TR].year, SHORT_YEARS)]
NORM_S = L.Normalizer().fit(A2, TR_S)
NORM_S.save(MOD_C / "lstm_normalizer_pendek.npz")
XS2, XT2 = NORM_S.transform(A2)
for s in SEEDS:
    path = MOD_C / f"lstm_pendek_s{s}.pt"
    if CACHE.has("lstm_pendek", s) and path.exists():
        continue
    t0 = time.time()
    net, hist = L.train(BEST["lstm"], XS2, XT2, A2["y"], A2["w_train"], A2["w_eval"], TR_S, VA, s, **EPOCHS)
    torch.save(net.state_dict(), path)
    CACHE.put("lstm_pendek", s, C.kc_days_to_rows(L.predict(net, XS2, XT2), ROWS, df.index))
    print(f"lstm_pendek seed {s}: {len(hist)} epoch, {time.time() - t0:.0f} dtk")

for k in ("rf", "xgb", "lstm"):
    raw = C.kc_to_ghi(CACHE.ensemble(f"{k}_pendek", SEEDS), d2)
    P[f"raw_{k}_pendek"], P[f"pred_{k}_pendek"] = raw, M.finalize(raw, d2, KZ, do_clip=True)
V = P[P["split"] == "val"]
tab_short = E.evaluate(V, ["pred_rf", "pred_xgb", "pred_lstm", "pred_rf_pendek", "pred_xgb_pendek", "pred_lstm_pendek"],
                       mask_names=("valid",))
display(tab_short.loc["valid"][["n", "RMSE", "MAE", "MBE", "R2"]].round(3))
tab_short.round(4).to_csv(RES_C / "val_short_crs.csv")
print(f"Hari latih pendek: {len(TR_S)} (panjang {len(TR)})")

# %% [markdown]
# ## 7. Simpan prediksi + cek berkas NSRDB tidak tersentuh

# %%
out = PROC_C / ("predictions_crs_quick.parquet" if QUICK else "predictions_crs.parquet")
P.to_parquet(out)
md5_out = hashlib.md5(out.read_bytes()).hexdigest()
C.write_json(RES_C / "train_freeze_crs.json",
             {"tanggal": str(pd.Timestamp.today().date()), "spec_md5": SPEC_MD5, "md5_predictions_crs": md5_out,
              "best_params": BEST, "utama": MAIN, "seeds": SEEDS, "quick": QUICK,
              "kolom_prediksi": [c for c in P if c.startswith("pred_")]})
MD5_AFTER = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in NSRDB_FILES if p.exists()}
assert MD5_AFTER == MD5_BEFORE, "⚠ Berkas NSRDB berubah!"
v = tab_val.loc["valid"]
print(f"✓ Berkas NSRDB tidak berubah | {out.relative_to(ROOT)} (md5 {md5_out})")
print(f"""
Salin ke decisions.md:
- {pd.Timestamp.today():%Y-%m-%d} | Varian CRS (spek v1, md5 {SPEC_MD5}) dilatih: tuning Optuna {N_TRIALS} trial, ensemble seed {SEEDS}. RMSE validasi 2022 (ensemble, mask valid): """
      + ", ".join(f"{n} {v.loc[f'pred_{n}', 'RMSE']:.1f}" for n in C.CONFIGS)
      + f" W/m²; MOS {v.loc['pred_mos', 'RMSE']:.1f}. Strategi utama dipilih di validasi: RF = {MAIN['rf']}, XGB = {MAIN['xgb']}. Latih pendek {SHORT_YEARS[0]}–{SHORT_YEARS[-1]} selesai. Uji 2023–2025 belum dibuka. | results/crs/val_main_crs.csv, results/crs/strategy_selection.json | Bab IV (varian CRS)")
