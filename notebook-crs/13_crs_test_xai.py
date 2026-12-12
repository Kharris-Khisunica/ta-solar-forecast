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
# # 13 — Varian CRS: evaluasi uji 2023–2025 (sekali jalan) + XAI
#
# Membuka data uji CRS **satu kali**, sesuai `configs/crs_spec.yaml` §6–§8. Tidak melatih apa pun: semua model dan
# prediksi dari notebook 12.
#
# | Bagian | Isi | Hipotesis |
# |---|---|---|
# | 0 | Setup + cek md5 spesifikasi + catat waktu uji dibuka | |
# | 1 | Metrik uji (mask valid & all), skill vs 4 baseline, CI bootstrap per hari | H1 |
# | 2 | Diebold–Mariano: famili utama (15) dan sekunder (5), Holm terpisah | H1, H3 |
# | 3 | Latih pendek vs panjang: Δ RMSE + CI bootstrap per hari | H2 |
# | 4 | Konsistensi fisis: pelanggaran sebelum & sesudah clipping | H5 |
# | 5 | Stratifikasi per tahun, jam, musim, kondisi langit + gambar | |
# | 6 | Pembanding NSRDB: **hanya skill dan peringkat** | |
# | 7 | XAI penuh pada model utama (ensemble): TreeSHAP, LIME fitur & kelompok, Shapley kelompok eksak (rata-rata & distribusi), GradientExplainer LSTM, faithfulness | |
# | 8 | Replikasi XAI terhadap NSRDB uji 2020 + kesesuaian a priori | H4 |
# | 9 | Ringkasan + baris `decisions.md` | |
#
# Aturan baca ditetapkan di spesifikasi §7 sebelum data uji dilihat. Kalau ada bug yang ditemukan **setelah**
# notebook ini dijalankan, hasil sebelum dan sesudah perbaikan keduanya dilaporkan.

# %% [markdown]
# ## 0. Setup + cek spesifikasi + catat waktu uji dibuka

# %%
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, yaml
from scipy.stats import spearmanr

ROOT = Path.cwd().parent if Path.cwd().name in ("notebooks", "notebook-crs") else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import importlib, evaluate as E, models as M, xai as X, lstm as L, clearsky, crs_model as C
for mod in (clearsky, E, M, X, L, C): importlib.reload(mod)
from utils import set_seed

QUICK = os.environ.get("CRS_QUICK") == "1"         # HANYA untuk uji asap
SPEC, SPEC_MD5 = C.check_spec(ROOT)
CFG = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
PROC_C, RES_C, FIG_C, MOD_C, RES = (ROOT / "data/processed/crs", ROOT / "results/crs", ROOT / "figures/crs",
                                    ROOT / "models/crs", ROOT / "results")
SEED = set_seed(CFG["seed"])
SFX = "_quick" if QUICK else ""
FREEZE = json.loads((RES_C / "feature_freeze_crs.json").read_text(encoding="utf-8"))
if QUICK:
    # Uji asap HANYA boleh di data sintetis: QUICK pada data asli akan membuka data uji di luar run resmi.
    assert (PROC_C / "SINTETIS").exists(), "QUICK hanya untuk data sintetis. Untuk data asli jalankan dengan QUICK = False."
    RES_C, FIG_C, MOD_C = RES_C / "quick", FIG_C / "quick", MOD_C / "quick"
FIG_C.mkdir(parents=True, exist_ok=True)
TF = json.loads((RES_C / "train_freeze_crs.json").read_text(encoding="utf-8"))
assert TF["spec_md5"] == FREEZE["spec_md5"] == SPEC_MD5, "Keluaran 11/12 dibuat dengan spesifikasi lain"
assert TF["quick"] == QUICK, "Mode QUICK notebook 12 dan 13 berbeda"
KZ, FEATS, BEST, MAIN, SEEDS = FREEZE["k_max_by_zenith"], FREEZE["fitur"], TF["best_params"], TF["utama"], TF["seeds"]
N_BOOT = 200 if QUICK else 2000
LIME_SEEDS = list(range(2 if QUICK else 10))
N_XAI = 30 if QUICK else 200
K_BG, N_RAND = (8, 20) if QUICK else (50, 200)

# Catat pembukaan uji. Kalau sudah pernah dibuka, notebook tetap jalan tetapi memberi peringatan keras.
LOG = RES_C / "test_dibuka.json"
log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
if log:
    print(f"⚠ Data uji CRS SUDAH dibuka sebelumnya ({len(log)}×, pertama {log[0]['waktu']}). Run ini adalah run ulang: "
          "hanya sah untuk perbaikan bug, dan hasil sebelum & sesudah wajib dilaporkan (spesifikasi §9).")
log.append({"waktu": pd.Timestamp.now(tz="Asia/Jakarta").isoformat(), "spec_md5": SPEC_MD5,
            "md5_predictions_crs": TF["md5_predictions_crs"], "quick": QUICK})
C.write_json(LOG, log)

import hashlib
P = pd.read_parquet(PROC_C / f"predictions_crs{SFX}.parquet")
assert hashlib.md5((PROC_C / f"predictions_crs{SFX}.parquet").read_bytes()).hexdigest() == TF["md5_predictions_crs"], \
    "predictions_crs.parquet berubah sejak notebook 12"
BASE = ["pred_clim", "pred_persist", "pred_gfs_raw", "pred_mos"]
ML = ["pred_rf", "pred_xgb", "pred_lstm"]
PRED = BASE + ML
NAME = lambda c: c.replace("pred_", "")  # noqa: E731
T = P[P["split"] == "test"]
MASKS = E.masks(T)
print(f"✓ Spesifikasi v{SPEC['versi']} md5 {SPEC_MD5} | utama: {MAIN} | seed {SEEDS} | QUICK={QUICK}")
print(f"Uji {T['target_day'].min():%Y-%m-%d} s.d. {T['target_day'].max():%Y-%m-%d} | jam valid {int(MASKS['valid'].sum()):,}")

# %% [markdown]
# ## 1. Metrik uji, skill, CI bootstrap per hari (H1)
# Semua model dinilai pada baris yang sama (mask & semua prediksi tersedia). Skill > 0 dianggap ada bila CI 95% di atas 0.

# %%
ALLCFG = [f"pred_{n}" for n in C.CONFIGS] + [f"pred_{n}__s42" for n in C.CONFIGS]
tab = E.add_skill(E.evaluate(T, PRED), refs=BASE)
tab.round(4).to_csv(RES_C / "test_main_crs.csv")
display(tab.loc["valid"].round(3))
print("Sensitivitas (mask all):"); display(tab.loc["all"][["n", "RMSE", "MBE", "R2", "skill_vs_clim"]].round(3))

tab_cfg = E.add_skill(E.evaluate(T, BASE + ALLCFG), refs=BASE)
tab_cfg.round(4).to_csv(RES_C / "test_all_configs_crs.csv")
print("Semua konfigurasi (ensemble dan seed 42), mask valid:")
display(tab_cfg.loc["valid"][["n", "RMSE", "MAE", "MBE", "R2", "skill_vs_clim", "skill_vs_mos"]].round(3))

CI = {m: C.bootstrap_days(T, PRED, mask, C.skill_stats(ML, BASE), N_BOOT, SEED) for m, mask in MASKS.items()}
ci = pd.concat(CI, names=["mask", "besaran"])
ci.round(4).to_csv(RES_C / "test_bootstrap_ci_crs.csv")
sk = ci.loc["valid"]; sk = sk[sk.index.str.startswith("skill")].copy()
sk["skill_positif_CI"] = sk["ci_low"] > 0
display(sk.round(3))
H1_SKILL = bool(sk["skill_positif_CI"].all())
print("H1 (semua model ML skill > 0 terhadap keempat baseline, CI 95%):", "YA" if H1_SKILL else "TIDAK semua",
      "| model dengan skill positif terhadap semua baseline:",
      [m for m in ML if sk.loc[sk.index.str.startswith(f"skill_{m}_vs"), "skill_positif_CI"].all()])

# %% [markdown]
# ## 2. Diebold–Mariano (famili utama 15, famili sekunder 5; Holm terpisah)

# %%
rows = []
for mname, mask in MASKS.items():
    Ls = E.daily_sq_error(T, PRED, mask)
    pairs = [(a, b) for i, a in enumerate(ML) for b in ML[i + 1:]] + [(a, b) for a in ML for b in BASE]
    for a, b in pairs:
        rows.append({"mask": mname, "famili": "utama", "model": NAME(a), "vs": NAME(b), **E.diebold_mariano(Ls[a], Ls[b])})
SEC = [("pred_rf_h", "pred_rf_satu"), ("pred_xgb_h", "pred_xgb_satu"),
       ("pred_rf_pendek", "pred_rf"), ("pred_xgb_pendek", "pred_xgb"), ("pred_lstm_pendek", "pred_lstm")]
SECC = sorted({c for p in SEC for c in p})
for mname, mask in MASKS.items():
    Ls = E.daily_sq_error(T, SECC, mask)
    for a, b in SEC:
        rows.append({"mask": mname, "famili": "sekunder", "model": NAME(a), "vs": NAME(b), **E.diebold_mariano(Ls[a], Ls[b])})
dm = pd.DataFrame(rows)
dm["p_holm"] = dm.groupby(["mask", "famili"])["p"].transform(lambda s: C.holm(s.to_numpy()))
dm["signifikansi"] = dm["p_holm"].map(C.star)
assert dm[dm["mask"] == "valid"].groupby("famili").size().to_dict() == {"sekunder": 5, "utama": 15}
dm.round({"mean_diff": 2, "DM": 3, "p": 5, "p_holm": 5}).to_csv(RES_C / "test_dm_crs.csv", index=False)
display(dm[dm["mask"] == "valid"].round({"mean_diff": 1, "DM": 3, "p": 4, "p_holm": 4}))
print("DM: stat < 0 → model kiri lebih akurat. H3 dibaca dari dua baris pertama famili sekunder (H-model vs satu model).")

# %% [markdown]
# ## 3. H2 — latih pendek (2019–2021) vs panjang (2016–2021)
# Δ_m = RMSE_pendek − RMSE_panjang (uji). **Didukung** bila Δ_LSTM − Δ_RF > 0 **dan** Δ_LSTM − Δ_XGB > 0 dengan CI 95%
# bootstrap per hari tidak memuat 0 (aturan baca spesifikasi §7).

# %%
LONG = {"rf": "pred_rf", "xgb": "pred_xgb", "lstm": "pred_lstm"}
SHORT = {k: f"{v}_pendek" for k, v in LONG.items()}
H2 = C.bootstrap_days(T, list(LONG.values()) + list(SHORT.values()), MASKS["valid"], C.h2_stats(LONG, SHORT), N_BOOT, SEED)
H2.round(3).to_csv(RES_C / "test_h2_crs.csv")
display(H2.round(2))
H2_VERDICT = C.h2_verdict(H2)
print("H2 (LSTM membaik lebih cepat dengan data lebih banyak):", H2_VERDICT)

# %% [markdown]
# ## 4. H5 — konsistensi fisis

# %%
viol = {}
kz_t = M.kmax_array(T, KZ); cs_t = T["ghi_cs"].fillna(0).to_numpy(); day = T["is_day"].to_numpy()
for n in list(C.CONFIGS) + ["rf_pendek", "xgb_pendek", "lstm_pendek"]:
    raw, fin = T[f"raw_{n}"].to_numpy(), T[f"pred_{n}"].to_numpy()
    viol[n] = {"sebelum_clip_siang_%": E.violation_rate(raw[day], cs_t[day], kz_t[day])["pct_total"],
               "sebelum_clip_semua_jam_%": E.violation_rate(raw, cs_t, kz_t)["pct_total"],
               "setelah_clip_semua_jam_%": E.violation_rate(fin, cs_t, kz_t)["pct_total"]}
viol = pd.DataFrame(viol).T
display(viol.round(3)); viol.round(4).to_csv(RES_C / "test_violation_crs.csv")
H5_OK = bool((viol["setelah_clip_semua_jam_%"] == 0).all())
print("H5: pelanggaran setelah clipping = 0 untuk semua konfigurasi:", H5_OK)

# %% [markdown]
# ## 5. Stratifikasi (tahun, jam, musim, kondisi langit)

# %%
STRAT = {"tahun": C.rmse_by_year(T, PRED, MASKS["valid"])}
for by in ("jam", "musim", "kc_bin"):
    STRAT[by] = E.stratify(T, PRED, by)
for by, s in STRAT.items():
    s.round(2).to_csv(RES_C / f"test_strat_{by}_crs.csv")
    print(f"RMSE per {by}:"); display(s.round(1))

fig, ax = plt.subplots(1, 1 + len(ML), figsize=(5 * (1 + len(ML)), 4))
for c in PRED:
    ax[0].plot(STRAT["jam"].index, STRAT["jam"][c], marker="o", label=NAME(c))
ax[0].set(title="RMSE per jam WIB (uji CRS 2023–2025)", xlabel="jam WIB", ylabel="RMSE (W/m²)"); ax[0].legend(fontsize=7)
mv = MASKS["valid"]
for a, c in zip(ax[1:], ML):
    a.hexbin(T.loc[mv, "y_ghi"], T.loc[mv, c], gridsize=40, mincnt=1, cmap="Blues"); a.plot([0, 1200], [0, 1200], "k--", lw=.8)
    a.set(title=f"{NAME(c).upper()} vs CRS", xlabel="GHI CRS (W/m²)", ylabel="GHI prediksi (W/m²)")
plt.tight_layout(); plt.savefig(FIG_C / "test_rmse_by_hour_scatter_crs.png", dpi=150, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 6. Pembanding NSRDB (uji 2020) — hanya skill dan peringkat
# RMSE absolut antar sumber **tidak** dibandingkan (distribusi k_c CRS berbeda; spesifikasi §6).

# %%
ns = pd.read_csv(RES / "test_main.csv", index_col=[0, 1]).loc["valid"]
cr = tab.loc["valid"]
cmp_rows = []
for c in ML:
    row = {"model": NAME(c), "peringkat_RMSE_ML_NSRDB": int(ns.loc[ML, "RMSE"].rank()[c]),
           "peringkat_RMSE_ML_CRS": int(cr.loc[ML, "RMSE"].rank()[c])}
    for b in BASE:
        row[f"skill_vs_{NAME(b)}_NSRDB"] = 1 - ns.loc[c, "RMSE"] / ns.loc[b, "RMSE"]
        row[f"skill_vs_{NAME(b)}_CRS"] = 1 - cr.loc[c, "RMSE"] / cr.loc[b, "RMSE"]
    cmp_rows.append(row)
CMP = pd.DataFrame(cmp_rows).set_index("model")
display(CMP.T.round(3)); CMP.round(4).to_csv(RES_C / "test_vs_nsrdb_skill_rank.csv")
print("Catatan: NSRDB = model seed tunggal, strategi satu model; CRS = ensemble 5 seed, strategi terpilih di validasi.")

# %% [markdown]
# ## 7. XAI penuh pada model utama (ensemble)
#
# - Sampel: 200 jam siang valid uji, terstratifikasi musim × kondisi langit (`X.stratified_sample`, seed 42).
# - Ensemble: atribusi = rata-rata atribusi anggota (TreeSHAP, Shapley kelompok, GradientExplainer); LIME dijalankan
#   pada fungsi prediksi ensemble.
# - H-model: atribusi tiap sampel dari model jam sampel itu. Fitur jam konstan di dalam satu model sehingga
#   atribusinya 0 — catat saat membaca kelompok **geometri_waktu**.
# - Kelompok: 6 (aerosol hilang karena satu-satunya fiturnya dibuang).

# %%
import torch
df = pd.read_parquet(PROC_C / "features_crs.parquet")
hourly = pd.read_parquet(ROOT / "data/interim/crs_hourly_kc.parquet")
FMAP, APRIORI = X.load_apriori(ROOT / "configs" / "apriori_order.yaml")
GROUPS = [g for g in APRIORI.index if any(FMAP.get(f) == g for f in FEATS)]
assert GROUPS == list(SPEC["kelompok_xai"]["urutan_a_priori"]), f"kelompok ≠ spesifikasi: {GROUPS}"
APRIORI = APRIORI[GROUPS]
TRAIN = (df["split"] == "train") & df["is_day"]
cs = df["ghi_cs"].fillna(0).to_numpy()

# muat ensemble + cek identik dengan prediksi notebook 12
TAB = {k: C.Ensemble([C.load_predictor(MOD_C / f"{MAIN[k]}_s{s}") for s in SEEDS]) for k in ("rf", "xgb")}
for k, ens in TAB.items():
    d = np.nanmax(np.abs(M.finalize(C.kc_to_ghi(C.predict_kc(ens, df, FEATS), df), df, KZ, True) - P[f"pred_{k}"].to_numpy()))
    print(f"{k} ({MAIN[k]}): selisih maks vs notebook 12 {d:.4f} W/m²", "✓" if d < 1e-3 else "⚠")
A = L.build_arrays(hourly, df)
NORM = L.Normalizer.load(MOD_C / "lstm_normalizer.npz")
XS, XT = NORM.transform(A)
NETS = [L.load_net(MOD_C / f"lstm_s{s}.pt", BEST["lstm"], XS.shape[2], XT.shape[2]) for s in SEEDS]
ROWS = A["row_index"]
kc_l = np.mean([C.kc_days_to_rows(L.predict(n, XS, XT), ROWS, df.index) for n in NETS], axis=0)
d = np.nanmax(np.abs(M.finalize(kc_l * cs, df, KZ, True) - P["pred_lstm"].to_numpy()))
print(f"lstm: selisih maks vs notebook 12 {d:.4f} W/m²", "✓" if d < 1e-3 else "⚠")
MODELS = ["xgb", "rf", "lstm"]

test = df[(df["split"] == "test") & E.masks(df)["valid"]]
IDX = X.stratified_sample(test, N_XAI, SEED)
pd.Series(IDX, name="row").to_csv(RES_C / "xai_sample_idx_crs.csv", index=False)
Xs = df.loc[IDX, FEATS]
HRS = df.loc[IDX, "target_hour_wib"].to_numpy()
POS = {r: (dd, hh) for dd in range(ROWS.shape[0]) for hh, r in enumerate(ROWS[dd])}
DPOS = np.array([POS[r][0] for r in IDX]); HPOS = np.array([POS[r][1] for r in IDX])
sky = pd.cut(df.loc[IDX, "y_kc"], [-np.inf, .4, .8, np.inf], labels=["berawan", "sebagian", "cerah"])
display(pd.crosstab(df.loc[IDX, "target_day"].dt.month.map(X.SEASON), sky))

# %% [markdown]
# ### 7.1 Tingkat fitur — TreeSHAP & LIME (RF, XGB)

# %%
t0 = time.time()
SHAP_F = {k: C.tree_shap(TAB[k], Xs, HRS, k) for k in TAB}
X_train = df.loc[TRAIN, FEATS]
LIME_F = {k: {s: C.lime_attrib_hours(TAB[k], X_train, Xs, HRS, seed=s, num_samples=1000) for s in LIME_SEEDS} for k in TAB}
for k in TAB:
    SHAP_F[k].to_csv(RES_C / f"xai_shap_{k}_crs.csv"); pd.concat(LIME_F[k], names=["seed"]).to_csv(RES_C / f"xai_lime_{k}_crs.csv")
print(f"Tingkat fitur selesai {time.time() - t0:.0f} dtk")

# %% [markdown]
# ### 7.2 Tingkat kelompok — Shapley eksak (latar rata-rata & distribusi) + LIME kelompok (RF, XGB, LSTM)

# %%
seq_g = [L.SEQ_GROUPS[c] for c in A["seq_ch"]]; tgt_g = [L.TGT_GROUPS[c] for c in A["tgt_ch"]]
bgmean = df.loc[TRAIN, FEATS].mean()
TRD = np.where(A["split"] == "train")[0]
rng = np.random.default_rng(SEED)
BG_DAYS = np.sort(rng.choice(TRD, K_BG, replace=False))
bg_rows = ROWS[BG_DAYS][:, HPOS].T                                         # [sampel, K]: jam sama, hari latar
BG_TAB = df.loc[bg_rows.ravel(), FEATS].to_numpy(float).reshape(len(IDX), K_BG, len(FEATS))
VF = {}
for k in TAB:
    bound = C.BoundHours(TAB[k], HRS)
    VF[(k, "rata-rata")] = X.tabular_value_fn(bound, Xs, bgmean, FMAP, GROUPS)
    VF[(k, "distribusi")] = X.tabular_value_fn_bg(bound, Xs, BG_TAB, FMAP, GROUPS)
VF[("lstm", "rata-rata")] = C.mean_value_fn([L.lstm_value_fn(n, XS[DPOS], XT[DPOS], HPOS, seq_g, tgt_g, GROUPS) for n in NETS])
VF[("lstm", "distribusi")] = C.mean_value_fn([L.lstm_value_fn_bg(n, XS[DPOS], XT[DPOS], HPOS, seq_g, tgt_g, GROUPS,
                                                                 XS[BG_DAYS], XT[BG_DAYS]) for n in NETS])
PHI, VV = {}, {}
for key, fn in VF.items():
    t0 = time.time()
    phi, v = X.exact_group_shapley(fn, GROUPS, return_values=True)
    PHI[key], VV[key] = phi.set_axis(IDX), v
    print(f"Shapley kelompok {key}: {time.time() - t0:.0f} dtk")
LIME_G = {k: {s: pd.DataFrame(X.group_lime(VF[(k, "rata-rata")], len(GROUPS), 1000, s), index=IDX, columns=GROUPS)
              for s in LIME_SEEDS} for k in MODELS}
for k in MODELS:
    PHI[(k, "rata-rata")].to_csv(RES_C / f"xai_group_shapley_{k}_crs.csv")
    PHI[(k, "distribusi")].to_csv(RES_C / f"xai_group_shapley_dist_{k}_crs.csv")
    pd.concat(LIME_G[k], names=["seed"]).to_csv(RES_C / f"xai_group_lime_{k}_crs.csv")

# %% [markdown]
# ### 7.3 GradientExplainer LSTM (per anggota ensemble, lalu dirata-rata)

# %%
import copy, shap


class HourOut(torch.nn.Module):
    def __init__(self, net, h):
        super().__init__(); self.net, self.h = net, h

    def forward(self, xs, xt):
        return self.net(xs, xt)[:, self.h:self.h + 1]


def _as_inputs(sv):
    if isinstance(sv, list) and len(sv) == 1 and isinstance(sv[0], list):
        sv = sv[0]
    return [np.asarray(a)[..., 0] if np.asarray(a).ndim == ref.ndim + 1 else np.asarray(a) for a, ref in zip(sv, (XS, XT))]


SEQ_NAMES = [f"enc:{c}" for c in A["seq_ch"]]; TGT_NAMES = [f"dec:{c}" for c in A["tgt_ch"]]
CH_GROUP = dict(zip(SEQ_NAMES + TGT_NAMES, seq_g + tgt_g))
BG_GE = np.sort(np.random.default_rng(SEED).choice(TRD, min(100, len(TRD)), replace=False))
BG_T = [torch.from_numpy(XS[BG_GE]), torch.from_numpy(XT[BG_GE])]
NSAMP = 50 if QUICK else 500
t0 = time.time()
GE_M = []
for j, net in enumerate(NETS):
    phs = np.zeros((len(IDX),) + XS.shape[1:], np.float32); pht = np.zeros((len(IDX),) + XT.shape[1:], np.float32)
    for h in np.unique(HPOS):
        m = np.where(HPOS == h)[0]
        sv = shap.GradientExplainer(HourOut(net, int(h)), BG_T).shap_values(
            [torch.from_numpy(XS[DPOS[m]]), torch.from_numpy(XT[DPOS[m]])], nsamples=NSAMP, rseed=int(SEEDS[j] * 100 + h))
        phs[m], pht[m] = _as_inputs(sv)
    GE_M.append(pd.DataFrame(np.concatenate([phs.sum(1), pht.sum(1)], axis=1), index=IDX, columns=SEQ_NAMES + TGT_NAMES))
GE = sum(GE_M) / len(GE_M)
GE.to_csv(RES_C / "xai_ge_lstm_channel_crs.csv")
GE_G = GE.T.groupby(lambda c: CH_GROUP[c]).sum().T.abs().reindex(columns=GROUPS, fill_value=0.0)
print(f"GradientExplainer {len(NETS)} anggota × {len(IDX)} sampel: {time.time() - t0:.0f} dtk")

# %% [markdown]
# ### 7.4 Ringkasan kepentingan kelompok, stabilitas, faithfulness

# %%
G = {}
for k in TAB:
    G[(k, "fitur", "SHAP")] = X.group_abs(SHAP_F[k], FMAP)[GROUPS]
    G[(k, "fitur", "LIME")] = (sum(X.group_abs(LIME_F[k][s], FMAP) for s in LIME_SEEDS) / len(LIME_SEEDS))[GROUPS]
for k in MODELS:
    G[(k, "kelompok", "SHAP")] = PHI[(k, "rata-rata")].abs()[GROUPS]
    G[(k, "kelompok", "SHAP_distribusi")] = PHI[(k, "distribusi")].abs()[GROUPS]
    G[(k, "kelompok", "LIME")] = (sum(LIME_G[k][s].abs() for s in LIME_SEEDS) / len(LIME_SEEDS))[GROUPS]
G[("lstm", "kanal", "GradientExplainer")] = GE_G
imp = pd.DataFrame({f"{k}|{lv}|{m}": g.mean() / g.mean().sum() for (k, lv, m), g in G.items()}).loc[GROUPS]
summary = pd.concat({"porsi": imp.round(3), "peringkat": imp.rank(ascending=False).astype(int)}, axis=1)
summary.insert(0, ("a_priori", ""), APRIORI)
display(summary); summary.to_csv(RES_C / "xai_group_importance_crs.csv")

stab = {}
for (k, lv, m), g in G.items():
    stab[f"{k}|{lv}|{m}|std_bootstrap"] = X.bootstrap_rank_std(g, 1000, SEED)
for k in TAB:
    stab[f"{k}|fitur|LIME|std_antar_seed"] = pd.DataFrame({s: X.rank_groups(X.group_abs(LIME_F[k][s], FMAP)[GROUPS].mean()) for s in LIME_SEEDS}).std(axis=1)
for k in MODELS:
    stab[f"{k}|kelompok|LIME|std_antar_seed"] = pd.DataFrame({s: X.rank_groups(LIME_G[k][s].abs().mean()) for s in LIME_SEEDS}).std(axis=1)
stab = pd.DataFrame(stab).loc[GROUPS].round(3); stab.to_csv(RES_C / "xai_stability_crs.csv")

ax = imp.filter(like="|kelompok|SHAP").drop(columns=imp.filter(like="distribusi").columns) \
        .rename(columns=lambda c: c.split("|")[0].upper()).plot.barh(figsize=(8, 4.5))
ax.invert_yaxis(); ax.set_yticklabels([f"{g} (a priori {APRIORI[g]})" for g in GROUPS])
ax.set(title=f"Porsi kepentingan kelompok — Shapley eksak (uji CRS 2023–2025, {len(IDX)} sampel)", xlabel="porsi |φ|")
plt.savefig(FIG_C / "xai_group_importance_crs.png", dpi=150, bbox_inches="tight"); plt.show()

# faithfulness deletion/insertion (prosedur B4 notebook 10), nilai koalisi dari 7.2
MG, n = len(GROUPS), len(IDX); ar = np.arange(n)
def curves(order, Vm):
    full = Vm[-1]; dele, ins = [], []
    for j in range(MG + 1):
        pres = np.ones((n, MG), bool); pres[ar[:, None], order[:, :j]] = False
        dele.append(np.abs(full - Vm[X.coalition_index(pres), ar]))
        pres = np.zeros((n, MG), bool); pres[ar[:, None], order[:, :j]] = True
        ins.append(np.abs(full - Vm[X.coalition_index(pres), ar]))
    return np.array(dele), np.array(ins), np.abs(full - Vm[0])
def summ(dele, ins, scale):
    s = scale.mean()
    return {"deletion_AUC": dele[1:MG].mean(), "insertion_AUC": ins[1:MG].mean(),
            "deletion_AUC_norm": dele[1:MG].mean() / s, "insertion_AUC_norm": ins[1:MG].mean() / s}
ATT = {}
for k in TAB:
    ATT[(k, "TreeSHAP (fitur→kelompok)")] = G[(k, "fitur", "SHAP")]
    ATT[(k, "LIME fitur (→kelompok)")] = G[(k, "fitur", "LIME")]
for k in MODELS:
    ATT[(k, "Shapley kelompok (rata-rata)")] = G[(k, "kelompok", "SHAP")]
    ATT[(k, "Shapley kelompok (distribusi)")] = G[(k, "kelompok", "SHAP_distribusi")]
    ATT[(k, "LIME kelompok")] = G[(k, "kelompok", "LIME")]
ATT[("lstm", "GradientExplainer (|Σφ| kelompok)")] = GE_G
frows = []
rng = np.random.default_rng(SEED)
for k in MODELS:
    for op in ("rata-rata", "distribusi"):
        Vm = VV[(k, op)]
        rnd = [curves(rng.permuted(np.tile(np.arange(MG), (n, 1)), axis=1), Vm) for _ in range(N_RAND)]
        base = summ(np.mean([r[0] for r in rnd], 0), np.mean([r[1] for r in rnd], 0), rnd[0][2])
        frows.append({"model": k, "operator_hapus": op, "metode": "acak (pembanding)", **base})
        for (kk, meth), att in ATT.items():
            if kk != k:
                continue
            d_, i_, sc = curves(np.argsort(-att[GROUPS].to_numpy(), axis=1, kind="stable"), Vm)
            s = summ(d_, i_, sc)
            frows.append({"model": k, "operator_hapus": op, "metode": meth, **s,
                          "deletion_vs_acak": s["deletion_AUC"] - base["deletion_AUC"],
                          "insertion_vs_acak": s["insertion_AUC"] - base["insertion_AUC"],
                          "keuntungan_kandang": meth.startswith("Shapley") and f"({op})" in meth})
FA = pd.DataFrame(frows); FA.round(5).to_csv(RES_C / "xai_faithfulness_crs.csv", index=False)
display(FA[FA["operator_hapus"] == "distribusi"].sort_values(["model", "deletion_AUC"], ascending=[True, False])
        [["model", "metode", "deletion_AUC_norm", "insertion_AUC_norm", "keuntungan_kandang"]].round(4))

# %% [markdown]
# ## 8. H4 — replikasi XAI terhadap NSRDB uji 2020 + kesesuaian a priori
# ρ Spearman peringkat 6 kelompok (CRS uji vs NSRDB uji 2020) per model dan metode, CI bootstrap (sampel kedua sumber
# di-resample independen), Jaccard top-3, dan ρ terhadap a priori. Kelompok **aerosol** dibuang dari hasil NSRDB lalu
# peringkat dihitung ulang atas 6 kelompok. Catatan: Shapley kelompok NSRDB dihitung dengan 7 kelompok, jadi nilainya
# untuk 6 kelompok lain tidak persis sama dengan Shapley 6 kelompok; perbedaan ini dicatat sebagai keterbatasan.

# %%
def load_seed_mean(path, to_group):
    d = pd.read_csv(path, index_col=[0, 1])
    return to_group(d).groupby(level=1).mean()
NS = {}
for k in ("xgb", "rf"):
    NS[(k, "fitur", "SHAP")] = X.group_abs(pd.read_csv(RES / f"xai_shap_{k}.csv", index_col=0), FMAP)
    NS[(k, "fitur", "LIME")] = load_seed_mean(RES / f"xai_lime_{k}.csv", lambda d: X.group_abs(d, FMAP))
for k in MODELS:
    NS[(k, "kelompok", "SHAP")] = pd.read_csv(RES / f"xai_group_shapley_{k}.csv", index_col=0).abs()
    NS[(k, "kelompok", "LIME")] = load_seed_mean(RES / f"xai_group_lime_{k}.csv", lambda d: d.abs())
h4 = []
for key, ns_g in NS.items():
    cr_g = G[key]
    h4.append({"model": key[0], "tingkat": key[1], "metode": key[2], "pembanding": "NSRDB uji 2020",
               **C.rank_agreement(cr_g, ns_g, GROUPS, 1000, SEED)})
for (k, lv, m), g in G.items():
    h4.append({"model": k, "tingkat": lv, "metode": m, "pembanding": "a priori",
               **X.spearman_vs_apriori(g, APRIORI, n_boot=1000, seed=SEED)})
H4 = pd.DataFrame(h4)
display(H4.round(3)); H4.round(4).to_csv(RES_C / "xai_h4_replication_crs.csv", index=False)
rk = pd.DataFrame({f"{k}|{lv}|{m}|{src}": C.drop_group_rerank(g.mean(), GROUPS)
                   for (k, lv, m), ns_g in NS.items() for src, g in (("NSRDB", ns_g), ("CRS", G[(k, lv, m)]))})
rk.insert(0, "a_priori", APRIORI); display(rk.astype(float).round(1)); rk.to_csv(RES_C / "xai_h4_ranks_crs.csv")
print("Catatan H-model: bila RF/XGB utama = H-model, fitur jam konstan per model → atribusi geometri_waktu dari jam = 0.")
print("Strategi utama:", MAIN)

# %% [markdown]
# ## 9. Ringkasan

# %%
v = tab.loc["valid"]
h4s = H4[(H4["pembanding"] == "NSRDB uji 2020") & (H4["tingkat"] == "kelompok") & (H4["metode"] == "SHAP")].set_index("model")
print(f"""Salin ke decisions.md:
- {pd.Timestamp.today():%Y-%m-%d} | Uji CRS 2023–2025 DIBUKA (run ke-{len(log)}; spek md5 {SPEC_MD5}). RMSE (valid, n={int(v.iloc[0]['n'])}): """
      + " / ".join(f"{NAME(c)} {v.loc[c, 'RMSE']:.1f}" for c in PRED)
      + f""" W/m². H1 skill>0 vs 4 baseline semua ML: {'ya' if H1_SKILL else 'tidak semua'}. H2: {H2_VERDICT} (Δ LSTM−RF {H2.loc['delta_lstm_minus_rf','estimasi']:+.1f} [{H2.loc['delta_lstm_minus_rf','ci_low']:+.1f}; {H2.loc['delta_lstm_minus_rf','ci_high']:+.1f}], LSTM−XGB {H2.loc['delta_lstm_minus_xgb','estimasi']:+.1f} [{H2.loc['delta_lstm_minus_xgb','ci_low']:+.1f}; {H2.loc['delta_lstm_minus_xgb','ci_high']:+.1f}]). H5 pelanggaran setelah clipping 0: {H5_OK}. H4 ρ Shapley kelompok CRS vs NSRDB: {h4s['rho'].round(2).to_dict()}. | results/crs/test_*_crs.csv, results/crs/xai_*_crs.csv | Bab IV (varian CRS)""")
