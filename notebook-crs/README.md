# notebook-crs — latih ulang model dengan target CAMS (CRS)

Jalur terpisah dari hasil utama TA (NSRDB). Semua model (RF, XGBoost, LSTM) dilatih ulang dengan **target k_c dari
CAMS Radiation Service v4.6**, sesuai spesifikasi beku v1 (`configs/crs_spec.yaml`, md5 `aa744b658cf2ee43323fae67180ad78d`).
Hasil NSRDB, `features_all.parquet`, `predictions.parquet`, dan `models/best_params.json` tidak disentuh (dicek md5).

| Berkas | Isi |
|---|---|
| `notebook-crs/12_crs_train.ipynb` (+ `.py` jupytext) | baseline, tuning Optuna 30 trial × 5 konfigurasi, ensemble 5 seed, pilih strategi pohon di validasi 2022, latih pendek 2019–2021 |
| `notebook-crs/13_crs_test_xai.ipynb` (+ `.py`) | uji 2023–2025 **sekali jalan**: H1–H5, DM (Holm), CI bootstrap per hari, stratifikasi, pembanding NSRDB (skill & peringkat), XAI penuh, replikasi XAI (H4) |
| `src/crs_model.py` | H-model, ensemble, tuning yang bisa dilanjutkan, statistik uji, helper XAI |
| `tests/test_crs_model.py` | 7 tes |

## Cara menjalankan (laptop)

1. Salin isi zip ke akar repo `ta-solar-forecast` (folder `notebook-crs/`, `src/crs_model.py`, `tests/test_crs_model.py`).
2. `pytest tests/test_crs_model.py` → harus 7 lulus.
3. Prasyarat: notebook 11 sudah dijalankan (`data/processed/crs/features_crs.parquet`, `data/interim/crs_hourly_kc.parquet`,
   `results/crs/feature_freeze_crs.json`) dan md5 spesifikasi tercatat di `decisions.md` (sudah).
4. **Commit dulu** `notebook-crs/`, `src/crs_model.py`, `tests/test_crs_model.py`, supaya kode yang membuka data uji tercatat.
5. Buka `notebook-crs/12_crs_train.ipynb` → Run All. Jangan set variabel lingkungan `CRS_QUICK`.
   - Lama (tuning 150 trial + 25 pelatihan ensemble + 15 pelatihan latih pendek). **Boleh dihentikan kapan saja**:
     study Optuna disimpan di `models/crs/optuna_crs.db`, model dan prediksi tiap anggota langsung disimpan.
     Jalankan ulang dari atas dan langkah yang sudah selesai dilewati.
   - Notebook ini hanya menampilkan metrik **validasi 2022**. Salin baris `decisions.md` di sel terakhir.
6. Buka `notebook-crs/13_crs_test_xai.ipynb` → Run All, **sekali**. Notebook mencatat waktu pembukaan di
   `results/crs/test_dibuka.json`; kalau dijalankan lagi, muncul peringatan (run ulang hanya sah untuk perbaikan bug,
   dan hasil sebelum & sesudah dilaporkan).
7. Kirim balik: `results/crs/*_crs.csv`, `results/crs/strategy_selection.json`, `figures/crs/*.png`, dan dua baris `decisions.md`.

## Keluaran

`models/crs/` (model per konfigurasi × seed, normalizer LSTM, `best_params_crs.json`, `optuna_crs.db`; tidak di-commit),
`data/processed/crs/kc_members.parquet` dan `predictions_crs.parquet`, `results/crs/` (val_*, test_*, xai_*), `figures/crs/`.

## Detail implementasi yang tidak diatur spesifikasi (catat di decisions.md bila dipakai di laporan)

- **H-model:** satu model per jam target WIB. Jam dengan < 30 baris latih tidak dibuatkan model; prediksinya = `kc_clim`.
  Notebook 12 mencetak jumlah model jam.
- **Latih pendek (H2):** hanya strategi pohon **utama** (dipilih di validasi 2022) + LSTM, ensemble 5 seed, hyperparameter
  latih panjang. `kc_clim`, MOS, dan normalizer LSTM dihitung ulang dari 2019–2021 (skema A di B6); k_max(z) tetap.
- **GradientExplainer LSTM:** satu run per anggota ensemble (5 total, latar 100 hari latih, 500 titik), lalu dirata-rata.
  Di NSRDB: 5 seed GradientExplainer pada satu model.
- **H4:** hasil XAI NSRDB punya 7 kelompok; kelompok aerosol dibuang lalu peringkat dihitung ulang atas 6 kelompok.
  Shapley kelompok NSRDB dihitung dengan 7 pemain, jadi tidak persis sama dengan Shapley 6 kelompok (keterbatasan).
  CI ρ: bootstrap sampel CRS dan NSRDB secara independen.
- **Pembanding NSRDB** (bagian 6 notebook 13): NSRDB = seed tunggal, satu model; CRS = ensemble 5 seed, strategi terpilih.
  Yang dibandingkan hanya skill dan peringkat, bukan RMSE absolut.
- **Optuna dilanjutkan:** bila tuning terputus lalu dilanjutkan, urutan saran TPE bisa berbeda dengan run tanpa jeda.

## Uji asap (sudah dilakukan di data sintetis)

`CRS_QUICK=1` mengurangi trial, seed, epoch, dan sampel XAI, dan menulis ke subfolder `quick/`. Di notebook 13 mode ini
**ditolak** kecuali ada penanda `data/processed/crs/SINTETIS`, supaya data uji asli tidak terbuka di luar run resmi.
Angka dari uji asap tidak bermakna dan tidak boleh dipakai.

## Batasan untuk pemakaian operasional

Notebook ini menguji model secara jujur pada 2023–2025 (latih 2016–2021). Untuk peramalan tahun-tahun ke depan, model
nantinya dilatih ulang dengan semua tahun yang tersedia (termasuk 2022–2025) dan dipantau terhadap stasiun permukaan;
langkah itu bukan bagian dari notebook ini.
