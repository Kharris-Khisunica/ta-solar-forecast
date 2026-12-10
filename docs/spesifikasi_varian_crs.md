# Spesifikasi beku — varian CRS (validasi eksternal)

**Versi 1 · ditetapkan 30 November 2026 · berkas mesin: `configs/crs_spec.yaml`**

Dokumen ini menetapkan **sebelum** data uji 2023–2025 dilihat bagaimana varian CRS dibangun, dilatih, dan dinilai. Tujuannya: hasil varian CRS menjadi uji yang bersih atas temuan dari NSRDB, bukan eksplorasi lanjutan. Setelah berkas ini di-commit, isinya tidak diubah. Setiap penyimpangan dicatat di `decisions.md` dengan label **PENYIMPANGAN SPEK CRS** beserta alasannya.

## 1. Tujuan

Varian CRS menjawab empat pertanyaan:

1. **Replikasi akurasi:** apakah urutan dan selisih kinerja RF, XGB, dan LSTM, serta keunggulan atas baseline, bertahan di sumber data lain dan tahun lain? (H1)
2. **Jumlah data:** dengan data latih dua kali lipat, apakah LSTM membaik lebih cepat daripada model pohon? Kurva belajar B6 di NSRDB mengatakan tidak; di sini diuji ulang secara konfirmatif. (H2)
3. **Strategi direct:** apakah satu model per jam target (H-model, seperti di draft) lebih baik daripada satu model dengan jam sebagai fitur? (H3)
4. **Replikasi XAI:** apakah peringkat kelompok fitur dan keselarasannya dengan urutan a priori bertahan? (H4)

Konsistensi fisis dilaporkan sebagai H5.

## 2. Data

| Komponen | Ketentuan | Alasan |
|---|---|---|
| Target | GHI CRS v4.6 (ADS), 15 menit, dirata-rata per jam period-ending; valid bila ≥ 3 dari 4 sampel | Setara aturan NSRDB "≥ 5/6" (paling banyak satu sampel hilang) |
| Clear-sky dan k_c | Ineichen, dihitung di titik tengah tiap interval CRS lalu dirata-rata per jam | Pipeline CRS konsisten di dalam dirinya; tidak mencampur waktu sampling NSRDB (lihat diagnostik 02b §8b) |
| Mask evaluasi | Zenit < 85°, `reliability_mean` ≥ 5/6, GHI ada | Padanan aturan NSRDB `interp_frac` ≤ 1/6. Di kode, `interp_frac` := 1 − `reliability_mean` |
| NWP | GFS 0,25° run 00 UTC, lead 18–39 jam, titik + 3×3; pemrosesan identik dengan 06 | Sama dengan NSRDB |
| Penerbitan | 12.00 WIB D-1; horizon 12–36 jam | Sama dengan NSRDB |

## 3. Pembagian data

| Peran | Tahun | Catatan |
|---|---|---|
| Latih | 2016–2021 (6 tahun) | |
| Validasi | 2022 | Tuning, early stopping LSTM, pemilihan strategi pohon |
| **Uji** | **2023–2025** | Dibuka **sekali** di notebook 13 |
| Latih pendek | 2019–2021 (3 tahun) | Hanya untuk H2; tahun terdekat ke validasi, seperti skema A di B6 |

Tidak ada refit pada latih + validasi setelah tuning, sama dengan keputusan #9 di NSRDB.

## 4. Fitur

- **27 fitur** = 31 fitur NSRDB dikurangi empat fitur meteorologi permukaan saat penerbitan yang tidak ada di CRS: `temperature_at_issue`, `relative_humidity_at_issue`, `dew_point_at_issue`, `aerosol_optical_depth_at_issue`. Keempatnya **dibuang, tidak diganti** dengan variabel lain.
- Yang dihitung ulang dari data latih CRS 2016–2021 saja: `kc_clim`, k_max per zenit (P99,9, prosedur T11, batas zenit sama), normalizer LSTM, dan MOS.
- Kanal sekuens LSTM tinggal `kc_f`, `kc_ok`, `cos_zen`, `hour_sin`, `hour_cos`.
- **Kelompok XAI:** kelompok *aerosol* hilang karena satu-satunya fiturnya dibuang. Urutan a priori enam kelompok lainnya tidak diubah: nwp_radiasi, nwp_awan, klimatologi, lag_observasi, geometri_waktu, termodinamika.

## 5. Model, tuning, dan ensemble

| Model | Strategi | Tuning (Optuna, validasi 2022) |
|---|---|---|
| RF | satu model **dan** H-model | 30 trial per strategi |
| XGB | satu model **dan** H-model | 30 trial per strategi |
| LSTM | Seq2Seq (MIMO) | 30 trial |

- **Anggaran tuning setara**: 30 trial untuk semua model. Di NSRDB anggarannya XGB 30, RF 15, LSTM 15.
- **H-model** memakai satu set hyperparameter bersama untuk semua jam; objektif tuning = RMSE gabungan semua jam.
- **Prediksi utama = ensemble 5 seed** (42, 1, 2, 3, 4): rata-rata prediksi k_c, lalu clipping. Seed tunggal 42 dilaporkan sebagai pembanding. Alasan: B1 dan B6 menunjukkan noise seed LSTM sekitar ±1–2,5 W/m², sebesar selisih antar model.
- **Pemilihan strategi pohon:** untuk RF dan XGB masing-masing, strategi dengan RMSE validasi 2022 (ensemble) lebih kecil menjadi konfigurasi **utama**. Strategi lainnya tetap dilaporkan.
- **Latih pendek** memakai hyperparameter dari latih panjang, tanpa tuning ulang.

## 6. Evaluasi uji (sekali jalan)

- Metrik: RMSE, MAE, MBE, R², skill terhadap klimatologi, persistence, dan MOS; CI bootstrap per hari (2000 ulangan); stratifikasi per tahun, jam, musim, dan kondisi langit.
- **Famili DM utama:** 15 perbandingan seperti NSRDB (3 pasangan ML + 3 ML × 4 baseline), koreksi Holm.
- **Famili DM sekunder:** H-model vs satu model (RF, XGB) dan latih pendek vs panjang (RF, XGB, LSTM), 5 perbandingan, Holm terpisah.
- **Pembandingan dengan NSRDB hanya lewat skill dan peringkat.** RMSE absolut antar sumber tidak dibandingkan, karena distribusi k_c CRS berbeda (lebih banyak jam sangat cerah dan sangat mendung; diagnostik 02b).
- Notebook 13 memeriksa bahwa md5 `configs/crs_spec.yaml` sama dengan yang tercatat di `decisions.md` sebelum menghitung metrik uji.

## 7. Hipotesis dan aturan baca

| | Hipotesis | Aturan baca (ditetapkan sekarang) |
|---|---|---|
| H1 | Peringkat dan keunggulan atas baseline | Deskriptif + DM famili utama; skill > 0 bila CI 95% di atas 0 |
| H2 | LSTM membaik lebih cepat dengan data lebih banyak | Δ_m = RMSE_pendek − RMSE_panjang. **Didukung** bila Δ_LSTM − Δ_RF > 0 **dan** Δ_LSTM − Δ_XGB > 0, dengan CI 95% bootstrap per hari tidak memuat 0. Dugaan dari B6: tidak didukung |
| H3 | H-model vs satu model | DM famili sekunder per model pohon |
| H4 | Replikasi XAI | ρ Spearman peringkat 6 kelompok (CRS uji vs NSRDB uji 2020) per model dan metode, dengan CI bootstrap; Jaccard top-3; ρ terhadap a priori |
| H5 | Konsistensi fisis | Pelanggaran batas setelah clipping = 0; pelanggaran sebelum clipping dilaporkan |

## 8. XAI (penuh, seperti notebook 09)

- Metode: TreeSHAP, LIME (fitur dan kelompok), Shapley kelompok eksak (titik pembanding rata-rata dan distribusi), GradientExplainer untuk LSTM, faithfulness deletion/insertion.
- Sampel: 200 jam siang valid dari uji 2023–2025, terstratifikasi musim × kondisi langit, seed 42.
- **Ensemble:** atribusi = rata-rata atribusi per seed. Ini sama persis dengan atribusi model ensemble untuk SHAP, Shapley kelompok, dan GradientExplainer karena ketiganya linear terhadap prediksi. LIME dijalankan langsung pada fungsi prediksi ensemble.
- **H-model:** atribusi tiap sampel diambil dari model jam sampel itu. Fitur jam bernilai konstan di dalam satu model sehingga atribusinya 0; ini dicatat saat membandingkan kelompok geometri_waktu.

## 9. Implementasi dan larangan

| Notebook | Isi | Menyentuh data uji? |
|---|---|---|
| 11_crs_build | GFS 2016–2025, fitur varian CRS, `kc_clim`, k_max | Tidak (fitur dibuat, statistik uji tidak ditampilkan) |
| 12_crs_train | Tuning, pelatihan, pemilihan strategi | Tidak |
| 13_crs_test_xai | Evaluasi uji sekali jalan + XAI | Ya, sekali |

Larangan:
- Menimpa `data/processed/features_all.parquet` atau isi `models/` milik NSRDB (md5 di `results/feature_freeze.json` diperiksa).
- Melihat statistik iradiasi 2023–2025 sebelum notebook 13.

Bug boleh diperbaiki. Bila ditemukan setelah notebook 13 dijalankan, hasil sebelum dan sesudah perbaikan keduanya dilaporkan.

## 10. Yang sengaja tidak termasuk

Ablasi 2×2×2, analisis pasca-hasil B1–B6, dan fitur baru dari mode expert CRS tidak dijalankan di varian CRS. Kalau nanti dikerjakan, statusnya pasca-hasil dan diberi label demikian.
