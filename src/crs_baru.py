"""Uji model varian CRS pada data BARU (2026) yang tidak pernah dilihat saat latih, validasi, maupun uji.

ANALISIS TAMBAHAN (di luar spesifikasi beku v1). Tidak ada model yang dilatih ulang. Semua yang bergantung pada
data latih (kc_clim, MOS, normalizer LSTM, k_max(z), hyperparameter, bobot model) diambil apa adanya dari
keluaran notebook 11/12.

Pemakaian: notebook-crs/17_crs_data_baru.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- periode unduh
def month_chunks(first: str, last: str) -> list[tuple[str, str]]:
    """Potongan per bulan kalender [awal, akhir] (tanggal inklusif), bulan terakhir dipotong di `last`.
    Bulan yang belum lengkap mendapat nama berkas lain begitu `last` maju, jadi otomatis diunduh ulang."""
    a0, b0 = pd.Timestamp(first), pd.Timestamp(last)
    assert b0 >= a0, f"akhir {last} sebelum awal {first}"
    out, a = [], a0
    while a <= b0:
        b = min(a + pd.offsets.MonthEnd(0), b0)
        out.append((f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"))
        a = b + pd.Timedelta(days=1)
    return out


def next_segment(done: list[tuple[str, str]], first: str, last: str) -> tuple[str, str] | None:
    """Segmen tanggal run GFS berikutnya yang belum diminta. done = [(awal, akhir)] (tanggal run, inklusif)."""
    end = max((pd.Timestamp(b) for _, b in done), default=pd.Timestamp(first) - pd.Timedelta(days=1))
    a, b = end + pd.Timedelta(days=1), pd.Timestamp(last)
    return None if a > b else (f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}")


def gdex_date(a: str, b: str, run_hour: int = 0) -> str:
    return f"{pd.Timestamp(a):%Y%m%d}{run_hour:02d}00/to/{pd.Timestamp(b):%Y%m%d}{run_hour:02d}00"


# ---------------------------------------------------------------- CAMS per jam (sama dengan 02b + 11)
def crs_hourly_table(raw15: pd.DataFrame, lat, lon, elev, step: str, min_valid: int, zmax: float) -> pd.DataFrame:
    """15 menit CAMS → tabel per jam dengan kolom yang dipakai features.py (sama dengan crs_hourly_kc 11)."""
    import clearsky
    import crs as C
    h = C.to_hourly(raw15, lat, lon, elev, step, min_valid)
    ine = clearsky.ineichen_hourly(raw15.index - pd.Timedelta(minutes=C.STEP_MIN[step] / 2), lat, lon, elev, 0)
    h = h.join(ine.reindex(h.index))
    h["kc"] = clearsky.kc(h["ghi"], h["ineichen_ghi"], h["solar_zenith_angle"], zmax)
    return pd.DataFrame({"ghi": h["ghi"], "kc": h["kc"], "ghi_cs": h["ineichen_ghi"],
                         "solar_zenith_angle": h["solar_zenith_angle"],
                         "interp_frac": 1.0 - h["reliability_mean"],
                         "reliability_mean": h["reliability_mean"], "n_samples": h["n_samples"]}, index=h.index)


def extend_hourly(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Gabung per jam lama (2016–2025) dengan yang baru. Label yang sudah ada di data lama TIDAK ditimpa."""
    add = new.loc[~new.index.isin(old.index), old.columns]
    out = pd.concat([old, add]).sort_index()
    assert out.index.is_unique
    return out


def last_complete_day(hourly: pd.DataFrame, zmax: float, min_frac: float = 0.9) -> pd.Timestamp:
    """Hari WIB terakhir yang jam siangnya ≥ min_frac berisi GHI (hari yang belum lengkap tidak dievaluasi)."""
    wib = hourly.index.tz_convert("UTC") + pd.Timedelta(hours=7) - pd.Timedelta(minutes=1)
    day = pd.DatetimeIndex(wib.tz_localize(None).normalize())
    siang = hourly["solar_zenith_angle"] < zmax
    frac = hourly.loc[siang, "ghi"].notna().groupby(day[siang]).mean()
    # hari baru dianggap ada bila label terakhirnya (24.00 WIB = 17.00 UTC) sudah ada di data
    end_utc = (pd.DatetimeIndex(frac.index) + pd.Timedelta(hours=17)).tz_localize("UTC")
    ok = frac[(frac >= min_frac).to_numpy() & np.asarray(end_utc <= hourly.index.max())]
    return pd.Timestamp(ok.index.max())


# ---------------------------------------------------------------- GFS: inventaris & drift
def param_inventory(long: pd.DataFrame) -> pd.DataFrame:
    """Jumlah run 00 per bulan yang memuat tiap parameter (nama × jenis langkah). Parameter yang hilang
    di bulan tertentu (mis. setelah pergantian versi GFS) terlihat sebagai 0."""
    d = long.copy()
    d["bulan"] = pd.DatetimeIndex(d["init"]).tz_convert("UTC").strftime("%Y-%m")
    d["param"] = d["name"] + "|" + d["step_type"]
    return d.groupby(["param", "bulan"])["init"].nunique().unstack(fill_value=0)


def feature_drift(ref: pd.DataFrame, new: pd.DataFrame, feats) -> pd.DataFrame:
    """Per fitur: rata-rata & simpangan baku acuan, rata-rata baru, selisih terstandar (SMD), % NaN.
    |SMD| > 0,5 ditandai: distribusinya bergeser cukup jauh dari yang dilihat model saat latih."""
    rows = []
    for f in feats:
        a = ref[f].astype(float) if f in ref else pd.Series(dtype=float)
        b = new[f].astype(float) if f in new else pd.Series(np.nan, index=new.index)
        sd = a.std()
        rows.append({"fitur": f, "mean_acuan": a.mean(), "sd_acuan": sd, "mean_baru": b.mean(),
                     "SMD": (b.mean() - a.mean()) / sd if sd and np.isfinite(sd) and sd > 0 else np.nan,
                     "%NaN_acuan": 100 * a.isna().mean() if len(a) else np.nan, "%NaN_baru": 100 * b.isna().mean(),
                     "di_luar_rentang_latih_%": 100 * ((b < a.min()) | (b > a.max())).mean() if len(a) else np.nan})
    out = pd.DataFrame(rows).set_index("fitur")
    out["tanda"] = np.where(out["SMD"].abs() > 0.5, "⚠ bergeser", np.where(out["%NaN_baru"] > 5, "⚠ banyak NaN", ""))
    return out


def monthly_drift(ref: pd.DataFrame, new: pd.DataFrame, feats) -> pd.DataFrame:
    """SMD per bulan kalender: fitur baru bulan m dibanding fitur acuan bulan m yang sama (menghapus musim)."""
    out = {}
    mr, mn = ref["target_day"].dt.month, new["target_day"].dt.month
    for m in sorted(mn.unique()):
        a, b = ref[mr == m], new[mn == m]
        out[f"{b['target_day'].dt.year.iloc[0]}-{m:02d}"] = {
            f: (b[f].mean() - a[f].mean()) / a[f].std() if f in b and a[f].std() > 0 else np.nan for f in feats}
    return pd.DataFrame(out)


# ---------------------------------------------------------------- evaluasi
def by_month(df: pd.DataFrame, cols, mask) -> pd.DataFrame:
    """RMSE dan MBE per bulan (baris sama untuk semua kolom)."""
    m = mask & df[list(cols)].notna().all(axis=1)
    d = df[m]
    key = pd.Index(d["target_day"].dt.strftime("%Y-%m"), name="bulan")
    out = {}
    for c in cols:
        e = d[c] - d["y_ghi"]
        out[(c.replace("pred_", ""), "RMSE")] = np.sqrt((e ** 2).groupby(key).mean())
        out[(c.replace("pred_", ""), "MBE")] = e.groupby(key).mean()
    res = pd.DataFrame(out)
    res[("n", "jam")] = key.value_counts().sort_index()
    return res


def daily_energy(day_rows: pd.DataFrame, cols) -> pd.Series:
    """Energi harian kWh/m² (jumlah GHI per jam ÷ 1000) untuk observasi dan setiap prediksi."""
    s = {"aktual": day_rows["y_ghi"].sum(min_count=1) / 1000}
    for c in cols:
        s[c.replace("pred_", "")] = day_rows[c].sum(min_count=1) / 1000
    return pd.Series(s)


def files_fingerprint(paths) -> dict:
    """Ukuran + waktu ubah tiap berkas (cek cepat bahwa model tersimpan tidak tersentuh)."""
    out = {}
    for p in paths:
        st = p.stat()
        out[p.name] = (st.st_size, int(st.st_mtime))
    return out
