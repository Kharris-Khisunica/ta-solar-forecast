"""Validasi dengan stasiun cuaca permukaan di ITB (Ambient Weather WS-5000, data INERSIA).

ANALISIS TAMBAHAN (pasca-hasil). Prediksi yang sudah ada tidak diubah dan tidak dilatih ulang.

Sensor radiasi WS-5000 berbasis fotodioda (akurasi pabrikan sekitar ±15 %), tanpa sertifikat
kalibrasi. Karena itu stasiun disebut "sensor permukaan berbiaya rendah", bukan acuan absolut.

Alur
----
1. ``load_raw``   : baca satu atau beberapa CSV ekspor dasbor (kolom ``waktu_WIB`` dst.), gabung,
                    buang baris ganda, ubah WIB -> UTC.
2. ``qc_minute``  : QC per sampel (kode hilang, baris pengisi nol, rentang fisis, radiasi 0 di siang
                    hari, nilai macet, batas fisis BSRN). Setiap aturan dicatat jumlahnya.
3. ``to_hourly``  : agregasi per jam dengan aturan yang SAMA dengan notebook 03 / ``clearsky.py``:
                    waktu efektif = timestamp + delta_min, resample period-ending
                    (closed=right, label=right), valid bila >= 5/6 sampel. Label = ``target_time_utc``.
4. ``attach_station`` / ``as_station_truth`` : gabung ke ``predictions.parquet`` agar fungsi
                    ``evaluate.py`` dipakai apa adanya (pola sama dengan ``himawari_area.as_truth``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HOURLY_RULE = dict(rule="1h", closed="right", label="right")

# nama kolom ekspor dasbor -> nama internal (dicocokkan dengan awalan, tidak peka huruf besar)
COLMAP = {
    "waktu": "time",
    "time": "time",          # ekspor API (kolom 'time'; zona waktu dicek dengan estimate_delta)
    "outsidetemp": "temp",
    "outsidedewpt": "dewpt",
    "outsidehumidity": "rh",
    "solarrad": "ghi",
    "uv": "uv",
    "rainrate": "rain_rate_in",
    "dailyrainmm": "rain_daily_mm",
}
VARS = ("temp", "dewpt", "rh", "ghi", "uv")
RANGES = {"temp": (5.0, 45.0), "dewpt": (0.0, 35.0), "rh": (5.0, 100.0), "uv": (0.0, 20.0)}


# ------------------------------------------------------------------ baca
def _rename(cols) -> dict:
    out = {}
    for c in cols:
        key = c.strip().lstrip("﻿").lower().replace(" ", "")
        for pre, name in COLMAP.items():
            if key.startswith(pre) and name not in out.values():
                out[c] = name
                break
    return out


def load_raw(paths, tz_local: str = "Asia/Jakarta") -> tuple[pd.DataFrame, dict]:
    """Baca dan gabung CSV mentah. Indeks = waktu UTC (tz-aware). Mengembalikan (df, info)."""
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    parts, per_file = [], []
    for p in sorted(paths):
        d = pd.read_csv(p, encoding="utf-8-sig")
        d = d.rename(columns=_rename(d.columns))
        missing = {"time", "ghi"} - set(d.columns)
        if missing:
            raise ValueError(f"{p.name}: kolom {missing} tidak ditemukan; kolom = {list(d.columns)}")
        d["time"] = pd.to_datetime(d["time"])
        per_file.append({"file": p.name, "rows": len(d), "first": str(d["time"].min()), "last": str(d["time"].max())})
        parts.append(d[[c for c in ["time", *VARS, "rain_rate_in", "rain_daily_mm"] if c in d]])
    d = pd.concat(parts, ignore_index=True).sort_values("time", kind="stable")
    n0 = len(d)
    d = d.drop_duplicates()
    n_exact = n0 - len(d)
    dup_t = d["time"].duplicated(keep="first")
    n_conflict = int(dup_t.sum())
    d = d[~dup_t]
    d.index = pd.DatetimeIndex(d.pop("time")).tz_localize(tz_local, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    d = d[d.index.notna()]
    d.index.name = "time_utc"
    for c in VARS:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    # file yang tepat 100.000 baris hampir pasti terpotong batas ekspor dasbor
    trunc = [f["file"] for f in per_file if f["rows"] in (100_000, 99_999, 100_001)]
    info = {"files": per_file, "rows_read": n0, "exact_duplicates": int(n_exact),
            "conflicting_duplicate_times": n_conflict, "rows_kept": int(len(d)),
            "first_utc": str(d.index.min()), "last_utc": str(d.index.max()),
            "possibly_truncated_files": trunc}
    return d, info


# ------------------------------------------------------------------ geometri matahari
def solar(index: pd.DatetimeIndex, lat: float, lon: float, alt: float) -> pd.DataFrame:
    """Zenit, GHI clear-sky Ineichen–Perez (Linke klimatologi) dan iradiasi ekstraterestrial normal."""
    import pvlib
    loc = pvlib.location.Location(lat, lon, tz="UTC", altitude=alt)
    sp = loc.get_solarposition(index)
    cs = loc.get_clearsky(index, model="ineichen", solar_position=sp)
    e0 = pvlib.irradiance.get_extra_radiation(index)
    return pd.DataFrame({"zenith": sp["apparent_zenith"].to_numpy(), "ghi_cs": cs["ghi"].to_numpy(),
                         "e0n": np.asarray(e0, float)}, index=index)


def _runs(values: pd.Series, index: pd.DatetimeIndex, max_gap_s: float = 180.0) -> pd.Series:
    """Lama (menit) setiap run nilai identik berturut-turut; run putus bila jeda > max_gap_s."""
    v = values.to_numpy()
    t = np.asarray((index - index[0]).total_seconds(), float) if len(index) else np.array([])
    new = np.ones(len(v), bool)
    new[1:] = (v[1:] != v[:-1]) | (np.diff(t) > max_gap_s) | ~np.isfinite(v[1:])
    rid = np.cumsum(new)
    dur = pd.Series(t).groupby(rid).transform(lambda x: x.max() - x.min()).to_numpy() / 60.0
    return pd.Series(dur, index=index)


# ------------------------------------------------------------------ QC per sampel
def qc_minute(d: pd.DataFrame, lat: float, lon: float, alt: float, zen_day: float = 80.0,
              stuck_min: float = 30.0, stuck_floor: float = 50.0,
              tz_local: str = "Asia/Jakarta") -> tuple[pd.DataFrame, pd.DataFrame]:
    """QC per sampel. Nilai yang gagal diganti NaN. Mengembalikan (data bersih + zenit/clear-sky, ringkasan).

    Aturan (urut):
      R1 kode hilang (x <= −999 atau x >= 9999, mis. −99999) -> NaN
      R2 baris pengisi: RH = 0 bersama suhu 0 °C atau −17,8 °C (= 0 °F), mustahil di ITB -> semua variabel NaN
      R3 di luar rentang fisis (RANGES); titik embun > suhu + 0,5 °C -> NaN
      R4 radiasi negatif -> NaN
      R5 radiasi = 0 saat zenit < zen_day (siang jelas) -> NaN (sensor mati / pengisi)
      R6 satu hari lokal tanpa radiasi > 0 sama sekali saat zenit < zen_day -> radiasi hari itu NaN
      R7 radiasi > stuck_floor (50 W/m²) macet di nilai sama >= stuck_min menit saat siang -> NaN
         (nilai sangat rendah yang datar wajar saat hujan lebat, resolusi sensor 1 W/m², jadi tidak dibuang)
      R8 radiasi > batas BSRN 'extremely rare' 1,2·E0n·cos(z)^1,2 + 50 -> NaN
    Puncak di atas clear-sky TIDAK dibuang per menit (cloud enhancement sah); diperiksa per jam
    dengan k_max(θ_z) di ``to_hourly``.
    """
    q = d.copy()
    rows = []

    def log(rule, var, mask):
        rows.append({"aturan": rule, "variabel": var, "n": int(np.asarray(mask).sum())})

    vars_ = [c for c in VARS if c in q]
    for c in vars_:
        m = (q[c] <= -999) | (q[c] >= 9999)
        log("R1 kode hilang", c, m); q.loc[m, c] = np.nan
    if {"temp", "rh"} <= set(q):
        # pengisi dasbor/API: RH = 0 bersama suhu 0 °C atau −17,8 °C (= 0 °F)
        m = (q["rh"] == 0) & ((q["temp"] == 0) | ((q["temp"] + 17.78).abs() < 0.05))
        log("R2 baris pengisi (RH=0 & suhu 0 °C/0 °F)", "semua", m); q.loc[m, vars_] = np.nan
    for c, (lo, hi) in RANGES.items():
        if c in q:
            m = q[c].notna() & ((q[c] < lo) | (q[c] > hi))
            log("R3 di luar rentang", c, m); q.loc[m, c] = np.nan
    if {"temp", "dewpt"} <= set(q):
        m = q["dewpt"] > q["temp"] + 0.5
        log("R3 titik embun > suhu", "dewpt", m); q.loc[m, "dewpt"] = np.nan

    s = solar(q.index, lat, lon, alt)
    q = q.join(s)
    g = q["ghi"]
    m = g < 0
    log("R4 radiasi negatif", "ghi", m); q.loc[m, "ghi"] = np.nan
    day = q["zenith"] < zen_day
    m = day & (q["ghi"] == 0)
    log("R5 radiasi 0 di siang hari", "ghi", m); q.loc[m, "ghi"] = np.nan
    local_day = q.index.tz_convert(tz_local).normalize()
    has_sun = (q["ghi"].where(day) > 0).groupby(local_day).transform("any").astype(bool)
    m = ~has_sun & q["ghi"].notna()
    log("R6 hari tanpa radiasi siang", "ghi", m); q.loc[m, "ghi"] = np.nan
    dur = _runs(q["ghi"], q.index)
    m = day & (q["ghi"] > stuck_floor) & (dur >= stuck_min)
    log(f"R7 radiasi macet >= {stuck_min:g} menit", "ghi", m); q.loc[m, "ghi"] = np.nan
    cosz = np.cos(np.deg2rad(q["zenith"].clip(upper=90)))
    erl = 1.2 * q["e0n"] * cosz ** 1.2 + 50
    m = q["ghi"] > erl
    log("R8 di atas batas BSRN", "ghi", m); q.loc[m, "ghi"] = np.nan
    summary = pd.DataFrame(rows)
    summary["persen_baris"] = 100 * summary["n"] / max(len(q), 1)
    return q, summary


# ------------------------------------------------------------------ cek waktu
def estimate_delta(q: pd.DataFrame, lat: float, lon: float, alt: float, lags=range(-30, 31),
                   zen_max: float = 75.0) -> pd.DataFrame:
    """Cari pergeseran waktu (menit) yang membuat rasio GHI/GHI_cs paling datar pada menit cerah.

    Menit cerah dideteksi dengan pvlib ``detect_clearsky`` (Reno & Hansen 2016) pada grid 1 menit.
    Δ ≈ 0 -> timestamp = waktu pengukuran (WIB benar). Pergeseran ±60 menit -> zona waktu salah.
    Kolom am/pm = rata-rata rasio pagi/sore; keduanya seimbang di Δ yang benar.
    """
    import pvlib
    s = q["ghi"].resample("1min").mean().interpolate(limit=3, limit_area="inside")
    sol = solar(s.index, lat, lon, alt)
    clr = pvlib.clearsky.detect_clearsky(s, sol["ghi_cs"], window_length=10)
    clr = pd.Series(np.asarray(clr, bool), index=s.index) & (sol["zenith"] < zen_max) & s.notna()
    x = s[clr]
    am = (x.index.tz_convert("Asia/Jakarta").hour < 12)
    out = []
    for lag in lags:
        cs = solar(x.index + pd.Timedelta(minutes=lag), lat, lon, alt)["ghi_cs"].to_numpy()
        r = x.to_numpy() / cs
        out.append({"delta_min": lag, "sd_rasio": float(np.std(r)), "rasio_pagi": float(r[am].mean()),
                    "rasio_sore": float(r[~am].mean()), "n_menit_cerah": int(len(r))})
    return pd.DataFrame(out).set_index("delta_min")


# ------------------------------------------------------------------ per jam
def to_hourly(q: pd.DataFrame, lat: float, lon: float, alt: float, delta_min: int = 0,
              min_frac: float = 5 / 6, step_min: int = 1, zenith_max: float = 85.0,
              kmax_edges=None, kmax_values=None, clear_window: int = 10) -> pd.DataFrame:
    """Agregasi per jam period-ending UTC (label = target_time_utc).

    Sampel dipetakan ke grid ``step_min`` menit (waktu efektif = timestamp + delta_min). Satu jam valid
    untuk variabel X bila >= min_frac sampel grid berisi. Clear-sky dihitung pada grid lengkap jam itu
    (pola ``clearsky.ineichen_hourly``). ``clear_frac`` = fraksi menit cerah (detect_clearsky) dalam jam itu,
    dipakai untuk menaksir faktor skala sensor TANPA melibatkan NSRDB.
    """
    import pvlib
    x = q[[c for c in VARS if c in q]].copy()
    x.index = x.index + pd.Timedelta(minutes=delta_min)
    g = x.resample(f"{step_min}min", closed="right", label="right").mean()
    full = pd.date_range(g.index.min().floor("h"), g.index.max().ceil("h"), freq=f"{step_min}min", tz="UTC")
    g = g.reindex(full)
    sol = solar(full, lat, lon, alt)
    per_h = 60 // step_min
    H = pd.DataFrame(index=g.resample(**HOURLY_RULE).mean().index)
    for c in g.columns:
        H[c] = g[c].resample(**HOURLY_RULE).mean()
        H[f"n_{c}"] = g[c].resample(**HOURLY_RULE).count()
        H[f"ok_{c}"] = H[f"n_{c}"] >= np.ceil(min_frac * per_h)
        H.loc[~H[f"ok_{c}"], c] = np.nan
    H["ghi_cs"] = sol["ghi_cs"].resample(**HOURLY_RULE).mean()
    H["zenith"] = sol["zenith"].resample(**HOURLY_RULE).mean()
    s = g["ghi"].interpolate(limit=3, limit_area="inside")
    clr = pvlib.clearsky.detect_clearsky(s.fillna(0), sol["ghi_cs"], window_length=clear_window)
    clr = pd.Series(np.asarray(clr, bool), index=full) & g["ghi"].notna()
    H["clear_frac"] = clr.resample(**HOURLY_RULE).sum() / per_h
    ok = (H["zenith"] < zenith_max) & (H["ghi_cs"] > 0) & H["ghi"].notna()
    H["kc"] = np.where(ok, H["ghi"] / H["ghi_cs"].where(H["ghi_cs"] > 0), np.nan)
    if kmax_edges is not None:
        edges, vals = np.asarray(kmax_edges, float), np.asarray(kmax_values, float)
        idx = np.searchsorted(edges, H["zenith"].to_numpy(), side="left") - 1
        km = np.full(len(H), np.nan)
        good = (idx >= 0) & (idx < len(vals))
        km[good] = vals[idx[good]]
        H["k_max"] = km
        H["over_kmax"] = H["kc"] > H["k_max"]
    else:
        H["over_kmax"] = False
    H["is_day"] = H["zenith"] < zenith_max
    # jam siang valid untuk validasi radiasi: cukup sampel dan tidak melebihi k_max(θ_z)
    H["st_ok"] = H["is_day"] & H["ok_ghi"] & ~H["over_kmax"].fillna(False)
    H.index.name = "target_time_utc"
    return H


def availability(H: pd.DataFrame, tz_local: str = "Asia/Jakarta") -> pd.DataFrame:
    """Jumlah jam siang valid per hari lokal dan fraksinya terhadap jam siang."""
    t = H.index.tz_convert(tz_local) - pd.Timedelta(hours=1)  # jam berakhir 01.00 milik hari yang sama
    day = pd.DatetimeIndex(t.date)
    a = pd.DataFrame({"jam_siang": H["is_day"].groupby(day).sum(),
                      "jam_valid": H["st_ok"].groupby(day).sum()})
    a["frac"] = a["jam_valid"] / a["jam_siang"].where(a["jam_siang"] > 0)
    return a


def clear_scale(q: pd.DataFrame, lat: float, lon: float, alt: float, zen_max: float = 70.0,
                by: str | None = "M", window_length: int = 10) -> pd.DataFrame:
    """Median rasio GHI stasiun / GHI_cs Ineichen pada MENIT cerah (pvlib detect_clearsky), zenit < zen_max.

    Nilai ≈ 1 berarti sensor sejalan dengan Ineichen saat langit cerah; penurunan bertahap antar bulan
    mengindikasikan sensor kotor (soiling) atau degradasi. Tidak memakai NSRDB, jadi tetap independen.
    Catatan: Ineichen memakai Linke klimatologi; rasio ≠ 1 juga bisa berasal dari aerosol, bukan sensor.
    """
    import pvlib
    s = q["ghi"].resample("1min").mean().interpolate(limit=3, limit_area="inside")
    sol = solar(s.index, lat, lon, alt)
    clr = pvlib.clearsky.detect_clearsky(s, sol["ghi_cs"], window_length=window_length)
    m = pd.Series(np.asarray(clr, bool), index=s.index) & (sol["zenith"] < zen_max) & s.notna()
    r = (s / sol["ghi_cs"])[m]
    agg = dict(n_menit="size", median_rasio="median", p25=lambda v: v.quantile(0.25),
               p75=lambda v: v.quantile(0.75))
    if by is None:
        return r.to_frame("r").agg({"r": list(agg.values())}).T.set_axis(list(agg), axis=1)
    key = pd.Index(r.index.tz_convert("Asia/Jakarta").strftime("%Y-%m" if by == "M" else "%Y-%m-%d"), name="periode")
    return r.groupby(key).agg(**agg)


# ------------------------------------------------------------------ gabung ke tabel prediksi
def attach_station(P: pd.DataFrame, H: pd.DataFrame, prefix: str = "st_") -> pd.DataFrame:
    """Tambahkan kolom stasiun ke tabel prediksi menurut target_time_utc (period-ending UTC)."""
    t = pd.DatetimeIndex(P["target_time_utc"])
    if t.tz is None:
        t = t.tz_localize("UTC")
    h = H.reindex(t)
    P = P.copy()
    cols = {"ghi": "ghi", "kc": "kc", "st_ok": "ok", "temp": "temp", "rh": "rh", "dewpt": "dewpt",
            "clear_frac": "clear_frac", "ghi_cs": "ghi_cs_st", "over_kmax": "over_kmax"}
    for src, dst in cols.items():
        if src in h:
            P[f"{prefix}{dst}"] = h[src].to_numpy()
    for c in (f"{prefix}ok", f"{prefix}over_kmax"):
        if c in P:
            P[c] = P[c].astype("boolean").fillna(False).astype(bool)
    return P


def common_rows(P: pd.DataFrame, pred_cols, prefix: str = "st_") -> pd.Series:
    """Baris yang valid untuk NSRDB (eval_valid) DAN stasiun, dan semua prediksi tersedia."""
    return (P["is_day"] & P["eval_valid"] & P["y_ghi"].notna() & P[f"{prefix}ok"]
            & P[f"{prefix}ghi"].notna() & P[list(pred_cols)].notna().all(axis=1))


def as_station_truth(P: pd.DataFrame, mask: pd.Series, prefix: str = "st_", scale: float = 1.0) -> pd.DataFrame:
    """Salinan P dengan y_ghi/y_kc diganti stasiun (opsional dibagi faktor skala sensor).
    eval_valid := mask, supaya ``evaluate.py`` dipakai apa adanya pada baris yang sama."""
    Q = P.copy()
    Q["y_ghi_nsrdb"], Q["y_kc_nsrdb"] = Q["y_ghi"], Q["y_kc"]
    Q["y_ghi"] = Q[f"{prefix}ghi"] / scale
    Q["y_kc"] = Q[f"{prefix}kc"] / scale
    Q["eval_valid"] = mask.reindex(Q.index, fill_value=False)
    return Q


def compare_sources(P: pd.DataFrame, mask: pd.Series, prefix: str = "st_", by: str | None = None) -> pd.DataFrame:
    """NSRDB vs stasiun pada baris mask. Selisih = NSRDB − stasiun (GHI W/m² dan k_c)."""
    d = P[mask].copy()

    def f(g):
        e = g["y_ghi"] - g[f"{prefix}ghi"]
        ek = g["y_kc"] - g[f"{prefix}kc"]
        r = np.corrcoef(g["y_ghi"], g[f"{prefix}ghi"])[0, 1] if len(g) > 2 else np.nan
        return pd.Series({"n": len(g), "rata2_stasiun": g[f"{prefix}ghi"].mean(), "rata2_nsrdb": g["y_ghi"].mean(),
                          "MBE": e.mean(), "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": e.abs().mean(),
                          "nRMSE_%": 100 * np.sqrt(np.mean(e ** 2)) / g[f"{prefix}ghi"].mean(), "r": r,
                          "MBE_kc": ek.mean(), "RMSE_kc": np.sqrt(np.nanmean(ek ** 2))})

    if by is None:
        return f(d).to_frame().T
    if by == "jam":
        key = d["target_hour_wib"]
    elif by == "bulan":
        key = pd.DatetimeIndex(d["target_day"]).to_period("M")
    elif by == "split":
        key = d["split"]
    else:
        key = d[by]
    return d.groupby(key).apply(f)


def rmse_diff_ci(P: pd.DataFrame, pred: str, truth_a: str, truth_b: str, mask: pd.Series,
                 n_boot: int = 2000, seed: int = 0) -> dict:
    """CI 95% bootstrap per hari untuk RMSE(pred vs truth_a) − RMSE(pred vs truth_b)."""
    d = P[mask]
    ea, eb = (d[pred] - d[truth_a]) ** 2, (d[pred] - d[truth_b]) ** 2
    day = d["target_day"]
    sa, sb, n = ea.groupby(day).sum(), eb.groupby(day).sum(), ea.groupby(day).size()
    rng = np.random.default_rng(seed)
    k = len(n)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, k, k)
        N = n.iloc[pick].sum()
        diffs[i] = np.sqrt(sa.iloc[pick].sum() / N) - np.sqrt(sb.iloc[pick].sum() / N)
    est = np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"selisih": float(est), "ci_low": float(lo), "ci_high": float(hi), "n_hari": int(k)}


def holm(p) -> np.ndarray:
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k])); adj[k] = run
    return adj
