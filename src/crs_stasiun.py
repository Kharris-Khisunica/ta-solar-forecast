"""Validasi target satelit (CAMS/CRS dan NSRDB) dan prediksi varian CRS terhadap stasiun INERSIA ITB.

ANALISIS TAMBAHAN (pasca-hasil). Tidak ada model yang dilatih ulang.

Stasiun WS-5000 = fotodioda tanpa kalibrasi (±15 % pabrikan; pada menit cerah ±10 % di bawah Ineichen).
Karena itu penilaian "target mana yang lebih dekat ke permukaan" bertumpu pada ukuran yang TIDAK
bergantung pada skala sensor (korelasi GHI dan k_c, RMSE terpusat), bias absolut hanya pendukung, dan
diberi uji sensitivitas skala (stasiun ÷ faktor cerah).

Pemakaian: notebook-crs/16_crs_stasiun.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://cuaca.inersia.asia/api/data"
API_VARS = "outsideTemp,outsideDewPt,outsideHumidity,solarRad,UV,rainRate,dailyRainMM"
WIB = pd.Timedelta(hours=7)


# ---------------------------------------------------------------- unduh API (dipecah otomatis bila terpotong)
def fetch_range(start: pd.Timestamp, end: pd.Timestamp, get=None, min_span=pd.Timedelta(hours=6),
                pause_s: float = 1.0, log=print) -> pd.DataFrame:
    """Data mentah [start, end] (waktu lokal WIB, seperti API). Bila respons terpotong, rentang dibagi dua
    secara rekursif sampai tidak terpotong (atau sampai `min_span`, lalu diberi peringatan)."""
    if get is None:
        import requests

        def get(params):
            r = requests.get(API, params=params, timeout=180)
            r.raise_for_status()
            return r.json()
    js = get({"from": start.strftime("%Y-%m-%dT%H:%M"), "to": end.strftime("%Y-%m-%dT%H:%M"),
              "vars": API_VARS, "agg": "raw", "clean": 0})
    time.sleep(pause_s)
    if js.get("truncated"):
        if end - start <= min_span:
            log(f"  ⚠ masih terpotong pada rentang {start} s.d. {end} — sebagian data hilang")
        else:
            mid = start + (end - start) / 2
            mid = mid.floor("min")
            a = fetch_range(start, mid, get, min_span, pause_s, log)
            b = fetch_range(mid + pd.Timedelta(minutes=1), end, get, min_span, pause_s, log)
            return pd.concat([a, b], ignore_index=True)
    df = pd.DataFrame(js.get("avg") or {})
    t = js.get("t") or []
    df.insert(0, "time", pd.to_datetime(pd.Series(t, dtype="object")))
    return df


def download_months(out_dir, first: str, last: str, get=None, pause_s: float = 1.0, log=print) -> pd.DataFrame:
    """Satu CSV per bulan di out_dir (YYYY-MM.csv). Bulan yang sudah ada dilewati (bisa dilanjutkan).
    Bulan tanpa data tetap ditulis (CSV kosong) supaya tidak diunduh ulang."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in pd.date_range(first, last, freq="MS"):
        p = out_dir / f"{m:%Y-%m}.csv"
        if p.exists():
            n = sum(1 for _ in open(p, encoding="utf-8")) - 1
            rows.append({"bulan": f"{m:%Y-%m}", "baris": n, "sumber": "cache"})
            continue
        end = m + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23, minutes=59)
        d = fetch_range(m, end, get, pause_s=pause_s, log=log).drop_duplicates()
        d.to_csv(p, index=False)
        rows.append({"bulan": f"{m:%Y-%m}", "baris": len(d), "sumber": "API"})
        log(f"{m:%Y-%m}: {len(d):,} baris")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tabel bersama per jam
def wib_day(labels) -> pd.DatetimeIndex:
    """Tanggal WIB milik jam period-ending berlabel UTC (jam berakhir 24.00 WIB milik hari itu)."""
    t = pd.DatetimeIndex(labels).tz_convert("UTC") + WIB - pd.Timedelta(minutes=1)
    return pd.DatetimeIndex(t.tz_localize(None).normalize())


def build_table(H: pd.DataFrame, sources: dict) -> pd.DataFrame:
    """H = keluaran stasiun.to_hourly (label UTC period-ending). sources = {nama: (ghi Series, ok Series)}.
    k_c semua sumber dihitung terhadap clear-sky YANG SAMA (Ineichen stasiun, grid 1 menit) supaya
    perbedaan clear-sky antar produk tidak ikut terukur."""
    T = pd.DataFrame(index=H.index)
    T["st_ghi"], T["st_ok"] = H["ghi"], H["st_ok"].astype(bool)
    T["ghi_cs"], T["zenith"] = H["ghi_cs"], H["zenith"]
    cs = T["ghi_cs"].where((T["ghi_cs"] > 0) & (T["zenith"] < 85))
    T["st_kc"] = T["st_ghi"] / cs
    for name, (ghi, ok) in sources.items():
        T[f"{name}_ghi"] = ghi.reindex(T.index)
        T[f"{name}_ok"] = ok.reindex(T.index).astype("boolean").fillna(False).astype(bool)
        T[f"{name}_kc"] = T[f"{name}_ghi"] / cs
    T["day"] = wib_day(T.index)
    T["jam_wib"] = ((T.index.tz_convert("UTC") + WIB - pd.Timedelta(minutes=1)).hour + 1).to_numpy()
    return T


def _suff(x: np.ndarray, y: np.ndarray, day: np.ndarray):
    """Statistik cukup per hari: n, Σx, Σy, Σx², Σy², Σxy (x = sumber, y = stasiun)."""
    g = pd.DataFrame({"d": day, "n": 1.0, "x": x, "y": y, "xx": x * x, "yy": y * y, "xy": x * y})
    return g.groupby("d").sum()


def _metrics_from(S: pd.DataFrame) -> dict:
    n, sx, sy, sxx, syy, sxy = (S[c].sum() for c in ("n", "x", "y", "xx", "yy", "xy"))
    mx, my = sx / n, sy / n
    mse = (sxx - 2 * sxy + syy) / n
    mbe = mx - my
    vx, vy = sxx / n - mx ** 2, syy / n - my ** 2
    cov = sxy / n - mx * my
    r = cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan
    return {"n": int(n), "rata2_sumber": mx, "rata2_stasiun": my, "MBE": mbe, "RMSE": float(np.sqrt(mse)),
            "cRMSE": float(np.sqrt(max(mse - mbe ** 2, 0))), "r": float(r)}


def compare(T: pd.DataFrame, mask, names, var: str = "ghi", scale: float = 1.0) -> pd.DataFrame:
    """Metrik tiap sumber vs stasiun pada baris mask yang SAMA. scale: stasiun dibagi faktor ini (sensitivitas)."""
    m = np.asarray(mask, bool)
    rows = {}
    for s in names:
        x, y = T[f"{s}_{var}"].to_numpy()[m], T[f"st_{var}"].to_numpy()[m] / scale
        rows[s] = _metrics_from(_suff(x, y, T["day"].to_numpy()[m]))
    return pd.DataFrame(rows).T


def boot_diff(T: pd.DataFrame, mask, a: str, b: str, var: str = "ghi", n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Selisih metrik (a − b) vs stasiun, CI 95% bootstrap per hari WIB. Untuk RMSE/cRMSE/|MBE|: negatif = a lebih
    dekat ke stasiun. Untuk r: positif = a lebih selaras."""
    m = np.asarray(mask, bool)
    day = T["day"].to_numpy()[m]
    y = T[f"st_{var}"].to_numpy()[m]
    Sa = _suff(T[f"{a}_{var}"].to_numpy()[m], y, day)
    Sb = _suff(T[f"{b}_{var}"].to_numpy()[m], y, day)
    keys = ("RMSE", "cRMSE", "absMBE", "r")

    def stat(ia):
        ma, mb = _metrics_from(Sa.iloc[ia]), _metrics_from(Sb.iloc[ia])
        ma["absMBE"], mb["absMBE"] = abs(ma["MBE"]), abs(mb["MBE"])
        return {k: ma[k] - mb[k] for k in keys}

    est = stat(np.arange(len(Sa)))
    rng = np.random.default_rng(seed)
    B = pd.DataFrame([stat(rng.integers(0, len(Sa), len(Sa))) for _ in range(n_boot)])
    out = pd.DataFrame({"selisih": pd.Series(est), "ci_low": B.quantile(0.025), "ci_high": B.quantile(0.975)})
    out["n_hari"], out["n_jam"] = len(Sa), int(m.sum())
    return out


def compare_by(T: pd.DataFrame, mask, names, by, var: str = "ghi") -> pd.DataFrame:
    """compare() per kelompok (Series kunci sejajar T, mis. tahun atau jam)."""
    m = np.asarray(mask, bool)
    key = pd.Series(np.asarray(by), index=T.index)
    out = {}
    for k in pd.unique(key[m]):
        mk = m & (key == k).to_numpy()
        out[k] = compare(T, mk, names, var).stack()
    return pd.DataFrame(out).T.sort_index()


def sky_agreement(T: pd.DataFrame, mask, names, scale: float = 1.0, edges=(0.4, 0.8)) -> pd.DataFrame:
    """Kesesuaian kelas langit (berawan / sebagian / cerah dari k_c) sumber vs stasiun (stasiun ÷ scale).
    Mengembalikan akurasi dan kappa Cohen per sumber."""
    m = np.asarray(mask, bool)
    bins = [-np.inf, *edges, np.inf]
    ys = pd.cut(T["st_kc"].to_numpy()[m] / scale, bins, labels=False)
    rows = {}
    for s in names:
        xs = pd.cut(T[f"{s}_kc"].to_numpy()[m], bins, labels=False)
        ok = ~(np.isnan(xs) | np.isnan(ys))
        a, b = xs[ok].astype(int), ys[ok].astype(int)
        po = float((a == b).mean())
        pe = float(sum((a == k).mean() * (b == k).mean() for k in range(3)))
        rows[s] = {"n": int(ok.sum()), "akurasi": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan}
    return pd.DataFrame(rows).T
