"""Validasi skala area dengan citra Himawari (NSRDB Himawari PSM v3, piksel ±2 km, 10 menit).

Gagasan
-------
Target model adalah GHI satu piksel NSRDB di Kampus ITB, sedangkan informasi NWP (GFS 0,25°)
mewakili area ±25 × 25 km. Modul ini membangun "kebenaran area": rata-rata GHI semua piksel
Himawari dalam sebuah kotak, lalu menilai prediksi yang SUDAH ADA (tanpa melatih ulang) terhadap
kebenaran area itu, dan mengukur keterwakilan titik terhadap area (galat keterwakilan).

Aturan agregasi per piksel SAMA dengan notebook 03: waktu efektif = timestamp + delta_min,
resample period-ending (closed=right, label=right), valid bila >= 5/6 sampel.
Rata-rata area per jam valid bila >= min_pixel_frac piksel valid.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320
HOURLY_RULE = dict(rule="1h", closed="right", label="right")
INTERP_CODES = (1, 2, 3, 4, 6)          # sama dengan notebook 03 (kode 5 = dipotong ke clear-sky)
ENDPOINT_JSON = "https://developer.nlr.gov/api/nsrdb/v2/solar/himawari-download.json"
ATTRIBUTES = ("ghi", "clearsky_ghi", "solar_zenith_angle", "cloud_type", "fill_flag")


# ------------------------------------------------------------------ geometri kotak
def box_around(lat: float, lon: float, size_km: float) -> dict:
    """Kotak bujur sangkar size_km × size_km berpusat di (lat, lon)."""
    dlat = size_km / 2 / KM_PER_DEG_LAT
    dlon = size_km / 2 / (KM_PER_DEG_LON_EQ * np.cos(np.deg2rad(lat)))
    return {"lat_min": lat - dlat, "lat_max": lat + dlat, "lon_min": lon - dlon, "lon_max": lon + dlon}


def box_cell(lat_c: float, lon_c: float, res_deg: float = 0.25) -> dict:
    """Sel grid NWP (mis. GFS 0,25°) berpusat di titik grid (lat_c, lon_c)."""
    h = res_deg / 2
    return {"lat_min": lat_c - h, "lat_max": lat_c + h, "lon_min": lon_c - h, "lon_max": lon_c + h}


def union(*boxes: dict) -> dict:
    return {"lat_min": min(b["lat_min"] for b in boxes), "lat_max": max(b["lat_max"] for b in boxes),
            "lon_min": min(b["lon_min"] for b in boxes), "lon_max": max(b["lon_max"] for b in boxes)}


def box_km(b: dict) -> tuple[float, float]:
    """(lebar barat–timur, tinggi utara–selatan) dalam km."""
    lat_mid = (b["lat_min"] + b["lat_max"]) / 2
    return ((b["lon_max"] - b["lon_min"]) * KM_PER_DEG_LON_EQ * np.cos(np.deg2rad(lat_mid)),
            (b["lat_max"] - b["lat_min"]) * KM_PER_DEG_LAT)


def polygon_wkt(b: dict, nd: int = 4) -> str:
    """WKT POLYGON (lon lat), searah jarum jam tertutup, seperti contoh dokumentasi NSRDB."""
    pts = [(b["lon_min"], b["lat_max"]), (b["lon_max"], b["lat_max"]), (b["lon_max"], b["lat_min"]),
           (b["lon_min"], b["lat_min"]), (b["lon_min"], b["lat_max"])]
    return "POLYGON((" + ",".join(f"{round(x, nd)} {round(y, nd)}" for x, y in pts) + "))"


def tiles(b: dict, n: int) -> list[dict]:
    """Bagi kotak menjadi n × n ubin (bila API menolak permintaan yang terlalu besar)."""
    la = np.linspace(b["lat_min"], b["lat_max"], n + 1)
    lo = np.linspace(b["lon_min"], b["lon_max"], n + 1)
    return [{"lat_min": la[i], "lat_max": la[i + 1], "lon_min": lo[j], "lon_max": lo[j + 1]}
            for i in range(n) for j in range(n)]


def in_box(lat, lon, b: dict) -> np.ndarray:
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return (lat >= b["lat_min"]) & (lat <= b["lat_max"]) & (lon >= b["lon_min"]) & (lon <= b["lon_max"])


# ------------------------------------------------------------------ request NSRDB (.json, multi-piksel)
def request_params(wkt: str, year: int, api_key: str, email: str, interval: int = 10,
                   attributes=ATTRIBUTES) -> dict:
    """Parameter POST ke endpoint .json. Hasil dikirim sebagai tautan zip ke email."""
    return {"api_key": api_key, "wkt": wkt, "names": str(year), "interval": str(interval),
            "utc": "true", "leap_day": "true", "email": email, "attributes": ",".join(attributes)}


# ------------------------------------------------------------------ baca zip
def _parse_one(text: str) -> tuple[dict, pd.DataFrame]:
    """CSV NSRDB: baris 1 = nama metadata, baris 2 = nilai, baris 3 = header data (sama dengan notebook 02/03)."""
    lines = text.splitlines()
    meta = dict(zip([s.strip() for s in lines[0].split(",")], [s.strip() for s in lines[1].split(",")]))
    df = pd.read_csv(io.StringIO("\n".join(lines[2:])))
    df.index = pd.to_datetime(df[["Year", "Month", "Day", "Hour", "Minute"]]).dt.tz_localize("UTC")
    df = df.drop(columns=["Year", "Month", "Day", "Hour", "Minute"])
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return meta, df


def read_zip(path: Path | str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Baca satu zip NSRDB multi-piksel → (tabel piksel, {location_id: data 10 menit})."""
    sites, data = [], {}
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith(".csv"):
                continue
            meta, df = _parse_one(z.read(name).decode("utf-8", errors="replace"))
            sid = str(meta.get("Location ID", Path(name).stem))
            sites.append({"site": sid, "lat": float(meta["Latitude"]), "lon": float(meta["Longitude"]),
                          "elev": float(meta.get("Elevation", "nan") or "nan"), "file": name})
            data[sid] = pd.concat([data[sid], df]).sort_index() if sid in data else df
    st = pd.DataFrame(sites).drop_duplicates("site").set_index("site")
    return st, data


def read_many(paths) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Gabungkan beberapa zip (beberapa tahun / beberapa ubin)."""
    st_all, data_all = [], {}
    for p in paths:
        st, data = read_zip(p)
        st_all.append(st)
        for k, v in data.items():
            data_all[k] = pd.concat([data_all[k], v]) if k in data_all else v
    st = pd.concat(st_all)
    st = st[~st.index.duplicated()]
    data_all = {k: v[~v.index.duplicated()].sort_index() for k, v in data_all.items()}
    return st, data_all


# ------------------------------------------------------------------ per jam per piksel
def pixel_hourly(raw: pd.DataFrame, lat: float, lon: float, elev: float, delta_min: int,
                 step_min: int = 10, min_samples: int = 5) -> pd.DataFrame:
    """Satu piksel 10 menit → per jam (aturan notebook 03) + GHI_cs Ineichen di piksel itu (aturan clearsky.py)."""
    import pvlib

    full = pd.date_range(raw.index.min(), raw.index.max(), freq=f"{step_min}min", tz="UTC")
    x = raw[~raw.index.duplicated()].reindex(full)
    x.index = x.index + pd.Timedelta(minutes=delta_min)
    out = pd.DataFrame({
        "ghi": x["ghi"].resample(**HOURLY_RULE).mean(),
        "zenith": x["solar_zenith_angle"].resample(**HOURLY_RULE).mean(),
    })
    n = x["ghi"].resample(**HOURLY_RULE).count()
    out.loc[n < min_samples, "ghi"] = np.nan
    if "fill_flag" in x:
        out["interp_frac"] = x["fill_flag"].isin(INTERP_CODES).resample(**HOURLY_RULE).mean()
    else:
        out["interp_frac"] = 0.0
    loc = pvlib.location.Location(lat, lon, tz="UTC", altitude=elev if np.isfinite(elev) else 0.0)
    cs = loc.get_clearsky(x.index, model="ineichen")["ghi"]
    out["ghi_cs"] = cs.resample(**HOURLY_RULE).mean()
    return out


def stack_pixels(sites: pd.DataFrame, data: dict, delta_min: int, **kw) -> dict[str, pd.DataFrame]:
    """{besaran: DataFrame waktu × piksel} untuk ghi, ghi_cs, zenith, interp_frac."""
    per = {s: pixel_hourly(data[s], r.lat, r.lon, r.elev, delta_min, **kw) for s, r in sites.iterrows()}
    return {v: pd.DataFrame({s: d[v] for s, d in per.items()}) for v in ("ghi", "ghi_cs", "zenith", "interp_frac")}


# ------------------------------------------------------------------ agregasi area
def area_truth(px: dict, site_ids, zenith_max: float = 85.0, min_pixel_frac: float = 0.9,
               interp_max: float = 1 / 6) -> pd.DataFrame:
    """Kebenaran area per jam dari piksel `site_ids`.

    ghi_area      rata-rata GHI piksel valid (NaN bila < min_pixel_frac piksel valid)
    kc_area       Σ GHI / Σ GHI_cs piksel valid (k_c area; tiap piksel memakai elevasinya sendiri)
    sd_area       simpangan baku GHI antar piksel (variabilitas sub-sel)
    sd_kc_area    simpangan baku k_c antar piksel
    valid_frac    fraksi piksel valid; interp_area = rata-rata fraksi sampel interpolasi
    area_ok       jam siang, cukup piksel, interpolasi rata-rata <= interp_max
    """
    ids = list(site_ids)
    g, cs = px["ghi"][ids], px["ghi_cs"][ids]
    z = px["zenith"][ids].mean(axis=1)
    ok = g.notna() & cs.notna()
    frac = ok.mean(axis=1)
    g_ok, cs_ok = g.where(ok), cs.where(ok)
    kc_px = (g_ok / cs_ok.where(cs_ok > 0))
    out = pd.DataFrame({
        "ghi_area": g_ok.mean(axis=1),
        "ghi_cs_area": cs_ok.mean(axis=1),
        "kc_area": g_ok.sum(axis=1) / cs_ok.sum(axis=1).where(cs_ok.sum(axis=1) > 0),
        "sd_area": g_ok.std(axis=1, ddof=0),
        "sd_kc_area": kc_px.std(axis=1, ddof=0),
        "valid_frac": frac,
        "interp_area": px["interp_frac"][ids].mean(axis=1),
        "zenith_area": z,
        "n_pixels": len(ids),
    })
    few = frac < min_pixel_frac
    out.loc[few, ["ghi_area", "kc_area", "sd_area", "sd_kc_area"]] = np.nan
    out.loc[out["zenith_area"] >= zenith_max, "kc_area"] = np.nan
    out["area_ok"] = (out["zenith_area"] < zenith_max) & ~few & (out["interp_area"] <= interp_max + 1e-9)
    return out


def nearest_site(sites: pd.DataFrame, lat: float, lon: float) -> str:
    d = (sites["lat"] - lat) ** 2 + ((sites["lon"] - lon) * np.cos(np.deg2rad(lat))) ** 2
    return str(d.idxmin())


# ------------------------------------------------------------------ gabung ke tabel prediksi
def attach_truth(P: pd.DataFrame, area: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Tambahkan kolom kebenaran area ke tabel prediksi menurut target_time_utc (label period-ending UTC)."""
    t = pd.DatetimeIndex(P["target_time_utc"])
    a = area.reindex(t)
    P = P.copy()
    for c in ("ghi_area", "kc_area", "sd_area", "sd_kc_area", "valid_frac", "area_ok"):
        P[f"{prefix}{c}"] = a[c].to_numpy()
    P[f"{prefix}area_ok"] = P[f"{prefix}area_ok"].fillna(False).astype(bool)
    return P


def as_truth(P: pd.DataFrame, prefix: str, require_point_valid: bool = True) -> pd.DataFrame:
    """Salinan P dengan y_ghi/y_kc diganti kebenaran area, agar fungsi evaluate.py dipakai apa adanya.
    Mask: eval_valid titik (default) DAN area_ok. Baris yang sama dipakai untuk semua kebenaran."""
    Q = P.copy()
    Q["y_ghi_point"], Q["y_kc_point"] = Q["y_ghi"], Q["y_kc"]
    Q["y_ghi"], Q["y_kc"] = Q[f"{prefix}ghi_area"], Q[f"{prefix}kc_area"]
    base = Q["eval_valid"] if require_point_valid else Q["is_day"]
    Q["eval_valid"] = base & Q[f"{prefix}area_ok"] & Q["y_ghi"].notna()
    return Q


def common_rows(P: pd.DataFrame, prefixes) -> pd.Series:
    """Baris yang valid untuk titik DAN semua kotak, supaya angka titik vs area sebanding."""
    m = P["eval_valid"] & P["y_ghi"].notna()
    for p in prefixes:
        m &= P[f"{p}area_ok"] & P[f"{p}ghi_area"].notna()
    return m


# ------------------------------------------------------------------ keterwakilan
def representativeness(P: pd.DataFrame, prefix: str, mask: pd.Series) -> dict:
    """Galat keterwakilan: piksel titik sebagai 'prediksi sempurna setempat' terhadap rata-rata area."""
    d = P[mask]
    e = d["y_ghi"] - d[f"{prefix}ghi_area"]
    ek = d["y_kc"] - d[f"{prefix}kc_area"]
    r = np.corrcoef(d["y_ghi"], d[f"{prefix}ghi_area"])[0, 1] if len(d) > 2 else np.nan
    return {"n": int(len(d)), "RMSE_titik_vs_area": float(np.sqrt(np.mean(e ** 2))),
            "MBE_titik_minus_area": float(e.mean()), "r": float(r),
            "RMSE_kc": float(np.sqrt(np.nanmean(ek ** 2))),
            "sd_sub_sel_median": float(d[f"{prefix}sd_area"].median()),
            "sd_sub_sel_rata2": float(d[f"{prefix}sd_area"].mean())}


def error_by_subgrid(P: pd.DataFrame, pred_cols, prefix: str, mask: pd.Series, q: int = 3) -> pd.DataFrame:
    """RMSE (terhadap titik dan terhadap area) per tersil variabilitas sub-sel sd_area."""
    d = P[mask].copy()
    d["strata"] = pd.qcut(d[f"{prefix}sd_area"], q, labels=[f"T{i + 1}" for i in range(q)])
    rows = []
    for s, g in d.groupby("strata", observed=True):
        row = {"strata": s, "n": len(g), "sd_area_median": g[f"{prefix}sd_area"].median()}
        for c in pred_cols:
            row[f"{c}__titik"] = float(np.sqrt(np.mean((g[c] - g["y_ghi"]) ** 2)))
            row[f"{c}__area"] = float(np.sqrt(np.mean((g[c] - g[f"{prefix}ghi_area"]) ** 2)))
        rows.append(row)
    return pd.DataFrame(rows).set_index("strata")


def spatial_correlogram(px: dict, sites: pd.DataFrame, center_site: str, hours_mask: pd.Series,
                        bins_km=(0, 2, 4, 6, 8, 10, 12, 15, 20, 30)) -> pd.DataFrame:
    """Korelasi k_c per jam antara piksel pusat dan piksel lain, dirata-ratakan per bin jarak."""
    kc = (px["ghi"] / px["ghi_cs"].where(px["ghi_cs"] > 0))[hours_mask.reindex(px["ghi"].index, fill_value=False)]
    c0 = kc[center_site]
    lat0, lon0 = sites.loc[center_site, ["lat", "lon"]]
    dist = np.hypot((sites["lat"] - lat0) * KM_PER_DEG_LAT,
                    (sites["lon"] - lon0) * KM_PER_DEG_LON_EQ * np.cos(np.deg2rad(lat0)))
    r = kc.corrwith(c0)
    t = pd.DataFrame({"jarak_km": dist, "r": r}).dropna()
    t["bin"] = pd.cut(t["jarak_km"], list(bins_km))
    return t.groupby("bin", observed=True).agg(n_piksel=("r", "size"), r_rata2=("r", "mean"), jarak_rata2=("jarak_km", "mean"))


def rmse_diff_ci(P: pd.DataFrame, col: str, truth_a: str, truth_b: str, mask: pd.Series,
                 n_boot: int = 2000, seed: int = 0) -> dict:
    """CI 95% selisih RMSE(prediksi vs truth_a) − RMSE(prediksi vs truth_b), bootstrap blok per hari."""
    d = P[mask]
    sa = ((d[col] - d[truth_a]) ** 2).groupby(d["target_day"]).sum()
    sb = ((d[col] - d[truth_b]) ** 2).groupby(d["target_day"]).sum()
    n = d.groupby("target_day").size()
    rng = np.random.default_rng(seed)
    k = len(n)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        p = rng.integers(0, k, k)
        nn = n.iloc[p].sum()
        diffs[i] = np.sqrt(sa.iloc[p].sum() / nn) - np.sqrt(sb.iloc[p].sum() / nn)
    point = np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"selisih": float(point), "ci_lo": float(lo), "ci_hi": float(hi)}


# ------------------------------------------------------------------ kesesuaian per piksel
def pixel_matrix(px: dict, site_ids, times) -> np.ndarray:
    """GHI per jam piksel `site_ids` pada label `times` → array (n_jam, n_piksel); NaN = piksel tidak valid."""
    return px["ghi"][list(site_ids)].reindex(pd.DatetimeIndex(times)).to_numpy(float)


def pixel_agreement(P: pd.DataFrame, pred_cols, G: np.ndarray, mask: pd.Series, taus=(25, 50, 100),
                    q=(10, 90), add_area_mean: bool = True) -> pd.DataFrame:
    """Persentase piksel dalam grid yang 'sesuai' dengan prediksi X: |X − GHI_piksel| ≤ τ.

    G: matriks piksel sejajar baris P (pixel_matrix(px, ids, P['target_time_utc'])).
    Per jam dihitung fraksi piksel valid yang sesuai, lalu dirata-ratakan antarjam (bobot jam sama).
    'dalam_P10_P90' = % jam ketika X berada di antara persentil q piksel pada jam itu.
    add_area_mean: tambahkan baris 'rata2_area' (X = rata-rata piksel) sebagai batas atas acuan.
    """
    m = np.asarray(mask, bool)
    g = G[m]
    nvalid = np.isfinite(g).sum(axis=1)
    keep = nvalid > 0
    g, nvalid = g[keep], nvalid[keep]
    lo, hi = np.nanpercentile(g, q[0], axis=1), np.nanpercentile(g, q[1], axis=1)
    preds = {c: P.loc[m, c].to_numpy(float)[keep] for c in pred_cols}
    if add_area_mean:
        preds["rata2_area"] = np.nanmean(g, axis=1)
    rows = []
    for c, x in preds.items():
        ok = np.isfinite(x)
        d = np.abs(g[ok] - x[ok, None])
        row = {"model": c, "n_jam": int(ok.sum())}
        for t in taus:
            frac = np.nansum(d <= t, axis=1) / nvalid[ok]
            row[f"%piksel_sesuai_tau{t}"] = 100 * float(frac.mean())
        row[f"%jam_dalam_P{q[0]}_P{q[1]}"] = 100 * float(((x[ok] >= lo[ok]) & (x[ok] <= hi[ok])).mean())
        row["median_|X-piksel|"] = float(np.nanmedian(d))
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def agreement_curve(P: pd.DataFrame, pred_cols, G: np.ndarray, mask: pd.Series,
                    taus=tuple(range(0, 301, 10))) -> pd.DataFrame:
    """% piksel sesuai sebagai fungsi τ (kolom = model + 'rata2_area')."""
    t = pixel_agreement(P, pred_cols, G, mask, taus=taus, add_area_mean=True)
    cols = [f"%piksel_sesuai_tau{x}" for x in taus]
    out = t[cols].T
    out.index = list(taus)
    out.index.name = "tau_W_m2"
    return out
