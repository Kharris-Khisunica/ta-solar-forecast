"""CAMS Radiation Service (CRS v4.6, cakupan Himawari sejak 2016) — unduh, baca, QC, agregasi per jam.

Dipakai notebook 02b_crs_download. Dua jalur akses, keluarannya file CSV mentah format CAMS yang sama:
- "soda": layanan otomatis SoDa (WPS), cukup email akun SoDa. URL dibangun sama seperti
  pvlib.iotools.get_cams, tetapi teks CSV mentah disimpan dulu sebelum dibaca.
- "ads" (default): Copernicus Atmosphere Data Store lewat cdsapi, dataset "cams-solar-radiation-timeseries".
  Kunci dari ADS_KEY (.env) atau ~/.cdsapirc. Bukan CDS (Climate Data Store): dataset ini hanya ada di ADS.

Konvensi keluaran (sama dengan NSRDB per jam di 03):
- indeks UTC **period-ending**; nilai radiasi = **rata-rata iradiasi (W/m²)** selama interval;
- per jam: rata-rata 4 interval 15 menit di (H−1, H], valid bila jumlah sampel ≥ `min_valid`.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

SODA_URL = "https://api.soda-solardata.com/service/wps"
ADS_DATASET = "cams-solar-radiation-timeseries"
STEP_SODA = {"15min": "PT15M", "1h": "PT01H", "1min": "PT01M"}
STEP_ADS = {"15min": "15minute", "1h": "1hour", "1min": "1minute"}
STEP_MIN = {"15min": 15, "1h": 60, "1min": 1}
HOURLY_RULE = dict(rule="1h", closed="right", label="right")

# nama kolom pvlib (map_variables=True) → nama gaya NSRDB per jam (03) supaya mudah dibandingkan
RENAME = {"ghi_extra": "ghi_toa", "ghi_clear": "clearsky_ghi", "bhi_clear": "clearsky_bhi",
          "dhi_clear": "clearsky_dhi", "dni_clear": "clearsky_dni", "Reliability": "reliability"}
RAD_COLS = ["ghi", "dni", "dhi", "bhi", "clearsky_ghi", "clearsky_dni", "clearsky_dhi", "clearsky_bhi", "ghi_toa"]


# ------------------------------------------------------------------ periode request
def chunks(years, months_per_request: int = 12) -> list[tuple[str, str]]:
    """Bagi tahun-tahun menjadi potongan [awal, akhir] (tanggal inklusif, 'YYYY-MM-DD')."""
    out = []
    for y in years:
        for m0 in range(1, 13, months_per_request):
            a = pd.Timestamp(year=y, month=m0, day=1)
            b = (a + pd.DateOffset(months=months_per_request)) - pd.Timedelta(days=1)
            b = min(b, pd.Timestamp(year=y, month=12, day=31))
            out.append((f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"))
    return out


def raw_name(start: str, end: str, time_step: str) -> str:
    return f"crs_{start}_{end}_{time_step}.csv"


# ------------------------------------------------------------------ akses
def soda_url(lat, lon, alt, start, end, email, time_step="15min", time_ref="UT") -> str:
    """URL WPS SoDa untuk get_cams_radiation (format sama dengan pvlib.iotools.get_cams)."""
    inputs = {"latitude": lat, "longitude": lon, "altitude": alt, "date_begin": start, "date_end": end,
              "time_ref": time_ref, "summarization": STEP_SODA[time_step],
              "username": email.replace("@", "%2540"), "verbose": "false"}
    di = ";".join(f"{k}={v}" for k, v in inputs.items())
    return (f"{SODA_URL}?DataInputs={di}&Service=WPS&Request=Execute&Identifier=get_cams_radiation"
            f"&version=1.0.0&RawDataOutput=irradiation")


def fetch_soda(lat, lon, alt, start, end, email, time_step="15min", timeout=600) -> str:
    """Kembalikan teks CSV CAMS mentah. Error server (XML ows:ExceptionText) dinaikkan sebagai RuntimeError."""
    import requests
    r = requests.get(soda_url(lat, lon, alt, start, end, email, time_step), timeout=timeout)
    text = r.content.decode("utf-8", errors="replace")
    if not r.ok or "# Observation period" not in text:
        msg = text.split("ows:ExceptionText")[1][1:-2] if "ows:ExceptionText" in text else text[:500]
        raise RuntimeError(f"SoDa HTTP {r.status_code}: {msg}")
    return text


def ads_request(lat, lon, alt, start, end, time_step="15min") -> dict:
    """Request cdsapi untuk dataset ADS. Bandingkan dengan tombol 'Show API request' di halaman dataset
    bila ADS menolak (nama kunci bisa berubah antar versi ADS)."""
    return {"sky_type": "observed_cloud", "location": {"latitude": lat, "longitude": lon},
            "altitude": [str(alt)], "date": [f"{start}/{end}"], "time_step": STEP_ADS[time_step],
            "time_reference": "universal_time", "format": "csv"}


ADS_URL = "https://ads.atmosphere.copernicus.eu/api"


def ads_client(key: str | None = None):
    """Klien cdsapi yang PASTI menunjuk ke ADS. key=None → pakai ~/.cdsapirc (url di file itu harus ADS)."""
    import cdsapi
    return cdsapi.Client(url=ADS_URL, key=key) if key else cdsapi.Client()


def _transient(e: Exception) -> bool:
    """Galat jaringan sementara saat mengunduh (koneksi putus di tengah, timeout, ukuran file tidak cocok)."""
    import http.client
    import requests
    import urllib3
    kinds = (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError,
             requests.exceptions.Timeout, urllib3.exceptions.ProtocolError, urllib3.exceptions.ReadTimeoutError,
             http.client.IncompleteRead, ConnectionError, TimeoutError)
    msg = str(e)
    return isinstance(e, kinds) or "IncompleteRead" in msg or "Connection broken" in msg or "Download failed" in msg


def fetch_ads(request: dict, target: Path, client=None, tries: int = 6, wait_s: float = 15) -> str:
    """Unduh ke `target` (CSV). Bila server mengirim ZIP, CSV di dalamnya diekstrak ke `target`.

    Request dikirim SEKALI; bila unduhan hasilnya putus di tengah (mis. IncompleteRead), hanya unduhannya
    yang diulang (hingga `tries` kali, jeda bertambah), tanpa mengantre ulang di ADS."""
    import time
    import zipfile
    target = Path(target)
    tmp = target.with_suffix(".download")
    res = (client or ads_client()).retrieve(ADS_DATASET, request)
    for k in range(1, tries + 1):
        try:
            res.download(str(tmp))
            break
        except Exception as e:                                   # noqa: BLE001
            if k == tries or not _transient(e):
                tmp.unlink(missing_ok=True)
                raise
            print(f"   unduhan putus ({str(e)[:90]}…) — ulang {k}/{tries - 1} dalam {wait_s * k:.0f} dtk")
            tmp.unlink(missing_ok=True)
            time.sleep(wait_s * k)
    if zipfile.is_zipfile(tmp):
        with zipfile.ZipFile(tmp) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise RuntimeError(f"ADS: ZIP berisi {z.namelist()}, diharapkan tepat satu CSV")
            target.write_bytes(z.read(names[0]))
        tmp.unlink()
    else:
        tmp.replace(target)
    text = target.read_text(encoding="utf-8", errors="replace")
    if "# Observation period" not in text:
        bad = target.with_suffix(".bukan_csv.txt"); target.replace(bad)
        raise RuntimeError(f"ADS: file bukan CSV CAMS (disimpan sebagai {bad.name}): {text[:300]}")
    return text


# ------------------------------------------------------------------ baca & cek
def parse(src) -> tuple[pd.DataFrame, dict]:
    """Baca CSV CAMS (path atau teks). Indeks = akhir interval (UTC); radiasi dalam W/m² (rata-rata interval)."""
    from pvlib.iotools import read_cams
    if isinstance(src, str) and "# Observation period" in src:
        src = io.StringIO(src)
    df, meta = read_cams(src, integrated=False, label="right", map_variables=True)
    df = df.rename(columns=RENAME)
    df.columns = [c if c in RENAME.values() or c in RAD_COLS else c.strip().lower().replace(" ", "_")
                  for c in df.columns]
    df = df.drop(columns=["observation_period"], errors="ignore")
    df.index.name = "time_utc_period_ending"
    return df, meta


def check_chunk(df: pd.DataFrame, start: str, end: str, time_step: str = "15min") -> dict:
    """Jumlah baris, duplikat, lubang, NaN GHI terhadap periode yang diminta."""
    step = pd.Timedelta(minutes=STEP_MIN[time_step])
    full = pd.date_range(pd.Timestamp(start, tz="UTC") + step, pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1),
                         freq=step)
    idx = df.index
    return {"awal": start, "akhir": end, "baris": len(df), "baris_harapan": len(full),
            "duplikat": int(idx.duplicated().sum()), "hilang": int(len(full.difference(idx))),
            "di_luar_periode": int(len(idx.difference(full))), "ghi_nan": int(df["ghi"].isna().sum()),
            "OK": bool(len(df) == len(full) and not idx.duplicated().any() and len(full.difference(idx)) == 0)}


def md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ agregasi per jam
def solar_zenith_mid(index_end: pd.DatetimeIndex, lat, lon, alt, step_min: int) -> pd.Series:
    """Zenit matahari di titik tengah tiap interval (akhir − setengah langkah)."""
    import pvlib
    mid = pd.DatetimeIndex(index_end) - pd.Timedelta(minutes=step_min / 2)
    sp = pvlib.solarposition.get_solarposition(mid, lat, lon, altitude=alt)
    return pd.Series(sp["zenith"].to_numpy(), index=index_end)


def to_hourly(df: pd.DataFrame, lat, lon, alt, time_step="15min", min_valid=3) -> pd.DataFrame:
    """Rata-rata per jam period-ending. Jam valid bila ≥ min_valid sampel GHI ada; selain itu radiasi = NaN."""
    x = df.copy()
    x["solar_zenith_angle"] = solar_zenith_mid(x.index, lat, lon, alt, STEP_MIN[time_step])
    num = [c for c in x.columns if pd.api.types.is_numeric_dtype(x[c])]
    h = x[num].resample(**HOURLY_RULE).mean()
    n = x["ghi"].resample(**HOURLY_RULE).count()
    rad = [c for c in RAD_COLS if c in h]
    h.loc[n < min_valid, rad] = np.nan
    h["n_samples"] = n
    if "reliability" in x:
        h["reliability_min"] = x["reliability"].resample(**HOURLY_RULE).min()
        h = h.rename(columns={"reliability": "reliability_mean"})
    h.index.name = "time_utc_period_ending"
    return h


# ------------------------------------------------------------------ uji & perbandingan
def lag_corr(a: pd.Series, b: pd.Series, mask: pd.Series, lags=range(-2, 3)) -> pd.Series:
    """Korelasi a(t) vs b(t − k) pada baris mask (indeks per jam yang sama). Puncak harus di k = 0."""
    a = a[mask]
    return pd.Series({k: a.corr(b.shift(k).reindex(a.index)) for k in lags}, name="r")


def compare(crs: pd.Series, ref: pd.Series) -> dict:
    """Metrik CRS terhadap pembanding pada baris yang sama-sama ada."""
    ok = crs.notna() & ref.notna()
    c, r = crs[ok].to_numpy(float), ref[ok].to_numpy(float)
    if len(c) < 2:
        return {"n": int(len(c))}
    e = c - r
    m = r.mean()
    return {"n": int(len(c)), "rata2_ref": m, "rata2_crs": c.mean(), "MBE": e.mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAE": np.abs(e).mean(), "rMBE_%": 100 * e.mean() / m, "rRMSE_%": 100 * np.sqrt((e ** 2).mean()) / m,
            "r": float(np.corrcoef(c, r)[0, 1])}
