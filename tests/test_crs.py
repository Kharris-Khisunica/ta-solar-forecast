"""Tes src/crs.py dengan CSV sintetis berformat CAMS (tidak butuh akses internet)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crs as C  # noqa: E402

LAT, LON, ALT = -6.8899, 107.61, 770
COLS = ["TOA", "Clear sky GHI", "Clear sky BHI", "Clear sky DHI", "Clear sky BNI", "GHI", "BHI", "DHI", "BNI", "Reliability"]


def fake_csv(start="2020-01-01", end="2020-01-03", drop=(), dup=(), wh=None):
    """CSV CAMS 15 menit: nilai radiasi dalam Wh/m² per interval (seperti layanan aslinya)."""
    ends = pd.date_range(pd.Timestamp(start) + pd.Timedelta(minutes=15), pd.Timestamp(end) + pd.Timedelta(days=1), freq="15min")
    head = ["# Coding: utf-8", "# File format version: 4",
            "# Title: CAMS Radiation Service v4.6 all-sky irradiation (derived from satellite data).",
            f"# Date begin (ISO 8601): {start}T00:00:00.0", f"# Date end (ISO 8601): {end}T00:00:00.0",
            f"# Latitude (positive North, ISO 19115): {LAT}", f"# Longitude (positive East, ISO 19115): {LON}",
            f"# Altitude (m): {ALT:.3f}", "# Time reference: Universal time (UT)",
            "# Summarization (integration) period: 0 year 0 month 0 day 0 h 15 min 0 s", "# No data value: nan",
            "#", "# Columns:", "# 1. Observation period (ISO 8601)", "# 2. TOA. Irradiation at the top of atmosphere (Wh/m2)",
            "#", "# " + ";".join(["Observation period"] + COLS)]
    rows = []
    for i, e in enumerate(ends):
        if i in drop:
            continue
        s = e - pd.Timedelta(minutes=15)
        v = wh(e) if wh else 100.0                          # 100 Wh/m² per 15 menit = 400 W/m²
        vals = [v * 1.3, v * 1.1, v * .8, v * .3, v * 1.2, v, v * .6, v * .4, v * .9, 1.0]
        line = f"{s:%Y-%m-%dT%H:%M:%S}.0/{e:%Y-%m-%dT%H:%M:%S}.0;" + ";".join(f"{x:.4f}" for x in vals)
        rows.append(line)
        if i in dup:
            rows.append(line)
    return "\n".join(head + rows) + "\n"


def test_parse_units_label_and_names():
    df, meta = C.parse(fake_csv())
    assert df.index[0] == pd.Timestamp("2020-01-01 00:15", tz="UTC")      # label = akhir interval
    assert np.allclose(df["ghi"], 400.0)                                    # Wh/m² per 15 menit → W/m²
    assert np.allclose(df["clearsky_ghi"], 440.0) and np.allclose(df["dni"], 360.0)
    assert {"ghi", "dni", "dhi", "bhi", "clearsky_ghi", "ghi_toa", "reliability"} <= set(df.columns)
    assert "observation_period" not in df.columns
    assert meta["latitude"] == pytest.approx(LAT) and meta["time_step"] == "15min"


def test_check_chunk_ok_and_detects_gaps_and_duplicates():
    df, _ = C.parse(fake_csv())
    assert C.check_chunk(df, "2020-01-01", "2020-01-03")["OK"]
    bad, _ = C.parse(fake_csv(drop=(5,), dup=(9,)))
    r = C.check_chunk(bad, "2020-01-01", "2020-01-03")
    assert not r["OK"] and r["hilang"] == 1 and r["duplikat"] == 1


def test_hourly_period_ending_and_min_valid():
    # nilai = menit akhir interval → jam H berisi interval berakhir H−0:45, H−0:30, H−0:15, H:00
    df, _ = C.parse(fake_csv(wh=lambda e: float(e.minute)))
    h = C.to_hourly(df, LAT, LON, ALT, min_valid=3)
    assert h.loc["2020-01-01 01:00+00:00", "ghi"] == pytest.approx(4 * (15 + 30 + 45 + 0) / 4)
    assert h.loc["2020-01-01 01:00+00:00", "n_samples"] == 4
    df2, _ = C.parse(fake_csv(drop=(4, 5)))                                 # jam 02:00 hanya punya 2 sampel
    h2 = C.to_hourly(df2, LAT, LON, ALT, min_valid=3)
    assert np.isnan(h2.loc["2020-01-01 02:00+00:00", "ghi"]) and h2.loc["2020-01-01 02:00+00:00", "n_samples"] == 2
    assert np.isfinite(h2.loc["2020-01-01 03:00+00:00", "ghi"])
    assert {"solar_zenith_angle", "reliability_mean", "reliability_min"} <= set(h.columns)


def test_zenith_at_interval_midpoint():
    idx = pd.DatetimeIndex(["2020-03-20 05:15"], tz="UTC")
    z = C.solar_zenith_mid(idx, LAT, LON, ALT, 15)
    import pvlib
    ref = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(["2020-03-20 05:07:30"], tz="UTC"), LAT, LON, altitude=ALT)
    assert z.iloc[0] == pytest.approx(ref["zenith"].iloc[0])


def test_chunks():
    assert C.chunks([2020]) == [("2020-01-01", "2020-12-31")]
    q = C.chunks([2021], 3)
    assert q[0] == ("2021-01-01", "2021-03-31") and q[-1] == ("2021-10-01", "2021-12-31") and len(q) == 4


def test_lag_corr_peak_at_zero_and_negative_case():
    idx = pd.date_range("2020-01-01 01:00", periods=24 * 60, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    base = pd.Series(np.clip(np.sin(np.pi * ((idx.hour + 7) % 24 - 6) / 12), 0, None) * rng.uniform(.5, 1, len(idx)), idx)
    mask = base > 0
    assert C.lag_corr(base, base, mask).idxmax() == 0
    assert C.lag_corr(base, base.shift(1), mask).idxmax() == -1             # pergeseran terdeteksi


def test_request_builders():
    u = C.soda_url(LAT, LON, ALT, "2020-01-01", "2020-01-31", "a@b.c")
    assert "summarization=PT15M" in u and "username=a%2540b.c" in u and "get_cams_radiation" in u
    r = C.ads_request(LAT, LON, ALT, "2020-01-01", "2020-01-31")
    assert r["date"] == ["2020-01-01/2020-01-31"] and r["time_step"] == "15minute" and r["sky_type"] == "observed_cloud"


def test_compare():
    a = pd.Series([1.0, 2.0, 3.0, np.nan]); b = pd.Series([0.5, 1.5, 2.5, 1.0])
    m = C.compare(a, b)
    assert m["n"] == 3 and m["MBE"] == pytest.approx(0.5)


class _Res:
    def __init__(self, data): self.data = data
    def download(self, target): Path(target).write_bytes(self.data)


class _Client:
    """Pengganti cdsapi.Client: retrieve(...).download(target) menulis bytes yang diberikan."""
    def __init__(self, data): self.data = data
    def retrieve(self, dataset, request):
        assert dataset == C.ADS_DATASET
        return _Res(self.data)


def test_fetch_ads_csv_zip_and_bad(tmp_path):
    import io, zipfile
    txt = fake_csv()
    C.fetch_ads({}, tmp_path / "a.csv", _Client(txt.encode()))
    assert C.parse(str(tmp_path / "a.csv"))[0].shape[0] == 288
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z: z.writestr("sub/data.csv", txt)
    C.fetch_ads({}, tmp_path / "b.csv", _Client(buf.getvalue()))
    assert C.parse(str(tmp_path / "b.csv"))[0].shape[0] == 288
    with pytest.raises(RuntimeError):
        C.fetch_ads({}, tmp_path / "c.csv", _Client(b"<html>error</html>"))
    assert not (tmp_path / "c.csv").exists()        # file rusak tidak tertinggal sebagai .csv (rerun akan mengunduh ulang)
