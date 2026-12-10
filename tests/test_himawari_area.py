"""Tes modul himawari_area dengan data sintetis (angka tidak bermakna)."""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import himawari_area as HA  # noqa: E402

LAT, LON = -6.8899, 107.6100


def _csv(lat, lon, sid, idx, ghi, fill=0):
    meta = "Source,Location ID,City,State,Country,Latitude,Longitude,Time Zone,Elevation\n"
    meta += f"NSRDB,{sid},-,-,-,{lat},{lon},0,{770 + int(sid) % 5 * 50}\n"
    df = pd.DataFrame({"Year": idx.year, "Month": idx.month, "Day": idx.day, "Hour": idx.hour, "Minute": idx.minute,
                       "GHI": ghi, "Clearsky GHI": ghi, "Solar Zenith Angle": 30.0, "Cloud Type": 0, "Fill Flag": fill})
    return meta + df.to_csv(index=False)


@pytest.fixture(scope="module")
def synth_zip(tmp_path_factory):
    idx = pd.date_range("2020-01-01 00:00", "2020-01-03 23:50", freq="10min")
    p = tmp_path_factory.mktemp("z") / "nsrdb.zip"
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(p, "w") as z:
        k = 0
        for i in range(-2, 3):
            for j in range(-2, 3):
                lat, lon = round(LAT + 0.02 * i, 2), round(LON + 0.02 * j, 2)
                ghi = 500 + 10 * k + rng.normal(0, 5, len(idx))
                z.writestr(f"{100 + k}_{lat}_{lon}_2020.csv", _csv(lat, lon, str(100 + k), idx, ghi))
                k += 1
    return p


def test_box_size():
    b = HA.box_around(LAT, LON, 25)
    w, h = HA.box_km(b)
    assert abs(w - 25) < 0.05 and abs(h - 25) < 0.05
    wkt = HA.polygon_wkt(b)
    assert wkt.startswith("POLYGON((") and wkt.count(",") == 4
    assert len(HA.tiles(b, 2)) == 4


def test_read_zip(synth_zip):
    st, data = HA.read_zip(synth_zip)
    assert len(st) == 25 and len(data) == 25
    assert {"lat", "lon", "elev"} <= set(st.columns)
    assert "ghi" in next(iter(data.values())).columns


def test_pixel_hourly_rule():
    """Label period-ending dengan Δ = +1: jam berlabel 01:00 berisi sampel efektif 00:01..00:51 → timestamp 00:00..00:50."""
    idx = pd.date_range("2020-01-01 00:00", "2020-01-01 03:50", freq="10min", tz="UTC")
    raw = pd.DataFrame({"ghi": np.arange(len(idx), dtype=float), "solar_zenith_angle": 30.0, "fill_flag": 0}, index=idx)
    h = HA.pixel_hourly(raw, LAT, LON, 770, delta_min=1)
    assert h.loc["2020-01-01 01:00", "ghi"] == pytest.approx(np.mean(range(6)))
    raw.iloc[0:2, 0] = np.nan                                         # 4/6 sampel → tidak valid
    h = HA.pixel_hourly(raw, LAT, LON, 770, delta_min=1)
    assert np.isnan(h.loc["2020-01-01 01:00", "ghi"])


def test_area_truth_and_eval(synth_zip):
    st, data = HA.read_zip(synth_zip)
    px = HA.stack_pixels(st, data, delta_min=1)
    b = HA.box_around(LAT, LON, 5)                                    # hanya 3×3 piksel tengah
    ids = st.index[HA.in_box(st["lat"], st["lon"], b)]
    assert len(ids) == 9
    area = HA.area_truth(px, ids)
    day = area["area_ok"]
    assert day.any()
    manual = px["ghi"][list(ids)].mean(axis=1)
    pd.testing.assert_series_equal(area.loc[day, "ghi_area"], manual[day], check_names=False)
    assert (area.loc[day, "sd_area"] > 0).all()

    c = HA.nearest_site(st, LAT, LON)
    t = area.index[day]
    P = pd.DataFrame({"target_time_utc": t, "target_day": t.tz_localize(None).normalize(),
                      "y_ghi": px["ghi"].loc[t, c].to_numpy(), "y_kc": 1.0, "is_day": True, "eval_valid": True})
    P["pred_a"] = P["y_ghi"]                                          # prediksi sempurna di titik
    P = HA.attach_truth(P, area, "a25__")
    m = HA.common_rows(P, ["a25__"])
    rep = HA.representativeness(P, "a25__", m)
    assert rep["n"] == m.sum() and rep["RMSE_titik_vs_area"] >= 0
    Q = HA.as_truth(P, "a25__")
    assert (Q["y_ghi"] == Q["a25__ghi_area"]).all() and (Q["y_ghi_point"] == P["y_ghi"]).all()
    ci = HA.rmse_diff_ci(P, "pred_a", "y_ghi", "a25__ghi_area", m, n_boot=50)
    assert np.isfinite(ci["selisih"]) and ci["ci_lo"] <= ci["ci_hi"]
    assert ci["selisih"] < 0                                          # RMSE vs titik = 0 < RMSE vs area


def test_missing_pixels_invalidate_hour(synth_zip):
    st, data = HA.read_zip(synth_zip)
    px = HA.stack_pixels(st, data, delta_min=1)
    ids = list(st.index[:10])
    t0 = px["ghi"].index[30]
    px["ghi"].loc[t0, ids[:2]] = np.nan                              # 8/10 valid < 0,9
    area = HA.area_truth(px, ids, min_pixel_frac=0.9)
    assert np.isnan(area.loc[t0, "ghi_area"]) and not area.loc[t0, "area_ok"]


def test_pixel_agreement_basic():
    """3 jam × 4 piksel; X = 100: piksel [100, 120, 200, NaN] → τ=25: 2/3 piksel valid sesuai."""
    G = np.array([[100, 120, 200, np.nan]] * 3, float)
    P = pd.DataFrame({"pred_a": [100.0, 100.0, 100.0]})
    m = pd.Series([True, True, True])
    t = HA.pixel_agreement(P, ["pred_a"], G, m, taus=(25, 150), q=(10, 90))
    assert t.loc["pred_a", "%piksel_sesuai_tau25"] == pytest.approx(100 * 2 / 3)
    assert t.loc["pred_a", "%piksel_sesuai_tau150"] == pytest.approx(100.0)
    assert "rata2_area" in t.index
    c = HA.agreement_curve(P, ["pred_a"], G, m, taus=(0, 25, 150))
    assert list(c.index) == [0, 25, 150] and c["pred_a"].is_monotonic_increasing
