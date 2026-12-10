import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stasiun as S  # noqa: E402

LAT, LON, ALT = -6.8899, 107.61, 770


def _csv(tmp_path, t0="2020-04-01 00:00:10", days=2, name="a.csv", f=None):
    t = pd.date_range(t0, periods=1440 * days, freq="1min")
    sol = S.solar(t.tz_localize("Asia/Jakarta").tz_convert("UTC"), LAT, LON, ALT)
    ghi = 0.8 * sol["ghi_cs"].to_numpy()
    d = pd.DataFrame({"waktu_WIB": t.strftime("%Y-%m-%d %H:%M:%S"), "outsideTemp (°C)": 25.0,
                      "outsideDewPt (°C)": 20.0, "outsideHumidity (%)": 75.0, "solarRad (W/m²)": ghi.round(1),
                      "UV": 1.0, "rainRate (in/jam)": 0.0, "dailyRainMM (mm)": 0.0})
    if f:
        f(d)
    p = tmp_path / name
    d.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def test_load_dedup_and_utc(tmp_path):
    p1 = _csv(tmp_path, name="a.csv")
    p2 = _csv(tmp_path, name="b.csv")          # identik -> semua ganda
    d, info = S.load_raw([p1, p2])
    assert info["exact_duplicates"] == 1440 * 2
    assert str(d.index.tz) == "UTC"
    assert d.index[0] == pd.Timestamp("2020-03-31 17:00:10", tz="UTC")
    assert set(S.VARS) <= set(d.columns)


def test_qc_rules(tmp_path):
    def spoil(d):
        d.loc[0:9, "outsideDewPt (°C)"] = -99999.0                      # R1
        d.loc[100:104, ["outsideTemp (°C)", "outsideHumidity (%)"]] = 0.0  # R2
        noon = d.index[d["waktu_WIB"].str.endswith("12:00:10")][0]
        d.loc[noon:noon + 4, "solarRad (W/m²)"] = 0.0                    # R5
        d.loc[noon + 60:noon + 100, "solarRad (W/m²)"] = 555.0           # R7 (41 menit macet)
        d.loc[noon + 200, "solarRad (W/m²)"] = 3000.0                    # R8
        d.loc[1440:, "solarRad (W/m²)"] = 0.0                            # R6 hari ke-2 mati
    d, _ = S.load_raw(_csv(tmp_path, f=spoil))
    q, summ = S.qc_minute(d, LAT, LON, ALT)
    n = summ.set_index(["aturan", "variabel"])["n"]
    assert n[("R1 kode hilang", "dewpt")] == 10
    assert n[("R2 baris pengisi (RH=0 & suhu 0 °C/0 °F)", "semua")] == 5
    assert n[("R5 radiasi 0 di siang hari", "ghi")] >= 5
    assert n[("R7 radiasi macet >= 30 menit", "ghi")] == 41
    assert n[("R8 di atas batas BSRN", "ghi")] == 1
    day2 = q.index.tz_convert("Asia/Jakarta").normalize() == pd.Timestamp("2020-04-02", tz="Asia/Jakarta")
    assert q.loc[day2, "ghi"].isna().all()


def test_hourly_period_ending_and_kc(tmp_path):
    d, _ = S.load_raw(_csv(tmp_path, days=1))
    q, _ = S.qc_minute(d, LAT, LON, ALT)
    H = S.to_hourly(q, LAT, LON, ALT, kmax_edges=[0, 40, 60, 70, 75, 85],
                    kmax_values=[1.0389, 1.0621, 1.1103, 1.1685, 1.7094])
    # jam berlabel 05:00 UTC (12 WIB) berisi sampel 04:00:10..04:59:10 UTC
    t = pd.Timestamp("2020-04-01 05:00", tz="UTC")
    exp = q["ghi"][(q.index > t - pd.Timedelta("1h")) & (q.index <= t)].mean()
    assert abs(H.loc[t, "ghi"] - exp) < 1e-9
    mid = H[(H["zenith"] < 60) & H["st_ok"]]
    assert np.allclose(mid["kc"], 0.8, atol=0.02)
    assert not H["over_kmax"].any()


def test_attach_and_truth():
    idx = pd.date_range("2020-04-01 01:00", periods=3, freq="h", tz="UTC")
    H = pd.DataFrame({"ghi": [100.0, 200.0, np.nan], "kc": [0.5, 0.6, np.nan], "st_ok": [True, True, False]}, index=idx)
    P = pd.DataFrame({"target_time_utc": idx, "y_ghi": [110.0, 190.0, 300.0], "y_kc": [0.55, 0.58, 0.7],
                      "is_day": True, "eval_valid": True, "pred_a": [1.0, 2.0, 3.0]})
    P = S.attach_station(P, H)
    m = S.common_rows(P, ["pred_a"])
    assert m.tolist() == [True, True, False]
    Q = S.as_station_truth(P, m, scale=0.5)
    assert Q["y_ghi"].tolist()[:2] == [200.0, 400.0] and Q["y_ghi_nsrdb"].iloc[0] == 110.0
    c = S.compare_sources(P, m)
    assert np.isclose(c["MBE"].iloc[0], 0.0)
