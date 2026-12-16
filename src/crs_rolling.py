"""Rolling window varian CRS (notebook-crs/21): helper jendela latih yang kausal dan pemilihan epoch LSTM.

Dua skema (analisis tambahan pasca-hasil, di luar spesifikasi beku v1):
- R{W}  : jendela tahunan bergulir sepanjang W tahun. Uji tahun Y dilatih pada (Y−W)…(Y−1).
- R{N}h : jendela pendek N hari (gaya Asinyo dkk. 2025) yang dilatih ulang per blok uji (default per bulan).
          Hari latih terakhir = hari pertama blok − LAG hari. LAG = 2 berarti hari D−2 sudah lengkap saat
          penerbitan 12.00 WIB D−1, sama dengan aturan fitur `kc_mean_d2`. Jadi tidak ada observasi yang belum
          tersedia saat penerbitan yang ikut dilatih.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_years(test_year: int, width: int, first_year: int) -> list[int]:
    """Tahun latih jendela bergulir W tahun untuk tahun uji Y: [Y−W, …, Y−1]."""
    if width < 1:
        raise ValueError("width harus ≥ 1")
    start = test_year - width
    if start < first_year:
        raise ValueError(f"jendela {width} tahun untuk uji {test_year} butuh data mulai {start} (< {first_year})")
    return list(range(start, test_year))


def short_blocks(test_days, window_days: int = 60, lag_days: int = 2, freq: str = "M") -> pd.DataFrame:
    """Bagi hari uji menjadi blok pelatihan ulang (freq 'M' = per bulan kalender, 'W' = per minggu, atau
    bilangan bulat = blok N hari). Tiap blok: model dilatih pada [train_start, train_end] lalu dipakai untuk
    semua hari blok itu. train_end = hari pertama blok − lag_days; panjang jendela = window_days hari.

    Mengembalikan DataFrame: block, block_start, block_end, train_start, train_end, n_test_days."""
    if lag_days < 2:
        raise ValueError("lag_days < 2 memakai hari D−1 yang belum lengkap saat penerbitan 12.00 WIB D−1")
    days = pd.DatetimeIndex(pd.to_datetime(pd.Index(test_days)).normalize().unique()).sort_values()
    if isinstance(freq, (int, np.integer)):
        key = (days - days[0]).days // int(freq)
    elif freq in ("M", "W"):
        key = days.to_period("M" if freq == "M" else "W-SUN").astype(str)
    else:
        raise ValueError(f"freq tidak dikenal: {freq}")
    rows = []
    for i, (_, g) in enumerate(pd.Series(days, index=days).groupby(np.asarray(key), sort=False)):
        d0 = g.iloc[0]
        te = d0 - pd.Timedelta(days=lag_days)
        rows.append({"block": i, "block_start": d0, "block_end": g.iloc[-1],
                     "train_start": te - pd.Timedelta(days=window_days - 1), "train_end": te,
                     "n_test_days": len(g)})
    out = pd.DataFrame(rows)
    assert_causal(out, lag_days)
    return out


def assert_causal(blocks: pd.DataFrame, lag_days: int = 2) -> None:
    """Hari latih terakhir harus ≤ hari pertama blok − lag_days (tidak ada hari uji dalam jendela latih)."""
    gap = (blocks["block_start"] - blocks["train_end"]).dt.days
    if (gap < lag_days).any():
        raise AssertionError("jendela latih memuat hari yang belum teramati saat penerbitan")


def block_of_day(target_day: pd.Series, blocks: pd.DataFrame) -> np.ndarray:
    """Nomor blok untuk tiap baris (−1 = di luar semua blok)."""
    d = pd.to_datetime(target_day).dt.normalize().to_numpy()
    out = np.full(len(d), -1, dtype=int)
    for b in blocks.itertuples():
        out[(d >= np.datetime64(b.block_start)) & (d <= np.datetime64(b.block_end))] = b.block
    return out


def day_mask(target_day: pd.Series, start, end) -> pd.Series:
    d = pd.to_datetime(target_day).dt.normalize()
    return (d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))


def choose_epoch(curves_v1, curves_v2=None) -> int:
    """Skema 4b notebook 19b: rata-rata kurva validasi antar seed (dinormalisasi ke minimumnya);
    bila ada kurva kedua (validasi Y−2), rata-ratakan keduanya. Mengembalikan n (epoch, mulai 1)."""
    m1 = np.asarray(curves_v1, float).mean(axis=0)
    score = m1 / m1.min()
    if curves_v2 is not None:
        m2 = np.asarray(curves_v2, float).mean(axis=0)
        n = min(len(m1), len(m2))
        score = (score[:n] + (m2 / m2.min())[:n]) / 2
    return int(np.argmin(score)) + 1


def comparisons(models_by_scheme: dict, refs=("bek", "exp"), extra=()) -> list[tuple[str, str, str]]:
    """Daftar pasangan uji (skema, model, acuan) yang ditetapkan sebelum melihat hasil."""
    out = [(s, m, r) for s, ms in models_by_scheme.items() for m in ms for r in refs]
    return out + list(extra)
