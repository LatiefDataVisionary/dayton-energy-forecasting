"""Preprocessing and chronological splitting utilities for DAYTON hourly data."""

from pathlib import Path
from typing import Tuple

import pandas as pd


def load_and_clean_dayton(filepath: Path | str) -> pd.Series:
    """Memuat dataset DAYTON mentah, mengurutkan waktu, dan menambal celah jam.

    Langkah pembersihan meliputi pengurutan kronologis, agregasi rata-rata
    pada timestamp duplikat akibat Daylight Saving Time (DST), reindexing ke
    frekuensi per jam penuh ('h'), serta interpolasi linier berbasis waktu.

    Args:
        filepath: Lokasi file CSV mentah DAYTON_hourly.csv.

    Returns:
        Series konsumsi energi per jam (DAYTON_MW) berindeks DatetimeIndex.
    """
    df = pd.read_csv(filepath)
    df["Datetime"] = pd.to_datetime(df["Datetime"])

    # Urutkan kronologis dan gabungkan timestamp duplikat (DST fall-back)
    ts = df.groupby("Datetime")["DAYTON_MW"].mean().sort_index()

    # Reindex ke grid per jam penuh dan interpolasi jam hilang (DST spring-forward)
    full_idx = pd.date_range(start=ts.index.min(), end=ts.index.max(), freq="h")
    ts_clean = ts.reindex(full_idx).interpolate(method="time")
    ts_clean.index.name = "Datetime"
    ts_clean.name = "DAYTON_MW"
    return ts_clean


def split_chronological(
    series: pd.Series,
    val_start: str = "2017-01-01 00:00:00",
    test_start: str = "2017-08-03 00:00:00",
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Membagi deret waktu menjadi Train, Validation, dan Test secara kronologis.

    Args:
        series: Series konsumsi energi per jam yang sudah bersih dan terurut.
        val_start: Timestamp awal Validation Set (inklusif).
        test_start: Timestamp awal Test Set (inklusif).

    Returns:
        Tuple berisi (train_series, val_series, test_series).
    """
    val_ts = pd.Timestamp(val_start)
    test_ts = pd.Timestamp(test_start)

    if not (series.index.min() < val_ts < test_ts < series.index.max()):
        raise ValueError("Batas waktu split harus berada di dalam rentang data.")

    train = series.loc[series.index < val_ts].copy()
    val = series.loc[(series.index >= val_ts) & (series.index < test_ts)].copy()
    test = series.loc[series.index >= test_ts].copy()
    return train, val, test


def save_clean_series(series: pd.Series, output_path: Path | str) -> None:
    """Menyimpan Series bersih ke format Parquet.

    Args:
        series: Series konsumsi energi per jam yang telah dibersihkan.
        output_path: Jalur file tujuan (.parquet).
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    series.to_frame().to_parquet(path)
