"""Feature engineering utilities for tabular time series forecasting (XGBoost)."""

from typing import Sequence, Tuple

import holidays
import numpy as np
import pandas as pd


DEFAULT_LAGS: Tuple[int, ...] = (1, 2, 3, 24, 48, 168, 336, 8760)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan fitur kalender, siklikal (sin/cos), dan hari libur nasional AS.

    Args:
        df: DataFrame dengan DatetimeIndex.

    Returns:
        DataFrame salinan dengan kolom fitur kalender tambahan.
    """
    out = df.copy()
    idx = out.index

    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["dayofyear"] = idx.dayofyear
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)

    # Encoding siklikal agar batas 23->00 atau Des->Jan tetap kontinu
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7.0)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)

    us_holidays = holidays.US(years=range(idx.year.min(), idx.year.max() + 1))
    out["is_holiday"] = pd.Series(idx.date, index=idx).isin(us_holidays).astype(int)
    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    target_col: str = "DAYTON_MW",
    lags: Sequence[int] = DEFAULT_LAGS,
) -> pd.DataFrame:
    """Menambahkan fitur lag dan statistik bergulir bebas kebocoran data masa depan.

    Seluruh statistik rolling dan EWM dihitung dari target yang sudah digeser
    minimal 1 jam ke belakang (shift(1)) sehingga informasi pada waktu t tidak
    pernah bocor ke fitur prediksi waktu t.

    Args:
        df: DataFrame berurutan kronologis dengan kolom target.
        target_col: Nama kolom target numerik.
        lags: Daftar lag dalam satuan jam.

    Returns:
        DataFrame dengan fitur lag dan rolling tambahan.
    """
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out[target_col].shift(lag)

    shifted = out[target_col].shift(1)
    out["rolling_mean_24"] = shifted.rolling(window=24).mean()
    out["rolling_std_24"] = shifted.rolling(window=24).std()
    out["rolling_mean_168"] = shifted.rolling(window=168).mean()
    out["rolling_std_168"] = shifted.rolling(window=168).std()
    out["ewm_mean_24"] = shifted.ewm(span=24, adjust=False).mean()
    return out


def build_supervised_dataset(
    series: pd.Series,
    lags: Sequence[int] = DEFAULT_LAGS,
    drop_na: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Membangun matriks fitur X dan vektor target y untuk model tabular.

    Args:
        series: Series konsumsi energi per jam yang telah dibersihkan.
        lags: Daftar lag dalam satuan jam.
        drop_na: Jika True, menghapus baris awal yang memiliki NaN akibat lag.

    Returns:
        Tuple (X, y) siap latih dengan indeks DatetimeIndex.
    """
    df = series.to_frame(name="DAYTON_MW")
    df = add_calendar_features(df)
    df = add_lag_and_rolling_features(df, target_col="DAYTON_MW", lags=lags)

    if drop_na:
        df = df.dropna()

    y = df["DAYTON_MW"].copy()
    X = df.drop(columns=["DAYTON_MW"])
    return X, y
