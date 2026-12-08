"""Evaluation metrics, persistence, and plotting helpers for forecasting models."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    model_name: str,
    train_time_sec: Optional[float] = None,
    infer_time_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Menghitung metrik evaluasi standar peramalan deret waktu.

    Args:
        y_true: Nilai aktual target dalam skala asli (MW).
        y_pred: Nilai prediksi model dalam skala asli (MW).
        model_name: Nama identifikasi model.
        train_time_sec: Durasi pelatihan model dalam detik (opsional).
        infer_time_sec: Durasi inferensi pada Test Set dalam detik (opsional).

    Returns:
        Dictionary berisi MAE, RMSE, MAPE (%), sMAPE (%), R2, dan waktu eksekusi.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mape = float(np.mean(np.abs((yt - yp) / np.where(yt == 0, 1e-8, yt))) * 100.0)
    smape = float(
        np.mean(2.0 * np.abs(yp - yt) / (np.abs(yt) + np.abs(yp) + 1e-8)) * 100.0
    )
    r2 = float(r2_score(yt, yp))

    metrics: Dict[str, Any] = {
        "model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE_pct": round(mape, 4),
        "sMAPE_pct": round(smape, 4),
        "R2": round(r2, 6),
        "n_samples": int(len(yt)),
    }
    if train_time_sec is not None:
        metrics["train_time_sec"] = round(float(train_time_sec), 3)
    if infer_time_sec is not None:
        metrics["infer_time_sec"] = round(float(infer_time_sec), 3)
    return metrics


def save_model_results(
    metrics: Dict[str, Any],
    y_true: pd.Series,
    y_pred: np.ndarray | pd.Series,
    metrics_dir: Path | str,
    model_slug: str,
) -> None:
    """Menyimpan ringkasan metrik (JSON) dan hasil prediksi (Parquet) ke disk.

    Args:
        metrics: Dictionary hasil dari compute_regression_metrics.
        y_true: Series nilai aktual dengan DatetimeIndex.
        y_pred: Array atau Series nilai prediksi sejajar dengan y_true.
        metrics_dir: Direktori penyimpanan (misal reports/metrics).
        model_slug: Prefix nama file (misal 'sarima', 'xgboost', 'lstm').
    """
    out_dir = Path(metrics_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{model_slug}_results.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pred_df = pd.DataFrame(
        {"y_true": np.asarray(y_true, dtype=float), "y_pred": np.asarray(y_pred, dtype=float)},
        index=y_true.index,
    )
    pred_df.to_parquet(out_dir / f"{model_slug}_predictions.parquet")
