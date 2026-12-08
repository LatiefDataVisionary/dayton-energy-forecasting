# Analisis Prediktif Konsumsi Energi Listrik Per Jam (PJM - DAYTON)

Proyek mata kuliah **Analisis Prediktif** (Program Studi Sains Data, Semester 7) yang membandingkan performa tiga paradigma pemodelan deret waktu (*time series forecasting*) pada dataset konsumsi energi listrik per jam wilayah **Dayton Power & Light (PJM Interconnection)**:

1. **SARIMA** — Baseline statistik klasik (*Seasonal Autoregressive Integrated Moving Average*)
2. **XGBoost** — *Gradient Boosted Decision Trees* dengan rekayasa fitur lag, rolling, kalender, dan hari libur AS
3. **LSTM** — *Deep Learning* berbasis sekuens (*Long Short-Term Memory*)

---

## Dataset

- **Sumber:** [Hourly Energy Consumption — PJM Interconnection (Kaggle)](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption/data)
- **File:** `data/raw/DAYTON_hourly.csv`
- **Jumlah Observasi:** `121.275` baris (`2004-10-01 01:00:00` s.d. `2018-08-03 00:00:00`)
- **Target:** `DAYTON_MW` (beban konsumsi energi dalam Megawatt)

---

## Struktur Repositori

```text
├── .gitignore
├── README.md
├── requirements.txt
├── CHECKLIST_PROYEK.txt               # Checklist lengkap 9 fase pengerjaan
├── data/
│   ├── raw/                           # Dataset asli (read-only)
│   └── processed/                     # Dataset bersih, terurut, & hasil split
├── src/                               # Modul Python reusable
│   ├── __init__.py
│   ├── preprocessing.py               # Audit waktu, deduplikasi DST, reindex, split
│   ├── features.py                    # Fitur lag, rolling, siklikal, US holidays
│   └── evaluation.py                  # MAE, RMSE, MAPE, sMAPE, R2, visualisasi
├── notebooks/                         # Eksperimen bertahap (.ipynb)
│   ├── 01_eda_dayton_hourly.ipynb
│   ├── 02_preprocessing_and_features.ipynb
│   ├── 03_model_sarima_baseline.ipynb
│   ├── 04_model_xgboost.ipynb
│   ├── 05_model_lstm.ipynb
│   └── 06_model_comparison.ipynb
├── models/                            # Saved models & scalers
├── reports/
│   ├── figures/                       # Grafik resolusi tinggi
│   └── metrics/                       # Hasil evaluasi (JSON/CSV)
└── presentation/
    └── generate_ppt.py                # Generator presentasi otomatis (python-pptx)
```

---

## Protokol Pembagian Data & Evaluasi

Seluruh model dievaluasi secara adil (*apples-to-apples*) pada **Test Set kronologis yang sama** (tanpa *random shuffle*):

- **Train Set:** `2004-10-01` s.d. `2016-12-31`
- **Validation Set:** `2017-01-01` s.d. `2017-08-02`
- **Test Set:** `2017-08-03` s.d. `2018-08-03` (1 tahun penuh = `8.760` jam)
- **Metrik:** `MAE`, `RMSE`, `MAPE`, `sMAPE`, $R^2$, serta waktu training & inferensi.

---

## Cara Menjalankan

```bash
# 1. Buat & aktifkan virtual environment (opsional)
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependensi
pip install -r requirements.txt

# 3. Jalankan notebook di folder notebooks/ secara berurutan (01 -> 06)
jupyter notebook
```

---

**Penulis:** Lathif Ramadhan (`lathiframadhan18@gmail.com`)
