# Analisis Prediktif Konsumsi Energi Listrik Per Jam (PJM - DAYTON)

Proyek ini disusun untuk memenuhi tugas mata kuliah **Analisis Prediktif** pada Program Studi **Sains Data (Semester 7)**. Penelitian ini membandingkan kinerja tiga paradigma peramalan deret waktu (*time series forecasting*), yakni model statistik klasik **SARIMA**, algoritma *machine learning* berbasis pohon keputusan **XGBoost**, arsitektur *deep learning* berulang **LSTM**, serta skema penyempurnaan hibrida **SARIMA + Prediksi Residu XGBoost** (*residual refinement*), pada data konsumsi beban listrik per jam wilayah **Dayton Power & Light (PJM Interconnection)**.

**Penulis**
Lathif Ramadhan ([lathiframadhan18@gmail.com](mailto:lathiframadhan18@gmail.com))

---

## Daftar Isi

1. [Ringkasan Eksekutif](#1-ringkasan-eksekutif)
2. [Latar Belakang dan Rumusan Masalah](#2-latar-belakang-dan-rumusan-masalah)
3. [Profil Dataset dan Audit Kualitas Data](#3-profil-dataset-dan-audit-kualitas-data)
4. [Analisis Data Eksploratif (EDA)](#4-analisis-data-eksploratif-eda)
5. [Prapemrosesan dan Rekayasa Fitur](#5-prapemrosesan-dan-rekayasa-fitur)
6. [Metodologi Pemodelan](#6-metodologi-pemodelan)
7. [Hasil Komparasi dan Pembahasan](#7-hasil-komparasi-dan-pembahasan)
8. [Kesimpulan dan Saran Pengembangan](#8-kesimpulan-dan-saran-pengembangan)
9. [Struktur Repositori dan Panduan Reproduksi](#9-struktur-repositori-dan-panduan-reproduksi)

---

## 1. Ringkasan Eksekutif

Peramalan beban listrik jangka pendek (*short-term load forecasting*) merupakan komponen vital dalam menjaga kestabilan jaringan transmisi dan efisiensi pembangkitan daya. Pada proyek ini, seluruh model dievaluasi secara setara (*apples-to-apples*) pada **Test Set kronologis yang identik** selama satu tahun penuh (`2017-08-03 00:00:00` hingga `2018-08-03 00:00:00`, sebanyak `8.761` jam).

Hasil eksperimen menunjukkan bahwa **XGBoost Regressor** mencapai performa terbaik di seluruh metrik akurasi maupun efisiensi komputasi dengan nilai **MAE `17,37` MW**, **RMSE `25,46` MW**, **MAPE `0,8514%`**, dan **$R^2$ `0,9951`**, serta waktu inferensi hanya `0,11` detik. Skema **Hybrid (SARIMA + Residu XGBoost)** menempati peringkat kedua (`MAE 18,17` MW, `RMSE 28,07` MW, `MAPE 0,9017%`, $R^2$ `0,9941`), berhasil memangkas galat **SARIMA(1,1,2)(1,1,1,24)** biasa (`RMSE 30,22` MW, `MAPE 1,0192%`) dan mengungguli **LSTM 2-Layer** (`RMSE 31,68` MW, `MAPE 1,1062%`) pada skema prediksi satu langkah ke depan (*one-step-ahead*).

---

## 2. Latar Belakang dan Rumusan Masalah

Konsumsi energi listrik per jam memiliki karakteristik deret waktu yang kompleks. Pola bebannya dipengaruhi oleh siklus aktivitas manusia harian (24 jam), perbedaan hari kerja dan akhir pekan (168 jam), hari libur nasional, serta perubahan musim tahunan (suhu musim panas dan musim dingin). Volume data yang besar (lebih dari `120.000` baris) juga menuntut pemilihan arsitektur model yang tidak hanya akurat, tetapi juga efisien secara komputasi.

Berdasarkan tantangan tersebut, penelitian ini merumuskan tiga pertanyaan utama.

1. Bagaimana karakteristik statistik, pola musiman ganda, dan integritas kronologis pada dataset `DAYTON_hourly.csv`?
2. Bagaimana kinerja model statistik klasik (**SARIMA**) dibandingkan dengan model *machine learning* tabular (**XGBoost**) dan *deep learning* sekuensial (**LSTM**) pada data uji yang sama?
3. Pada kondisi jam atau musim tertentu, di manakah letak keunggulan dan kelemahan masing-masing model?

---

## 3. Profil Dataset dan Audit Kualitas Data

Dataset yang digunakan bersumber dari Kaggle [*Hourly Energy Consumption — PJM Interconnection*](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption/data) pada berkas `data/raw/DAYTON_hourly.csv`. Data ini mencatat konsumsi energi listrik dalam satuan Megawatt (MW) di wilayah operasional Dayton, Ohio, Amerika Serikat.

### 3.1 Temuan Audit Integritas Waktu

Pemeriksaan awal terhadap berkas mentah menemukan beberapa anomali struktural yang umum terjadi pada arsip data PJM.

| Parameter Audit | Hasil Pemeriksaan Awal | Tindak Lanjut Prapemrosesan |
| :--- | :--- | :--- |
| Jumlah baris mentah | `121.275` baris (`2` kolom) | Dipertahankan seluruhnya untuk dibersihkan |
| Rentang waktu | `2004-10-01 01:00:00` s.d. `2018-08-03 00:00:00` | Ditetapkan sebagai batas grid waktu penuh |
| Nilai kosong (`NaN`) | `0` pada `Datetime` dan `DAYTON_MW` | Tidak ada *missing value* awal |
| Keteraturan kronologis | `False` (baris tidak terurut dari waktu terawal) | Diurutkan kronologis menggunakan `sort_index()` |
| *Timestamp* duplikat | `4` *timestamp* ganda (`8` baris) pada transisi DST November | Diagregasi dengan nilai rata-rata (`mean()`) |
| Jam hilang (*missing hours*) | `25` jam hilang dari total `121.296` jam yang diharapkan | Dilakukan `reindex(freq="h")` dan interpolasi berbasis waktu |

### 3.2 Statistik Deskriptif

Setelah pembersihan dan pengisian grid waktu penuh menjadi `121.296` jam, ringkasan distribusi `DAYTON_MW` disajikan pada tabel berikut.

| Statistik | Nilai |
| :--- | :--- |
| Jumlah Observasi (`Count`) | `121.296` jam |
| Rata-rata (`Mean`) | `2.037,87` MW |
| Standar Deviasi (`Std`) | `393,39` MW |
| Nilai Minimum (`Min`) | `982,00` MW |
| Kuartil 1 (`Q1`) | `1.749,00` MW |
| Median (`Q2`) | `2.009,00` MW |
| Kuartil 3 (`Q3`) | `2.279,00` MW |
| Nilai Maksimum (`Max`) | `3.746,00` MW |
| Kemiringan (`Skewness`) | `0,5238` |
| Keruncingan (`Excess Kurtosis`) | `0,2543` |
| Pencilan IQR (`> 3.074,00` MW) | `1.535` titik (`1,27%`) |

Seluruh titik di atas batas atas IQR merupakan lonjakan beban puncak aktual akibat cuaca ekstrem, bukan kesalahan pencatatan sensor, sehingga tetap dipertahankan di dalam pemodelan.

---

## 4. Analisis Data Eksploratif (EDA)

Seluruh tahapan eksplorasi terdokumentasi dan tereksekusi secara berurutan pada [01_eda_dayton_hourly.ipynb](notebooks/01_eda_dayton_hourly.ipynb).

### 4.1 Distribusi Nilai dan Deret Waktu Multi-Skala

Distribusi konsumsi energi memperlihatkan kemiringan positif ringan (*right-skewed*) dengan ekor kanan yang memanjang hingga `3.746` MW. Pada pengamatan multi-skala, tampak siklus musiman tahunan yang berulang stabil dengan puncak pada musim panas dan musim dingin, serta pola siklus harian 24 jam yang sangat teratur.

![Distribusi Konsumsi Energi Listrik](reports/figures/01_eda_distribution.png)

![Visualisasi Deret Waktu Multi-Skala](reports/figures/02_eda_timeseries_multiscale.png)

### 4.2 Pola Musiman Ganda (*Multi-Seasonality*) dan Hari Libur AS

Konsumsi energi di wilayah Dayton memiliki tiga siklus periodik utama yang dikonfirmasi melalui agregasi per jam, hari dalam seminggu, dan bulan.

| Dimensi Siklus | Titik Puncak (*Peak*) | Titik Terendah (*Trough*) | Keterangan |
| :--- | :--- | :--- | :--- |
| Harian (24 jam) | Pukul `19:00` (`2.257,96` MW) | Pukul `04:00` (`1.643,77` MW) | Aktivitas rumah tangga dan komersial memuncak pada sore hingga malam hari |
| Mingguan (168 jam) | Selasa (`2.146,55` MW) | Minggu (`1.793,84` MW) | Beban industri dan perkantoran menurun signifikan pada akhir pekan |
| Tahunan (8.766 jam) | Agustus (`2.264,32` MW) | April (`1.791,54` MW) | Penggunaan pendingin udara (*AC*) mendominasi beban puncak musim panas |

![Pola Musiman Per Jam, Hari, dan Bulan](reports/figures/03_eda_seasonality_patterns.png)

![Heatmap Konsumsi Energi Hari vs Jam](reports/figures/04_eda_heatmap_hour_dow.png)

Selain itu, perbandingan pada hari libur federal Amerika Serikat menunjukkan bahwa rata-rata beban pada hari libur (`1.921,07` MW) turun sekitar `209` MW dibandingkan hari kerja biasa (`2.130,21` MW), sehingga mendekati profil akhir pekan (`1.825,68` MW). Temuan ini menjadi landasan empiris penyertaan fitur `is_holiday` pada model XGBoost.

![Perbandingan Hari Kerja, Akhir Pekan, dan Hari Libur AS](reports/figures/08_eda_holidays_comparison.png)

### 4.3 Dekomposisi STL, Tren Jangka Panjang, dan Korelasi Lag

Dekomposisi *Seasonal and Trend using Loess* (STL) memisahkan deret waktu menjadi komponen tren, musiman harian dengan amplitudo sekitar $\pm 350$ MW, dan residual. Pengamatan tren bergulir 365 hari juga memperlihatkan bahwa rata-rata beban pada tahun 2005 hingga 2008 (`2.096` hingga `2.178` MW) sedikit lebih tinggi dibandingkan periode 2009 hingga 2017 (`1.965` hingga `2.029` MW), yang membenarkan penggunaan *recent training window* pada model SARIMA. Estimasi optimal parameter Box-Cox menghasilkan $\lambda = -0,0136$ dengan koefisien variasi tahunan yang stabil di kisaran `18,08%` hingga `20,37%`.

![Dekomposisi STL Konsumsi Energi](reports/figures/05_eda_stl_decomposition.png)

![Tren Jangka Panjang dan Kestabilan Varians](reports/figures/07_eda_long_term_trend.png)

Evaluasi korelasi Pearson terhadap nilai lag menunjukkan ketergantungan temporal yang sangat kuat pada `Lag 1` ($r = 0,9755$), `Lag 24` ($r = 0,8224$), dan `Lag 168` ($r = 0,6859$).

![Lag Plot dan Korelasi Pearson](reports/figures/09_eda_lag_plots.png)

### 4.4 Uji Stasioneritas (ADF & KPSS) dan Autokorelasi (ACF/PACF)

Pengujian pada sampel dua tahun terakhir (`17.520` jam) menunjukkan bahwa pada level awal, uji KPSS berada tepat di ambang batas stasioneritas (`stat = 0,4614`, `p = 0,0507`), sedangkan pada data penuh 13,8 tahun uji KPSS menolak stasioneritas level (`stat = 3,1364`, `p < 0,01`). Setelah dilakukan *differencing* non-musiman ($d=1$) dan musiman harian ($D=1, s=24$), kedua uji (ADF dan KPSS) mengonfirmasi kondisi stasioner yang kuat (`ADF p < 0,0001`, `KPSS p = 0,1000`).

| Transformasi | ADF Stat | ADF *p-value* | KPSS Stat | KPSS *p-value* | Kesimpulan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Original (Level) | `-18,2467` | `2,35e-30` | `0,4614` | `0,0507` | Ambang batas |
| *First Difference* (`d=1`) | `-20,5779` | `0,00e+00` | `0,0021` | `0,1000` | Stasioner |
| *Seasonal Difference* (`D=1, s=24`) | `-17,0512` | `8,07e-30` | `0,0103` | `0,1000` | Stasioner |
| *Combined Diff* (`d=1, D=24`) | `-31,5474` | `0,00e+00` | `0,0009` | `0,1000` | Stasioner |

![Plot ACF dan PACF Sebelum dan Sesudah Differencing](reports/figures/06_eda_acf_pacf.png)

---

## 5. Prapemrosesan dan Rekayasa Fitur

Seluruh *pipeline* prapemrosesan diimplementasikan secara modular pada [src/preprocessing.py](src/preprocessing.py), [src/features.py](src/features.py), dan [src/evaluation.py](src/evaluation.py), serta dijalankan pada [02_preprocessing_and_features.ipynb](notebooks/02_preprocessing_and_features.ipynb).

### 5.1 Pembagian Data Kronologis

Untuk mencegah kebocoran informasi masa depan (*future leakage*), data dibagi secara berurutan tanpa pengacakan (*no random shuffle*).

| Partisi | Rentang Waktu | Jumlah Jam | Proporsi | Rata-rata (MW) | Std (MW) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Train Set** | `2004-10-01 01:00` s.d. `2016-12-31 23:00` | `107.399` | `88,54%` | `2.041,66` | `396,94` |
| **Validation Set** | `2017-01-01 00:00` s.d. `2017-08-02 23:00` | `5.136` | `4,23%` | `1.973,38` | `357,89` |
| **Test Set** | `2017-08-03 00:00` s.d. `2018-08-03 00:00` | `8.761` | `7,22%` | `2.027,81` | `365,59` |

![Skema Pembagian Data Kronologis](reports/figures/10_eda_train_val_test_split.png)

### 5.2 Rekayasa Fitur Tabular Bebas Kebocoran (*Anti-Leakage*)

Untuk model **XGBoost**, dibentuk `25` fitur prediktor dengan tetap memastikan seluruh fitur historis dihitung dari data yang telah digeser minimal satu jam ke belakang (`shift(1)`).

1. **Fitur Kalender dan Siklikal (11 fitur):** `hour`, `dayofweek`, `month`, `dayofyear`, `is_weekend`, serta pasangan transformasi trigonometri `sin` dan `cos` untuk jam (`P=24`), hari (`P=7`), dan hari dalam setahun (`P=365,25`).
2. **Fitur Kontekstual (1 fitur):** `is_holiday` untuk menandai hari libur federal Amerika Serikat menggunakan pustaka `holidays`.
3. **Fitur Lag (8 fitur):** `lag_1`, `lag_2`, `lag_3`, `lag_24`, `lag_48`, `lag_168`, `lag_336`, dan `lag_8760`.
4. **Fitur Statistik Bergulir (5 fitur):** `rolling_mean_24`, `rolling_std_24`, `rolling_mean_168`, `rolling_std_168`, serta `ewm_mean_24`.

Setelah menghilangkan `8.760` baris awal yang mengandung nilai kosong akibat pembentukan `lag_8760`, matriks fitur akhir berukuran `112.536 × 25` kolom (`98.639` baris Train, `5.136` baris Validation, dan `8.761` baris Test).

---

## 6. Metodologi Pemodelan

### 6.1 Baseline Statistik: SARIMA ([03_model_sarima_baseline.ipynb](notebooks/03_model_sarima_baseline.ipynb))

Model $\text{SARIMA}(p,d,q)(P,D,Q)_s$ bersifat univariat dan hanya menerima indeks waktu serta nilai `DAYTON_MW`. Agar estimasi *state-space Maximum Likelihood* efisien secara komputasi sekaligus terhindar dari pergeseran level dekade lalu, model dilatih pada jendela dua tahun terakhir sebelum masa uji (`2015-08-03` s.d. `2017-08-02`, sebanyak `17.544` jam) dengan periode musiman $s = 24$.

Seleksi orde berdasarkan nilai AIC terkecil memilih **`SARIMA(1, 1, 2)(1, 1, 1, 24)`** (`AIC = 14.073,57`, `BIC = 14.104,99`). Evaluasi pada `8.761` jam Test Set dilakukan menggunakan pembaruan Kalman Filter *one-step-ahead* (`apply()`). Uji Ljung-Box pada residual (`lag 24: p = 8,87e-82`, `lag 48: p = 2,04e-135`) mengindikasikan masih adanya sisa autokorelasi akibat siklus mingguan, tahunan, dan efek non-linear yang tidak tertangkap oleh satu periode musiman $s=24$.

![Diagnostik Residual Model SARIMA](reports/figures/11_sarima_diagnostics.png)

![Sampel Prediksi SARIMA vs Aktual](reports/figures/12_sarima_forecast_sample.png)

### 6.2 Machine Learning Tabular: XGBoost Regressor ([04_model_xgboost.ipynb](notebooks/04_model_xgboost.ipynb))

Model **XGBoost** dilatih menggunakan algoritma histogram (`tree_method="hist"`) dengan *hyperparameter tuning* terarah pada Validation Set dan mekanisme `early_stopping_rounds=30`. Konfigurasi terbaik menghasilkan **Validation RMSE `24,9294` MW** pada parameter `max_depth=6`, `learning_rate=0,05`, `subsample=0,85`, `colsample_bytree=0,85`, `reg_lambda=1,0`, dan `n_estimators=998`. Model final kemudian dilatih ulang pada gabungan Train dan Validation Set hingga `2017-08-02` sebelum diuji pada Test Set.

Analisis *Feature Importance* berbasis *Gain* mengonfirmasi bahwa `lag_1`, `lag_2`, `lag_24`, `hour_cos`, `hour`, dan `lag_168` menjadi kontributor paling dominan dalam menekan galat prediksi.

![Top 15 Feature Importance XGBoost](reports/figures/13_xgboost_feature_importance.png)

![Sampel Prediksi XGBoost vs Aktual](reports/figures/14_xgboost_forecast_sample.png)

### 6.3 Deep Learning Sekuensial: LSTM ([05_model_lstm.ipynb](notebooks/05_model_lstm.ipynb))

Model **LSTM** dibangun menggunakan PyTorch dengan dua lapisan bertumpuk (`hidden_size=48`, `dropout=0,2`) dan *head* regresi linier (`48 -> 32 -> 1`). Masukan berupa sekuens multivariat berdurasi `lookback = 48` jam dengan `5` fitur per langkah waktu, yakni beban listrik ternormalisasi (`StandardScaler` yang di-*fit* hanya pada Train Set dengan `mean = 2.041,66` MW dan `std = 396,94` MW) serta komponen siklikal `hour_sin`, `hour_cos`, `dow_sin`, dan `dow_cos`.

Pelatihan dijalankan pada CPU dengan `batch_size=1024`, fungsi kerugian `HuberLoss(delta=1.0)`, pengoptimal `Adam(lr=2e-3)`, penjadwalan laju belajar `ReduceLROnPlateau`, dan `EarlyStopping`. Kurva pembelajaran menunjukkan konvergensi yang stabil tanpa *overfitting*, di mana *Train Loss* turun dari `0,10349` ke `0,00420` dan *Validation Loss* mencapai titik terbaik `0,00308` pada *epoch* ke-11.

![Kurva Pembelajaran Model LSTM](reports/figures/15_lstm_learning_curve.png)

![Sampel Prediksi LSTM vs Aktual](reports/figures/16_lstm_forecast_sample.png)

### 6.4 Model Hibrida (*Residual Refinement*): SARIMA + Residu XGBoost ([07_hybrid_sarima_residual_ml.ipynb](notebooks/07_hybrid_sarima_residual_ml.ipynb))

Untuk memadukan keunggulan pemodelan linier SARIMA dan kapasitas non-linear *machine learning*, diterapkan skema *residual refinement* melalui tiga partisi berurutan. Pertama, model SARIMA dilatih pada data latih tahun `2016` (`8.784` jam). Kedua, model memprediksi partisi data aktual (*validation set*, `5.136` jam) secara *one-step-ahead* untuk membentuk deret residu $r_t = y_t - \hat{y}_{\text{SARIMA}, t}$. Ketiga, **XGBoost** dilatih pada deret residu tersebut dengan fitur lag residu (`1, 2, 3, 24, 48, 168`), statistik bergulir residu, komponen kalender, serta indikator hari libur AS.

Prediksi akhir hibrida pada Test Set (`8.761` jam) dihitung sebagai penjumlahan $\hat{y}_{\text{Hybrid}, t} = \hat{y}_{\text{SARIMA}, t} + \hat{r}_{\text{XGBoost}, t}$. Dibandingkan dengan SARIMA biasa pada partisi latih yang sama (`RMSE 30,5995` MW), model hibrida menurunkan RMSE sebesar `8,26%` menjadi `28,0734` MW (`MAE 18,1697` MW, `MAPE 0,9017%`, $R^2 = 0,994103$).

![Perbandingan SARIMA Biasa vs Hybrid Refinement](reports/figures/20_hybrid_sarima_vs_residual_xgb.png)

---

## 7. Hasil Komparasi dan Pembahasan

Seluruh evaluasi gabungan terdokumentasi pada [06_model_comparison.ipynb](notebooks/06_model_comparison.ipynb) dengan ringkasan tersimpan di [comparison_summary.csv](reports/metrics/comparison_summary.csv).

### 7.1 Tabel Perbandingan Rinci Keempat Model

| Aspek Perbandingan | XGBoost Regressor | Hybrid (SARIMA + Residu XGBoost) | SARIMA (Baseline) | LSTM (Deep Learning) |
| :--- | :--- | :--- | :--- | :--- |
| **Metode / Arsitektur** | *Gradient Boosted Trees* (`max_depth=6`, `998` trees) | SARIMA + XGBoost (`max_depth=4`, `247` trees residu) | `SARIMA(1,1,2)(1,1,1,24)` univariat | PyTorch 2-Layer LSTM (`hidden=48`, `dropout=0,2`) |
| **Data Latih** | `98.639` jam (2005–2016, + `5.136` Val pada final) | `8.784` jam SARIMA (`2016`) + residu Val | `17.544` jam (2 tahun: Agu 2015 s.d. Agu 2017) | `107.351` sekuens (Okt 2004 s.d. Des 2016) |
| **Data Validasi** | `5.136` jam (Jan–Agu 2017) untuk *tuning* & *early stopping* | `5.136` jam (Jan–Agu 2017) sebagai data aktual cek residu | Seleksi AIC pada `1.440` jam terakhir | `5.136` jam (Jan–Agu 2017) untuk *early stopping* |
| **Data Uji (*Test Set*)** | `8.761` jam (Agu 2017 s.d. Agu 2018) | `8.761` jam (Agu 2017 s.d. Agu 2018) | `8.761` jam (Agu 2017 s.d. Agu 2018) | `8.761` jam (Agu 2017 s.d. Agu 2018) |
| **Fitur Masukan** | `25` fitur tabular (lag, *rolling*, siklikal, hari libur AS) | Univariat SARIMA + fitur lag residu & kalender | Univariat (`DAYTON_MW` historis) | `5` fitur sekuens (`lookback=48` jam + siklikal) |
| **Teknik Evaluasi** | Prediksi satu langkah ke depan pada matriks fitur uji | *One-step-ahead* SARIMA + koreksi residu XGBoost | *One-step-ahead* Kalman Filter (`apply`) | Prediksi sekuens satu langkah ke depan (`t+1`) |
| **MAE (MW)** | **`17,3704`** | `18,1697` | `20,1817` | `22,3741` |
| **RMSE (MW)** | **`25,4642`** | `28,0734` | `30,2165` | `31,6754` |
| **MAPE (%)** | **`0,8514%`** | `0,9017%` | `1,0192%` | `1,1062%` |
| **sMAPE (%)** | **`0,8508%`** | `0,9018%` | `1,0194%` | `1,1046%` |
| **$R^2$ Score** | **`0,995148`** | `0,994103` | `0,993168` | `0,992492` |
| **Waktu Pelatihan** | **`14,31` detik** | `476,85` detik (SARIMA + XGBoost residu) | `164,61` detik (~2,7 menit) | `421,67` detik (~7,0 menit di CPU) |
| **Waktu Inferensi** | `0,11` detik | **`0,10` detik** (tahap koreksi XGBoost) | `79,37` detik | `0,75` detik |

![Perbandingan Metrik Error Ketiga Model](reports/figures/17_comparison_metrics_bar.png)

### 7.2 Analisis Kurva Prediksi Musim Ekstrem dan Profil Galat

Pengamatan *overlay* pada minggu beban puncak musim panas (`8` hingga `14 Juli 2018`) dan minggu musim dingin (`8` hingga `14 Januari 2018`) memperlihatkan bahwa ketiga model mampu mengikuti fase siklus harian dengan baik, namun XGBoost paling presisi dalam menangkap puncak beban dan perubahan gradien harian.

![Overlay Prediksi Aktual vs Tiga Model](reports/figures/18_comparison_forecast_overlay.png)

Analisis profil MAE berdasarkan jam dalam sehari mengungkapkan temuan yang sangat penting pada periode transisi pagi dan sore hari.

| Jam (WIB Lokal Data) | MAE XGBoost (MW) | MAE Hybrid (MW) | MAE SARIMA (MW) | MAE LSTM (MW) | Keterangan |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `04:00` | **`9,70`** | `9,87` | `11,22` | `11,91` | Beban dasar dini hari relatif stabil |
| `07:00` | **`18,46`** | `19,67` | `34,89` | `26,82` | Lonjakan aktivitas pagi; Hybrid & XGBoost menekan galat SARIMA hampir separuh |
| `08:00` | **`16,25`** | `16,66` | `18,50` | `24,22` | Transisi menuju beban kerja siang |
| `12:00` | **`18,82`** | `21,77` | `22,20` | `24,13` | Beban tengah hari |
| `18:00` | **`19,30`** | `21,35` | `21,65` | `30,10` | Menjelang puncak beban sore |
| `19:00` | `21,97` | **`21,08`** | **`21,08`** | `31,66` | Titik puncak beban harian |
| `20:00` | **`20,39`** | `20,44` | `21,12` | `32,42` | Penurunan beban malam |

![Profil MAE Berdasarkan Jam dan Bulan](reports/figures/19_comparison_error_by_hour_month.png)

Pada pukul `07:00`, ketika aktivitas industri dan komersial melonjak secara tajam dengan pola berbeda antara hari kerja, akhir pekan, dan hari libur, SARIMA mengalami lonjakan galat terbesar (`34,89` MW) karena keterbatasan pemodelan univariat berperiode tunggal (`s=24`). Sebaliknya, model **Hybrid** dan **XGBoost** yang dibekali fitur `lag_168`, `is_weekend`, dan `is_holiday` mampu menjaga MAE tetap rendah di angka `19,67` MW dan `18,46` MW.

---

## 8. Kesimpulan dan Saran Pengembangan

### 8.1 Kesimpulan

1. **XGBoost Regressor** merupakan model paling unggul untuk peramalan beban listrik per jam pada dataset DAYTON, menurunkan RMSE sebesar `15,7%` dibandingkan baseline SARIMA (`25,46` MW vs `30,22` MW) dengan waktu pelatihan `11,5` kali lebih cepat dan waktu inferensi lebih dari `700` kali lebih cepat.
2. **Hybrid (SARIMA + Residu XGBoost)** terbukti efektif menyempurnakan prediksi SARIMA biasa (`RMSE` turun `8,26%` dari `30,60` MW ke `28,07` MW pada basis latih 2016) dan menekan galat pukul `07:00` dari `34,89` MW ke `19,67` MW.
3. **SARIMA(1,1,2)(1,1,1,24)** tetap menjadi *baseline* statistik yang sangat kompetitif untuk prediksi satu jam ke depan (`R² = 0,9932`), tetapi kurang adaptif terhadap siklus mingguan, hari libur, serta perubahan gradien cepat pada pukul `07:00`.
4. **LSTM (2-Layer, Lookback=48)** berhasil mencapai konvergensi yang sehat (`R² = 0,9925`, inferensi `< 1` detik), namun tanpa fitur lag tahunan atau hari libur eksplisit serta keterbatasan pelatihan pada CPU, akurasinya masih berada di bawah model berbasis fitur eksplisit.

### 8.2 Keterbatasan dan Saran Pengembangan

1. **Integrasi Variabel Eksogen Cuaca:** Beban listrik sangat sensitif terhadap suhu udara, kelembapan, dan indeks panas. Penambahan data cuaca historis wilayah Dayton, Ohio diproyeksikan mampu memangkas galat puncak musim panas secara signifikan.
2. **Pemodelan Hibrida (*Hybrid Forecasting*):** Menggabungkan SARIMA untuk menangkap komponen linier dan melatih XGBoost atau LSTM pada residual SARIMA.
3. **Eksplorasi Arsitektur Modern:** Pengujian arsitektur berbasis *Attention* seperti *Temporal Fusion Transformer* (TFT) atau *N-BEATS* dengan dukungan akselerasi GPU untuk horizon peramalan multi-jam (*multi-step horizon* 24 hingga 168 jam sekaligus).

---

## 9. Struktur Repositori dan Panduan Reproduksi

```text
├── .gitignore
├── CHECKLIST_PROYEK.txt               # Daftar periksa 9 fase pengerjaan proyek
├── README.md                          # Dokumentasi utama proyek
├── requirements.txt                   # Daftar pustaka Python yang diperlukan
├── data/
│   ├── raw/DAYTON_hourly.csv          # Dataset mentah PJM Dayton (read-only)
│   └── processed/                     # dayton_clean.parquet & dayton_features.parquet
├── src/                               # Modul Python reusable
│   ├── __init__.py
│   ├── preprocessing.py               # Pembersihan kronologis, DST, interpolasi, split
│   ├── features.py                    # Fitur lag, rolling, siklikal, US holidays
│   └── evaluation.py                  # MAE, RMSE, MAPE, sMAPE, R2, penyimpanan hasil
├── notebooks/                         # Notebook tereksekusi berurutan (01 s.d. 07)
│   ├── 01_eda_dayton_hourly.ipynb
│   ├── 02_preprocessing_and_features.ipynb
│   ├── 03_model_sarima_baseline.ipynb
│   ├── 04_model_xgboost.ipynb
│   ├── 05_model_lstm.ipynb
│   ├── 06_model_comparison.ipynb
│   └── 07_hybrid_sarima_residual_ml.ipynb
├── models/                            # xgboost_model.json, lstm_best.pt, lstm_scaler.pkl
└── reports/
    ├── figures/                       # 20 grafik resolusi 300 DPI
    └── metrics/                       # Hasil JSON, Parquet, dan comparison_summary.csv
```

### Cara Menjalankan Ulang Proyek

```powershell
# 1. Masuk ke direktori proyek dan aktifkan virtual environment (opsional)
cd "dayton-energy-forecasting"
python -m venv .venv
.venv\Scripts\activate

# 2. Instal seluruh dependensi
pip install -r requirements.txt

# 3. Jalankan notebook secara berurutan dari 01 hingga 06
jupyter notebook
```
