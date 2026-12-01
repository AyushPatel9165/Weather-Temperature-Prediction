# Next-Day Temperature Prediction

This project uses historical weather data to predict the next day's mean temperature (°C) with three deep learning models (**MLP**, **1D CNN**, and **LSTM**) and compares them against a **Persistence** baseline (`tomorrow = today`).

## Problem Statement

Given the past 7 days of daily weather data (mean/min/max temperature, humidity, pressure, dew point, wind speed, and cyclical day-of-year features), predict the next day's mean temperature on an unseen chronological test split.

## Dataset

- **File:** `testset.csv` (100,990 hourly rows in total; the last `50,000` hourly rows are used)
- **Daily Resampled Data:** `4,913` days (`2003-11-12` to `2017-04-24`)
- **Chronological Split:**
  - Train: `3,439` days (`3,432` 7-day windows)
  - Validation: `737` days (`730` 7-day windows)
  - Test: `737` days (`730` 7-day windows)
- **Input Features (9):** `temperature`, `temp_min`, `temp_max`, `humidity`, `pressure`, `dew_point`, `wind_speed`, `day_sin`, `day_cos`

## Preprocessing

1. **Outlier Filtering:** Out-of-range sensor values (`_tempm` outside `[0, 50]`, `_hum` outside `[0, 100]`, `_pressurem` outside `[950, 1050]`, `_dewptm` outside `[-5, 40]`, `_wspdm` outside `[0, 100]`) are set to `NaN`.
2. **Daily Aggregation:** Hourly rows are resampled to daily mean, along with daily min and max temperature.
3. **Chronological Split & Interpolation:** The daily series is split (70% / 15% / 15%) before linear interpolation (`limit_direction="both"` inside each split) so future splits never leak into earlier ones.
4. **Target Formulation (Delta Target):** Models predict the daily temperature change (`temp[t+1] - temp[t]`), scaled with a `MinMaxScaler` fit on the training split only. At prediction time, the predicted change is added back to today's temperature so all metrics are evaluated in °C.
5. **Scaling & Windows:** `feature_scaler` (`MinMaxScaler`) is fit only on the training split, and 7-day lookback sequences `(7, 9)` are built separately within each split.

## Models & Training Setup

All models use the same 7-day window, chronological split, 5 random seeds (`[42, 7, 123, 256, 999]`), `MSE` loss, `EPOCHS=45`, `BATCH_SIZE=32`, `EarlyStopping(monitor="val_loss", restore_best_weights=True)`, and `ReduceLROnPlateau`:

- **MLP:** `Flatten` -> `Dense(64, relu)` -> `Dropout(0.2)` -> `Dense(32, relu)` -> `Dropout(0.2)` -> `Dense(1)` (`Adam`)
- **1D CNN:** `Conv1D(32, k=3, relu)` -> `Conv1D(32, k=3, relu)` -> `MaxPooling1D(2)` -> `Dropout(0.2)` -> `Flatten` -> `Dense(32, relu)` -> `Dense(1)` (`Adam`)
- **LSTM:** `LSTM(64)` -> `Dropout(0.2)` -> `Dense(1)` (`Adam(clipnorm=1.0)`, chosen over a 2-layer LSTM based on validation loss)

## Test Set Results (5-Seed Mean ± Std)

### Delta-Target Results (`temp[t+1] - temp[t]` -> Reconstructed °C)

| Model | MAE (°C) | RMSE (°C) | R² | Beats Baseline (RMSE)? |
|---|---:|---:|---:|---:|
| **LSTM** | 1.1542 ± 0.0041 | **1.5286 ± 0.0073** | **0.9513 ± 0.0005** | **Yes** |
| **1D CNN** | 1.1607 ± 0.0281 | 1.5350 ± 0.0214 | 0.9509 ± 0.0014 | **Yes** |
| **MLP** | **1.1521 ± 0.0121** | 1.5391 ± 0.0128 | 0.9506 ± 0.0008 | **Yes** |
| **Persistence (Baseline)** | 1.2093 | 1.6260 | 0.9449 | - |

### Direct-Target Results (Previous Reference)

| Model | MAE (°C) | RMSE (°C) | R² | Beats Baseline (RMSE)? |
|---|---:|---:|---:|---:|
| **Persistence (Baseline)** | **1.2093** | **1.6260** | **0.9449** | - |
| **LSTM** | 1.4116 ± 0.0301 | 1.7553 ± 0.0312 | 0.9358 ± 0.0023 | No |
| **1D CNN** | 1.7377 ± 0.1784 | 2.1277 ± 0.1924 | 0.9049 ± 0.0176 | No |
| **MLP** | 1.9448 ± 0.0696 | 2.3153 ± 0.0723 | 0.8882 ± 0.0068 | No |

### Summary
- **Model Comparison:** On the delta target, **LSTM**, **1D CNN**, and **MLP** perform very similarly (within ~1 standard deviation across the 5 seeds), with LSTM slightly ahead on mean RMSE (`1.5286 °C`) and MLP slightly ahead on mean MAE (`1.1521 °C`).
- **Why All Three Beat the Baseline:** Predicting the day-to-day temperature change instead of raw temperature starts each prediction from today's temperature, so the models only need to learn the daily residual from weather and seasonal features rather than re-learning the baseline temperature level. (When predicting raw temperature directly, none of the three models beat persistence.)

## How to Run

1. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Keep `testset.csv` in the same folder as the notebook.
3. Run `weather_prediction.ipynb` from top to bottom in Jupyter.

## Project Structure

```text
.
├── models/
│   ├── cnn_best.keras
│   ├── lstm_best.keras
│   └── mlp_best.keras
├── README.md
├── requirements.txt
├── testset.csv
└── weather_prediction.ipynb
```
