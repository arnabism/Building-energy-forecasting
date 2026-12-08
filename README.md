# Building Energy Forecasting

Next-hour forecasting of household appliance energy use with gradient boosting, compared against simple baselines, on the public UCI *Appliances Energy Prediction* dataset.

## Problem

Given what is known at the end of hour *t* (past consumption, indoor temperature and humidity from 9 room sensors, outdoor weather and the calendar), predict the appliance energy used in hour *t+1* (Wh).

## Data

- **Source:** [UCI Machine Learning Repository: Appliances energy prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) (Candanedo, Feldheim and Deramaix, *Energy and Buildings*, 2017)
- About 4.5 months (January to May 2016) of 10-minute readings from a low-energy house in Belgium
- Aggregated here to **hourly** resolution: energy summed, sensor readings averaged
- The two random-noise columns (`rv1`, `rv2`) are dropped

Download `energydata_complete.csv` into `data/` before running (the file is not stored in this repo).

## Method

1. **Features (leakage-safe):** consumption in the current hour and lags of 1, 2, 3 hours, 1 day and 1 week; rolling means and standard deviations over 3, 6 and 24 hours; lighting energy; indoor and outdoor sensors; indoor-outdoor temperature difference; calendar features for the forecast hour (hour of day as sin/cos, day of week, weekend flag).
2. **Chronological split:** train (65%), validation (15%) and test (last 20%, 1 to 27 May 2016). Nothing is shuffled, so the model never sees the future.
3. **Models:**
   - *Persistence:* next hour equals this hour
   - *Seasonal naive:* next hour equals the same hour yesterday
   - *Ridge regression* on the full feature set
   - *LightGBM* with an L1 (MAE) objective on a log-transformed target, early stopping on the validation set, then refit on train and validation
4. **Metrics:** MAE, RMSE, MAPE, and MAE skill relative to persistence.

## Results (test set, 624 hours)

| Model | MAE (Wh) | RMSE (Wh) | MAPE (%) | MAE skill vs persistence |
|---|---|---|---|---|
| Persistence | 188.2 | 351.7 | 27.9 | 0% |
| Seasonal naive (24 h) | 247.2 | 452.0 | 38.7 | -31.4% |
| Ridge regression | 186.0 | 298.0 | 31.8 | +1.2% |
| **LightGBM** | **152.6** | 309.7 | **19.4** | **+18.9%** |

**What the results show**

- LightGBM cuts the typical error (MAE) by about 19% against persistence and has the lowest percentage error.
- Ridge has a slightly lower RMSE. LightGBM was trained to minimise absolute error, so it tracks the normal load well but under-predicts large, short consumption spikes, which RMSE penalises heavily.
- Same-hour-yesterday is worse than persistence: appliance use in this house is driven by irregular occupant activity more than by a fixed daily pattern.
- Spikes (cooking, washing) remain the main source of error. Occupancy or appliance-level signals would be the most useful next data source.

Running the script also writes three plots to `results/`: a one-week forecast against actual use, the LightGBM top-15 features, and error by hour of day.

## How to run

```bash
pip install -r requirements.txt
mkdir -p data
# download energydata_complete.csv from the UCI link above into data/
python src/forecast.py --data data/energydata_complete.csv --out results
```

## Possible extensions

- Multi-step forecasts (next 24 hours) with direct or recursive strategies
- Quantile regression for prediction intervals
- Rolling-origin (walk-forward) cross-validation
- A sequence model (LSTM or temporal CNN in PyTorch) as a comparison
- Hyperparameter tuning with Optuna

## Repository structure

```
src/forecast.py     full pipeline: load, features, split, models, metrics, plots
requirements.txt    Python dependencies
results/            metrics.csv, run_info.json and plots (created when you run)
```
