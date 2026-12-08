"""
Hourly building-energy forecasting on the UCI "Appliances energy prediction" dataset.

Task: predict next hour's appliance energy use (Wh) from information available
at the end of the current hour (past consumption, indoor sensors, weather, calendar).

Pipeline
  1. Load 10-minute data, aggregate to hourly (energy summed, sensors averaged)
  2. Build leakage-safe features (everything known at time t to predict t+1)
  3. Chronological train / validation / test split (no shuffling)
  4. Compare baselines (persistence, seasonal-naive, ridge regression)
     against gradient boosting (LightGBM)
  5. Report MAE, RMSE, MAPE and skill vs persistence; save plots and results

Usage
  python src/forecast.py --data data/energydata_complete.csv --out results
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/"
    "energydata_complete.csv"
)
TARGET = "Appliances"
SEED = 42


# ---------------------------------------------------------------- data ----
def load_hourly(path: str) -> pd.DataFrame:
    """Read the 10-minute file and aggregate to hourly resolution."""
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    # rv1 / rv2 are random noise columns added by the dataset authors: drop them.
    df = df.drop(columns=["rv1", "rv2"])
    energy_cols = [TARGET, "lights"]  # Wh per 10 min -> sum gives Wh per hour
    sensor_cols = [c for c in df.columns if c not in energy_cols]
    hourly = pd.concat(
        [
            df[energy_cols].resample("h").sum(min_count=6),
            df[sensor_cols].resample("h").mean(),
        ],
        axis=1,
    )
    return hourly.dropna()


def make_features(h: pd.DataFrame) -> pd.DataFrame:
    """Features at hour t, target = energy in hour t+1."""
    X = pd.DataFrame(index=h.index)
    y = h[TARGET]

    # Autoregressive features (consumption already observed at time t)
    for lag in [0, 1, 2, 3, 23, 167]:  # lag 0 = current hour, 23 -> same hour yesterday for t+1
        X[f"energy_lag{lag}"] = y.shift(lag)
    for w in [3, 6, 24]:
        X[f"energy_roll_mean{w}"] = y.rolling(w).mean()
        X[f"energy_roll_std{w}"] = y.rolling(w).std()
    X["lights_lag0"] = h["lights"]

    # Indoor / outdoor conditions observed during hour t
    for c in h.columns:
        if c.startswith(("T", "RH_")) or c in [
            "Press_mm_hg", "Windspeed", "Visibility", "Tdewpoint"
        ]:
            X[c] = h[c]
    X["T_in_mean"] = h[[f"T{i}" for i in range(1, 10) if i != 6]].mean(axis=1)
    X["T_in_minus_out"] = X["T_in_mean"] - h["T_out"]

    # Calendar features for the hour being forecast (t+1) - known in advance
    t1 = h.index + pd.Timedelta(hours=1)
    X["hour"] = t1.hour
    X["dayofweek"] = t1.dayofweek
    X["is_weekend"] = (t1.dayofweek >= 5).astype(int)
    X["hour_sin"] = np.sin(2 * np.pi * t1.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * t1.hour / 24)

    X["target"] = y.shift(-1)  # next hour's energy
    return X.dropna()


def chrono_split(df: pd.DataFrame, val_frac=0.15, test_frac=0.20):
    n = len(df)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    train = df.iloc[: n - n_test - n_val]
    val = df.iloc[n - n_test - n_val : n - n_test]
    test = df.iloc[n - n_test :]
    return train, val, test


# ------------------------------------------------------------- metrics ----
def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
    }


# ---------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/energydata_complete.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not Path(args.data).exists():
        raise SystemExit(f"Data not found at {args.data}. Download it from:\n{DATA_URL}")

    hourly = load_hourly(args.data)
    data = make_features(hourly)
    train, val, test = chrono_split(data)
    feats = [c for c in data.columns if c != "target"]
    print(f"Hourly rows: {len(hourly)} | modelling rows: {len(data)}")
    print(f"Train {train.index[0]} -> {train.index[-1]} ({len(train)})")
    print(f"Val   {val.index[0]} -> {val.index[-1]} ({len(val)})")
    print(f"Test  {test.index[0]} -> {test.index[-1]} ({len(test)})")

    preds = {}
    # Baseline 1: persistence - next hour equals this hour
    preds["Persistence"] = test["energy_lag0"].values
    # Baseline 2: seasonal naive - next hour equals same hour yesterday
    preds["Seasonal naive (24 h)"] = test["energy_lag23"].values
    # Baseline 3: ridge regression on the same features
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    trval = pd.concat([train, val])
    ridge.fit(trval[feats], trval["target"])
    preds["Ridge regression"] = ridge.predict(test[feats])

    # Gradient boosting: LightGBM on log1p target (consumption is right-skewed)
    params = dict(
        objective="regression_l1",  # MAE objective: robust to consumption spikes
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_estimators=3000,
        random_state=SEED,
        verbose=-1,
    )
    gbm = lgb.LGBMRegressor(**params)
    gbm.fit(
        train[feats], np.log1p(train["target"]),
        eval_set=[(val[feats], np.log1p(val["target"]))],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    best_iter = gbm.best_iteration_
    # Refit on train+val with the number of trees chosen by early stopping
    final = lgb.LGBMRegressor(**{**params, "n_estimators": best_iter})
    final.fit(trval[feats], np.log1p(trval["target"]))
    preds["LightGBM"] = np.expm1(final.predict(test[feats]))

    # ---- evaluate
    rows = []
    persist_mae = metrics(test["target"], preds["Persistence"])["MAE"]
    for name, p in preds.items():
        m = metrics(test["target"], p)
        m["Skill_vs_persistence_%"] = (1 - m["MAE"] / persist_mae) * 100
        rows.append({"Model": name, **m})
    res = pd.DataFrame(rows).set_index("Model").round(2)
    print("\nTest-set results (next-hour energy, Wh):")
    print(res.to_string())
    res.to_csv(out / "metrics.csv")
    (out / "run_info.json").write_text(json.dumps(
        {"lightgbm_best_iteration": int(best_iter),
         "n_train": len(train), "n_val": len(val), "n_test": len(test),
         "test_start": str(test.index[0]), "test_end": str(test.index[-1])},
        indent=2))

    # ---- plots
    t_idx = test.index + pd.Timedelta(hours=1)  # timestamp of the forecast hour
    week = slice(0, 24 * 7)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t_idx[week], test["target"].values[week], color="black", lw=1.4, label="Actual")
    ax.plot(t_idx[week], preds["LightGBM"][week], color="#1f77b4", lw=1.2, label="LightGBM")
    ax.plot(t_idx[week], preds["Persistence"][week], color="#999999", lw=1, ls="--", label="Persistence")
    ax.set_ylabel("Appliance energy (Wh per hour)")
    ax.set_title("Next-hour forecast, first week of the test period")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "forecast_week.png", dpi=150)
    plt.close(fig)

    imp = pd.Series(final.booster_.feature_importance("gain"), index=feats)
    imp = (imp / imp.sum()).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color="#1f77b4")
    ax.set_xlabel("Share of total gain")
    ax.set_title("LightGBM: top 15 features")
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=150)
    plt.close(fig)

    err = pd.DataFrame({"hour": t_idx.hour,
                        "abs_err": np.abs(preds["LightGBM"] - test["target"].values)})
    by_hour = err.groupby("hour")["abs_err"].mean()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(by_hour.index, by_hour.values, color="#1f77b4")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("MAE (Wh)")
    ax.set_title("LightGBM error by hour of day (test set)")
    fig.tight_layout()
    fig.savefig(out / "error_by_hour.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved metrics and plots to {out}/")


if __name__ == "__main__":
    main()
