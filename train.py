"""Climate Risk and Health Prediction (Zindi).

Trains a 50/50 blend of XGBoost and LightGBM with 5-fold cross-validation
and writes a submission file.

Usage: python train.py
Expects Train.csv, Test.csv and climate_features.csv in the data/ folder.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

DATA_DIR = Path("data")
OUTPUT_FILE = Path("submission.csv")
TARGET = "is_climate_sensitive"
SEED = 5
N_SPLITS = 5

XGB_PARAMS = {
    "max_depth": 3,
    "learning_rate": 0.02499460595851513,
    "n_estimators": 221,
    "subsample": 0.8624438331321966,
    "colsample_bytree": 0.7379241372011061,
    "min_child_weight": 6,
    "gamma": 0.841018644639914,
    "reg_alpha": 0.4500242479531734,
    "reg_lambda": 2.7849214443631407,
    "random_state": SEED,
}

LGBM_PARAMS = {
    "num_leaves": 123,
    "max_depth": 4,
    "learning_rate": 0.015434142098350132,
    "n_estimators": 110,
    "colsample_bytree": 0.6463110629599684,
    "min_child_samples": 17,
    "reg_alpha": 2.8192804498759108,
    "reg_lambda": 3.138130792668506,
    "random_state": SEED,
    "verbose": -1,
}

FEATURES = [
    "age", "avg_temperature", "max_temperature", "min_temperature",
    "precipitation", "latitude", "longitude",
    "death_year", "death_month", "death_day",
    "zone_Peri_urban", "zone_Rural", "gender_Female", "gender_Male",
    "elevation", "max_daily_rain_30d", "ndvi_30d", "ndvi_90d",
    "rain_days_30d", "rain_sum_30d", "rain_sum_7d", "rain_sum_90d",
    "slope", "tavg_30d", "tavg_7d", "tavg_90d",
    "temp_range_mean_30d", "tmax_30d", "tmin_30d",
    "age_temp_interaction", "age_tavg30_interaction",
    "long_tavg30_interaction", "year_ndvi90_interaction", "month_cos",
]


def load_data():
    train = pd.read_csv(DATA_DIR / "Train.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")
    climate = pd.read_csv(DATA_DIR / "climate_features.csv")
    climate = climate.drop(columns=["deathdate"])
    train = train.merge(climate, on="ID", how="left")
    test = test.merge(climate, on="ID", how="left")
    return train, test


def build_features(df):
    df = df.copy()
    date = pd.to_datetime(df["deathdate"], format="%Y-%m-%d")
    df["death_year"] = date.dt.year
    df["death_month"] = date.dt.month
    df["death_day"] = date.dt.day

    for column, values in {"zone": ["Peri_urban", "Rural"],
                           "gender": ["Female", "Male"]}.items():
        for value in values:
            df[f"{column}_{value}"] = (df[column] == value).astype(int)

    df["age_temp_interaction"] = df["age"] * df["avg_temperature"]
    df["age_tavg30_interaction"] = df["age"] * df["tavg_30d"]
    df["long_tavg30_interaction"] = df["longitude"] * df["tavg_30d"]
    df["year_ndvi90_interaction"] = df["death_year"] * df["ndvi_90d"]
    df["month_cos"] = np.cos(2 * np.pi * df["death_month"] / 12)
    return df[FEATURES]


def train_and_predict(X, y, X_test):
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    test_prob = np.zeros(len(X_test))

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        xgb = XGBClassifier(**XGB_PARAMS, early_stopping_rounds=25)
        xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        lgbm = LGBMClassifier(**LGBM_PARAMS)
        lgbm.fit(X_train, y_train)

        oof[val_idx] = 0.5 * (xgb.predict_proba(X_val)[:, 1]
                              + lgbm.predict_proba(X_val)[:, 1])
        test_prob += 0.5 * (xgb.predict_proba(X_test)[:, 1]
                            + lgbm.predict_proba(X_test)[:, 1]) / N_SPLITS
        print(f"Fold {fold} done")

    return oof, test_prob


def main():
    train, test = load_data()
    X, X_test = build_features(train), build_features(test)
    y = train[TARGET]

    oof, test_prob = train_and_predict(X, y, X_test)

    f1 = f1_score(y, (oof >= 0.5).astype(int))
    auc = roc_auc_score(y, oof)
    print(f"F1: {f1:.4f}  ROC-AUC: {auc:.4f}  Score: {0.6 * f1 + 0.4 * auc:.4f}")

    pd.DataFrame({
        "ID": test["ID"],
        "TargetF1": (test_prob >= 0.5).astype(int),
        "TargetRAUC": test_prob,
    }).to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
