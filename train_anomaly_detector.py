"""
Campus Digital Twin — Step 6: Anomaly Detection (XGBoost)
==============================================================
This is the report's 2nd AI model: "detects anomalies like a building
using 3x normal power at midnight."

Approach: ONE model trained across ALL buildings and BOTH meters
(electricity + water), using building/meter/time as features. This
mirrors how a real campus system would work — one deployed detector
watching every sensor, not 16 separate ones.

Ground truth: generate_data.py now labels which readings it injected
as anomalies (is_anomaly column), so this is a genuinely supervised
classifier, not just a heuristic threshold.

Features engineered per reading:
  - hour, day_of_week, is_weekend
  - building_id, meter_type (encoded)
  - value, temperature_c
  - rolling_mean_1h, rolling_std_1h (last 4 readings, 15-min data)
  - z_score = how many std-devs this reading is from its recent rolling mean

Run: python3 train_anomaly_detector.py
Output: models/anomaly_detector.json (XGBoost model)
        models/anomaly_encoders.pkl (label encoders for building/meter)
"""

import sqlite3
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
import pickle
import os

DB_PATH = "data/campus_twin.db"


def load_all_readings():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM readings ORDER BY building_id, meter_type, timestamp", conn, parse_dates=["timestamp"])
    conn.close()
    return df


def engineer_features(df):
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Rolling stats computed WITHIN each building+meter group, in time order
    # (1 hour = 4 readings at 15-min resolution)
    grouped = df.groupby(["building_id", "meter_type"])["value"]
    df["rolling_mean_1h"] = grouped.transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["rolling_std_1h"] = grouped.transform(lambda s: s.rolling(4, min_periods=1).std().fillna(0))

    # z-score: how many std-devs this reading is from its own recent trend
    safe_std = df["rolling_std_1h"].replace(0, 0.01)
    df["z_score"] = (df["value"] - df["rolling_mean_1h"]) / safe_std

    return df


def main():
    print("Loading all readings from database...")
    df = load_all_readings()
    print(f"Loaded {len(df):,} rows. Total labeled anomalies: {df['is_anomaly'].sum()}")

    print("Engineering features...")
    df = engineer_features(df)

    building_encoder = LabelEncoder()
    meter_encoder = LabelEncoder()
    df["building_encoded"] = building_encoder.fit_transform(df["building_id"])
    df["meter_encoded"] = meter_encoder.fit_transform(df["meter_type"])

    feature_cols = [
        "hour", "day_of_week", "is_weekend",
        "building_encoded", "meter_encoded",
        "value", "temperature_c",
        "rolling_mean_1h", "rolling_std_1h", "z_score",
    ]
    X = df[feature_cols]
    y = df["is_anomaly"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train):,} rows ({y_train.sum()} anomalies) | Test: {len(X_test):,} rows ({y_test.sum()} anomalies)")

    # Anomalies are rare -> tell XGBoost to weight the positive class higher
    scale_pos_weight = (len(y_train) - y_train.sum()) / max(1, y_train.sum())

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )

    print("\nTraining XGBoost classifier...")
    model.fit(X_train, y_train)

    print("\nEvaluating on held-out test set...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["normal", "anomaly"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    print("\nTop feature importances:")
    importances = sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1])
    for name, score in importances:
        print(f"  {name:20s} {score:.3f}")

    os.makedirs("models", exist_ok=True)
    model.save_model("models/anomaly_detector.json")
    with open("models/anomaly_encoders.pkl", "wb") as f:
        pickle.dump({"building_encoder": building_encoder, "meter_encoder": meter_encoder,
                     "feature_cols": feature_cols}, f)

    print("\nSaved model -> models/anomaly_detector.json")
    print("Saved encoders -> models/anomaly_encoders.pkl")


if __name__ == "__main__":
    main()
