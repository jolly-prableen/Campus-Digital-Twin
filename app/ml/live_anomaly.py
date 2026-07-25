"""
Campus Digital Twin — Live Anomaly Detection
=================================================
Loads the XGBoost model trained by train_anomaly_detector.py and scores
live readings one at a time as they arrive from the Kafka stream.

CRITICAL CONSTRAINT: the feature engineering here MUST exactly match
train_anomaly_detector.py's engineer_features() function — same features,
same order, same computation — or the live scores will not match what
the model was actually trained on.

Training used pandas:
    rolling_mean_1h = value.rolling(4, min_periods=1).mean()
    rolling_std_1h  = value.rolling(4, min_periods=1).std().fillna(0)   # ddof=1 (sample std)
    z_score = (value - rolling_mean_1h) / rolling_std_1h.replace(0, 0.01)

Live version replicates this with a per-(building_id, meter_type) deque
of the last 4 readings — mathematically identical to a pandas rolling
window of size 4 with min_periods=1.
"""

import os
import pickle
from collections import deque, defaultdict

import numpy as np
import xgboost as xgb

MODEL_PATH = "models/anomaly_detector.json"
ENCODERS_PATH = "models/anomaly_encoders.pkl"

ANOMALY_THRESHOLD = 0.5  # predicted probability above this = flagged as anomaly


class LiveAnomalyDetector:
    def __init__(self, model_path=MODEL_PATH, encoders_path=ENCODERS_PATH):
        if not os.path.exists(model_path) or not os.path.exists(encoders_path):
            raise FileNotFoundError(
                "Anomaly model/encoders not found. Run train_anomaly_detector.py first."
            )

        # Load as a raw Booster (not the sklearn XGBClassifier wrapper) — the
        # sklearn wrapper's load_model() does not reliably restore all the
        # state needed for predict_proba(), so we predict directly against
        # the booster instead, which is the robust way to reload a saved model.
        self.booster = xgb.Booster()
        self.booster.load_model(model_path)

        with open(encoders_path, "rb") as f:
            encoders = pickle.load(f)
        self.building_encoder = encoders["building_encoder"]
        self.meter_encoder = encoders["meter_encoder"]
        self.feature_cols = encoders["feature_cols"]

        # One rolling window per (building_id, meter_type) pair, matching
        # the training groupby("building_id", "meter_type") behaviour.
        self.windows = defaultdict(lambda: deque(maxlen=4))

        # Recent flagged anomalies, kept in memory for quick API access
        self.recent_anomalies = deque(maxlen=200)

    def _encode_building(self, building_id):
        try:
            return int(self.building_encoder.transform([building_id])[0])
        except ValueError:
            # Unseen building label — fall back to 0 rather than crashing
            # the live stream on a bad/unexpected value.
            return 0

    def _encode_meter(self, meter_type):
        try:
            return int(self.meter_encoder.transform([meter_type])[0])
        except ValueError:
            return 0

    def _rolling_stats(self, key, value):
        """Update the rolling window for this building/meter and return
        (rolling_mean_1h, rolling_std_1h), matching pandas rolling(4, min_periods=1)."""
        window = self.windows[key]
        window.append(value)

        rolling_mean = float(np.mean(window))
        if len(window) >= 2:
            rolling_std = float(np.std(window, ddof=1))  # sample std, matches pandas default
        else:
            rolling_std = 0.0  # pandas: std of a single value is NaN -> fillna(0)

        return rolling_mean, rolling_std

    def score(self, reading):
        """
        reading: dict with keys timestamp (datetime), building_id, meter_type,
                 value, temperature_c

        Returns: dict with is_anomaly (bool), confidence (float 0-1), and the
                 original reading fields, ready to broadcast/store.
        """
        timestamp = reading["timestamp"]
        building_id = reading["building_id"]
        meter_type = reading["meter_type"]
        value = float(reading["value"])
        temperature_c = float(reading.get("temperature_c", 0.0))

        hour = timestamp.hour
        day_of_week = timestamp.weekday()
        is_weekend = int(day_of_week >= 5)

        key = (building_id, meter_type)
        rolling_mean_1h, rolling_std_1h = self._rolling_stats(key, value)

        safe_std = rolling_std_1h if rolling_std_1h != 0 else 0.01
        z_score = (value - rolling_mean_1h) / safe_std

        building_encoded = self._encode_building(building_id)
        meter_encoded = self._encode_meter(meter_type)

        # MUST be in exactly the same order as feature_cols from training
        feature_row = {
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "building_encoded": building_encoded,
            "meter_encoded": meter_encoded,
            "value": value,
            "temperature_c": temperature_c,
            "rolling_mean_1h": rolling_mean_1h,
            "rolling_std_1h": rolling_std_1h,
            "z_score": z_score,
        }
        ordered_values = [[feature_row[col] for col in self.feature_cols]]

        dmatrix = xgb.DMatrix(np.array(ordered_values, dtype=np.float32), feature_names=self.feature_cols)
        confidence = float(self.booster.predict(dmatrix)[0])  # P(anomaly), binary:logistic output
        is_anomaly = confidence >= ANOMALY_THRESHOLD

        result = {
            "timestamp": timestamp.isoformat() if hasattr(timestamp, "isoformat") else str(timestamp),
            "building_id": building_id,
            "meter_type": meter_type,
            "value": value,
            "temperature_c": temperature_c,
            "is_anomaly": is_anomaly,
            "confidence": round(confidence, 4),
            "rolling_mean_1h": round(rolling_mean_1h, 3),
            "rolling_std_1h": round(rolling_std_1h, 3),
        }

        if is_anomaly:
            self.recent_anomalies.appendleft(result)

        return result

    def get_recent_anomalies(self, limit=20):
        return list(self.recent_anomalies)[:limit]


# ---------------------------------------------------------------------
# Quick manual test: replay a few real rows from the DB through the
# detector to sanity-check it loads and scores without crashing.
# ---------------------------------------------------------------------
if __name__ == "__main__":
    import sqlite3
    import pandas as pd

    detector = LiveAnomalyDetector()
    conn = sqlite3.connect("data/campus_twin.db")

    # Find a building/meter pair that has at least one known anomaly
    sample = pd.read_sql(
        "SELECT building_id, meter_type FROM readings WHERE is_anomaly = 1 LIMIT 1", conn
    ).iloc[0]
    building_id, meter_type = sample["building_id"], sample["meter_type"]

    # Pull the FULL time-ordered series for that building/meter, so the
    # rolling window builds up correctly before we reach the anomaly —
    # this mirrors exactly how the live stream will actually behave.
    df = pd.read_sql(
        "SELECT * FROM readings WHERE building_id = ? AND meter_type = ? ORDER BY timestamp",
        conn, params=(building_id, meter_type), parse_dates=["timestamp"],
    )
    conn.close()

    print(f"Replaying {len(df):,} readings for {building_id}/{meter_type} through the live detector...")
    caught = 0
    total_known = int(df["is_anomaly"].sum())

    for _, row in df.iterrows():
        result = detector.score(row.to_dict())
        if row["is_anomaly"] == 1:
            status = "CAUGHT" if result["is_anomaly"] else "MISSED"
            if result["is_anomaly"]:
                caught += 1
            print(f"  [{status}] {result['timestamp']}  value={result['value']:.2f}  "
                  f"confidence={result['confidence']:.3f}")

    print(f"\nCaught {caught} / {total_known} known anomalies for this building/meter "
          f"(using true streaming rolling context, no lookahead).")
