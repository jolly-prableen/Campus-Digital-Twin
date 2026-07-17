"""
Campus Digital Twin — Live Anomaly Detection
=============================================
Scores incoming sensor readings in real-time using the pre-trained
XGBoost classifier. Maintains a rolling window per (building, meter)
pair to compute the same 10 features used during training.

Usage:
    detector = LiveAnomalyDetector()
    result = detector.score({
        "timestamp": "2026-03-15T14:30:00",
        "building_id": "TT",
        "meter_type": "electricity_kwh",
        "value": 12.34,
        "temperature_c": 28.5,
        "is_anomaly": 0,
    })
    # result = {"building_id": "TT", ..., "is_anomaly": True, "confidence": 0.97}
"""

import os
import pickle
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb

MODEL_PATH = "models/anomaly_detector.json"
ENCODERS_PATH = "models/anomaly_encoders.pkl"

# 15-min resolution → 4 readings per hour
ROLLING_WINDOW_SIZE = 4

# Feature columns in the EXACT SAME ORDER used during training
FEATURE_COLS = [
    "hour", "day_of_week", "is_weekend",
    "building_encoded", "meter_encoded",
    "value", "temperature_c",
    "rolling_mean_1h", "rolling_std_1h", "z_score",
]


class LiveAnomalyDetector:
    """Scores one reading at a time using the trained XGBoost model,
    maintaining rolling statistics per (building_id, meter_type) pair."""

    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained anomaly model not found at {MODEL_PATH}. "
                "Run train_anomaly_detector.py first."
            )
        if not os.path.exists(ENCODERS_PATH):
            raise FileNotFoundError(
                f"Label encoders not found at {ENCODERS_PATH}. "
                "Run train_anomaly_detector.py first."
            )

        self.model = xgb.XGBClassifier()
        self.model.load_model(MODEL_PATH)

        with open(ENCODERS_PATH, "rb") as f:
            encoders_data = pickle.load(f)
        self.building_encoder = encoders_data["building_encoder"]
        self.meter_encoder = encoders_data["meter_encoder"]

        # Rolling buffer per (building_id, meter_type)
        self.buffers: dict[tuple, deque] = {}

    def _get_buffer(self, building_id: str, meter_type: str) -> deque:
        key = (building_id, meter_type)
        if key not in self.buffers:
            self.buffers[key] = deque(maxlen=ROLLING_WINDOW_SIZE)
        return self.buffers[key]

    def score(self, reading: dict) -> dict:
        """Score a single reading dict and return result with anomaly flag + confidence."""
        ts = pd.to_datetime(reading["timestamp"])
        building_id = reading["building_id"]
        meter_type = reading["meter_type"]
        value = float(reading["value"])
        temperature_c = float(reading["temperature_c"])

        # Temporal features
        hour = ts.hour
        day_of_week = ts.dayofweek
        is_weekend = int(day_of_week >= 5)

        # Encode building_id and meter_type
        try:
            building_encoded = int(self.building_encoder.transform([building_id])[0])
        except ValueError:
            building_encoded = -1
        try:
            meter_encoded = int(self.meter_encoder.transform([meter_type])[0])
        except ValueError:
            meter_encoded = -1

        # Rolling stats from the buffer
        buffer = self._get_buffer(building_id, meter_type)
        buffer.append(value)
        rolling_mean = float(np.mean(buffer))
        rolling_std = float(np.std(buffer)) if len(buffer) > 1 else 0.0
        safe_std = rolling_std if rolling_std > 0 else 0.01
        z_score = (value - rolling_mean) / safe_std

        # Build feature vector in training order
        features = np.array([[
            hour, day_of_week, is_weekend,
            building_encoded, meter_encoded,
            value, temperature_c,
            rolling_mean, rolling_std, z_score,
        ]], dtype=np.float32)

        # Predict
        proba = self.model.predict_proba(features)[0]
        confidence = float(proba[1])
        is_anomaly = confidence >= 0.5

        return {
            "timestamp": str(ts),
            "building_id": building_id,
            "meter_type": meter_type,
            "value": value,
            "temperature_c": temperature_c,
            "is_anomaly": is_anomaly,
            "confidence": round(confidence, 4),
        }
