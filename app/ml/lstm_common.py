"""
Campus Digital Twin — Shared LSTM code
==========================================
Common dataset, model, and training-loop code used by both
train_lstm.py (single building) and train_all_buildings.py (all 8).
Keeping this in one place means a fix/tweak here applies everywhere.
"""

import os
import sqlite3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from app.config import DB_PATH, MODELS_DIR

LOOKBACK_STEPS = 30 * 24   # 30 days of hourly readings
HORIZON_STEPS = 24         # predict next 24 hours
RESAMPLE_RULE = "1h"

BATCH_SIZE = 64
LEARNING_RATE = 1e-3

torch.manual_seed(42)


def load_series(building_id, meter_type):
    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT timestamp, value FROM readings
        WHERE building_id = ? AND meter_type = ?
        ORDER BY timestamp
    """
    df = pd.read_sql(query, conn, params=(building_id, meter_type), parse_dates=["timestamp"])
    conn.close()
    df = df.set_index("timestamp").resample(RESAMPLE_RULE).mean().reset_index()
    return df


class WindowedDataset(Dataset):
    """Turns a 1D series into (past LOOKBACK_STEPS -> next HORIZON_STEPS) pairs."""

    def __init__(self, series, lookback=LOOKBACK_STEPS, horizon=HORIZON_STEPS):
        self.series = series
        self.lookback = lookback
        self.horizon = horizon
        self.valid_starts = len(series) - lookback - horizon

    def __len__(self):
        return max(0, self.valid_starts)

    def __getitem__(self, idx):
        x = self.series[idx: idx + self.lookback]
        y = self.series[idx + self.lookback: idx + self.lookback + self.horizon]
        return torch.tensor(x, dtype=torch.float32).unsqueeze(-1), torch.tensor(y, dtype=torch.float32)


class LSTMForecaster(nn.Module):
    def __init__(self, hidden_size=64, horizon=HORIZON_STEPS):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]
        return self.head(last_hidden)


def train_one_building(building_id, meter_type, epochs=10, verbose=True):
    """Trains, saves, and returns a summary dict for one building/meter combo."""
    if verbose:
        print(f"\n{'='*60}\n{building_id} — {meter_type}\n{'='*60}")

    df = load_series(building_id, meter_type)
    values = df["value"].values.astype(np.float32)

    if len(values) < LOOKBACK_STEPS + HORIZON_STEPS + 100:
        print(f"  Skipping {building_id}/{meter_type}: not enough data ({len(values)} readings)")
        return None

    mean, std = values.mean(), values.std()
    std = std if std > 1e-6 else 1.0
    values_norm = (values - mean) / std

    test_horizon_readings = 21 * 24  # last 3 weeks held out (hourly steps)
    train_series = values_norm[: -test_horizon_readings]
    test_series = values_norm[-(LOOKBACK_STEPS + test_horizon_readings):]

    train_ds = WindowedDataset(train_series)
    test_ds = WindowedDataset(test_series)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LSTMForecaster().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        avg_loss = total_loss / len(train_ds)

        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                test_loss += loss_fn(pred, y).item() * x.size(0)
        avg_test_loss = test_loss / len(test_ds)

        if verbose:
            print(f"  Epoch {epoch:2d}/{epochs} | train MSE: {avg_loss:.4f} | test MSE: {avg_test_loss:.4f}")

    os.makedirs("models", exist_ok=True)
    save_path = f"models/lstm_{building_id}_{meter_type}.pt"
    torch.save({
        "model_state": model.state_dict(),
        "mean": float(mean),
        "std": float(std),
        "lookback_steps": LOOKBACK_STEPS,
        "horizon_steps": HORIZON_STEPS,
    }, save_path)

    # Sample forecast MAE in original units, for a quick quality signal
    model.eval()
    x_last, y_last = test_ds[len(test_ds) - 1]
    with torch.no_grad():
        pred_norm = model(x_last.unsqueeze(0).to(device)).cpu().numpy().flatten()
    pred_actual_units = pred_norm * std + mean
    actual_actual_units = y_last.numpy() * std + mean
    mae = float(np.mean(np.abs(pred_actual_units - actual_actual_units)))

    if verbose:
        print(f"  Saved -> {save_path} | sample 24h forecast MAE: {mae:.2f}")

    return {
        "building_id": building_id,
        "meter_type": meter_type,
        "final_train_mse": avg_loss,
        "final_test_mse": avg_test_loss,
        "sample_mae": mae,
        "model_path": save_path,
    }
