"""
Campus Digital Twin — Step 2b: LSTM Forecasting Model
=========================================================
Trains an LSTM that looks at the past N days of a building's
electricity usage and predicts the next 24 hours.

Starts with a single building (TT) as a proof of concept. Once this
works end-to-end, the same code can loop over all 8 buildings.

Run: python3 train_lstm.py
Output: models/lstm_TT_electricity.pt  (trained model weights)
        A plot comparing predicted vs actual usage on the test set
"""

import sqlite3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import os

DB_PATH = "data/campus_twin.db"
BUILDING = "TT"
METER = "electricity_kwh"

LOOKBACK_STEPS = 30 * 24        # 30 days of HOURLY readings = past context window
HORIZON_STEPS = 24              # predict next 24 hours (hourly steps)

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 1e-3

# The raw sensor data is 15-min resolution (good for the dashboard/anomaly
# detection later). For 24h-ahead forecasting we resample to HOURLY here —
# this is standard practice: it keeps the sequence length manageable for
# training while still giving plenty of resolution for a next-day forecast.
RESAMPLE_RULE = "1h"

torch.manual_seed(42)


# ---------------------------------------------------------------------
# 1. Load and prepare data
# ---------------------------------------------------------------------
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

    def __init__(self, series, lookback, horizon):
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


# ---------------------------------------------------------------------
# 2. Model definition
# ---------------------------------------------------------------------
class LSTMForecaster(nn.Module):
    def __init__(self, hidden_size=64, horizon=HORIZON_STEPS):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)      # h_n: (num_layers, batch, hidden)
        last_hidden = h_n[-1]           # take last layer's hidden state
        return self.head(last_hidden)   # (batch, horizon)


# ---------------------------------------------------------------------
# 3. Train / evaluate
# ---------------------------------------------------------------------
def main():
    print(f"Loading {BUILDING} {METER} data from {DB_PATH} ...")
    df = load_series(BUILDING, METER)
    values = df["value"].values.astype(np.float32)
    print(f"Series length: {len(values):,} hourly readings ({len(values) / 24:.0f} days)")

    # Normalize (important for LSTM training stability)
    mean, std = values.mean(), values.std()
    values_norm = (values - mean) / std

    # Train/test split: last ~3 weeks held out for testing
    test_horizon_readings = 21 * 24 * 4
    train_series = values_norm[: -test_horizon_readings]
    test_series = values_norm[-(LOOKBACK_STEPS + test_horizon_readings):]

    train_ds = WindowedDataset(train_series, LOOKBACK_STEPS, HORIZON_STEPS)
    test_ds = WindowedDataset(test_series, LOOKBACK_STEPS, HORIZON_STEPS)
    print(f"Train windows: {len(train_ds):,} | Test windows: {len(test_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LSTMForecaster().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    print(f"\nTraining on device: {device}")
    for epoch in range(1, EPOCHS + 1):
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

        # Quick test-set eval
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                test_loss += loss_fn(pred, y).item() * x.size(0)
        avg_test_loss = test_loss / len(test_ds)

        print(f"Epoch {epoch:2d}/{EPOCHS} | train MSE (norm): {avg_loss:.4f} | test MSE (norm): {avg_test_loss:.4f}")

    # Save model + normalization stats
    os.makedirs("models", exist_ok=True)
    save_path = f"models/lstm_{BUILDING}_{METER}.pt"
    torch.save({
        "model_state": model.state_dict(),
        "mean": float(mean),
        "std": float(std),
        "lookback_steps": LOOKBACK_STEPS,
        "horizon_steps": HORIZON_STEPS,
    }, save_path)
    print(f"\nModel saved to {save_path}")

    # ------------------------------------------------------------
    # Show one real forecast vs actual, in original kWh units
    # ------------------------------------------------------------
    model.eval()
    x_last, y_last = test_ds[len(test_ds) - 1]
    with torch.no_grad():
        pred_norm = model(x_last.unsqueeze(0).to(device)).cpu().numpy().flatten()
    pred_kwh = pred_norm * std + mean
    actual_kwh = y_last.numpy() * std + mean

    mae = np.mean(np.abs(pred_kwh - actual_kwh))
    print(f"\nSample 24h forecast for {BUILDING} — Mean Absolute Error: {mae:.2f} kWh")
    print("First 8 predicted steps (2 hours) vs actual:")
    for i in range(8):
        print(f"  step {i:2d}  predicted={pred_kwh[i]:.2f} kWh   actual={actual_kwh[i]:.2f} kWh")


if __name__ == "__main__":
    main()
