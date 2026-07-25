"""
Campus Digital Twin — GNN Training Pipeline
===========================================
Trains the multi-task GAT model using historical building data.
Generates training samples from the SQLite database by:

  1. Cascade: pairs of buildings where usage in one precedes change in another
  2. Load Optimization: total campus load vs per-building fractions
  3. Anomaly Propagation: known anomalies + inter-building patterns

Usage:
    python train_gnn.py                    # all tasks, 200 epochs
    python train_gnn.py --epochs 500
    python train_gnn.py --task cascade     # train one head only
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam

from app.ml.gnn_model import (
    CampusGNN, build_campus_graph, BUILDINGS, BUILDING_TO_IDX,
    cascade_loss, load_optimization_loss, anomaly_propagation_loss,
)
from app.ml.lstm_common import load_series

MODELS_DIR = "models"
DB_PATH = "data/campus_twin.db"

# Training hyperparameters
HIDDEN_DIM = 64
N_HEADS = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5


def _build_cascade_targets(graph, hours_ahead=2):
    """Generate pairwise cascade influence targets from historical data.

    For each pair (i,j) of connected buildings, compute how much
    building i's electricity change at time t predicts building j's
    change at time t+hours_ahead. Normalized to [0, 1].

    Returns: Tensor [N, N]
    """
    n = len(BUILDINGS)
    cascade_matrix = torch.zeros(n, n)

    for bid in BUILDINGS:
        df = load_series(bid, "electricity_kwh")
        if df.empty or len(df) < hours_ahead + 10:
            continue
        vals = df["value"].values.astype(np.float32)
        # Hour-over-hour change rate
        changes = np.diff(vals) / (np.abs(vals[:-1]) + 1e-6)
        # Store for this building
        if not hasattr(_build_cascade_targets, "_cache"):
            _build_cascade_targets._cache = {}
        _build_cascade_targets._cache[bid] = changes

    cache = getattr(_build_cascade_targets, "_cache", {})
    if not cache:
        return cascade_matrix

    # For connected pairs, compute cross-correlation at lag=hours_ahead
    for b_a, b_b, dist, shared in graph.get("raw_edges", []):
        if b_a not in cache or b_b not in cache:
            continue
        ca = cache[b_a]
        cb = cache[b_b]
        min_len = min(len(ca), len(cb))
        ca, cb = ca[:min_len], cb[:min_len]

        # Cross-correlation: how much does a change in A predict a change in B?
        if min_len < hours_ahead + 10:
            continue
        corr = np.corrcoef(ca[:-hours_ahead], cb[hours_ahead:])[0, 1]
        # Normalize to [0, 1] and boost for shared infrastructure
        influence = (corr + 1.0) / 2.0
        if shared:
            influence = min(influence * 1.3, 1.0)

        i, j = BUILDING_TO_IDX[b_a], BUILDING_TO_IDX[b_b]
        cascade_matrix[i, j] = influence
        cascade_matrix[j, i] = influence * 0.8  # reverse direction slightly weaker

    # Diagonal: self-influence = 1
    for i in range(n):
        cascade_matrix[i, i] = 1.0

    _build_cascade_targets._cache = {}
    return cascade_matrix


def _build_anomaly_targets():
    """Generate per-building anomaly labels from the detected_anomalies table."""
    import sqlite3
    n = len(BUILDINGS)
    anomaly_scores = torch.zeros(n)

    if not os.path.exists(DB_PATH):
        return anomaly_scores

    conn = sqlite3.connect(DB_PATH)
    try:
        # Count recent anomalies per building (last 7 days)
        cursor = conn.execute(
            "SELECT building_id, COUNT(*) as cnt FROM detected_anomalies "
            "WHERE detected_at >= datetime('now', '-7 days') GROUP BY building_id"
        )
        max_count = 1
        counts = {}
        for row in cursor.fetchall():
            counts[row[0]] = row[1]
            max_count = max(max_count, row[1])

        for bid, cnt in counts.items():
            if bid in BUILDING_TO_IDX:
                # Normalize to [0, 1], saturating at high counts
                anomaly_scores[BUILDING_TO_IDX[bid]] = min(cnt / max_count, 1.0)
    except Exception:
        pass
    finally:
        conn.close()

    return anomaly_scores


def _build_node_features(graph, target_buildings=None):
    """Build the current node feature matrix from historical averages.

    Features: [avg_elec_norm, avg_water_norm, avg_temp, avg_occ, avg_hour]
    Normalized to roughly [0, 1] range.
    """
    n = len(BUILDINGS)
    features = torch.zeros(n, 5)

    for bid in BUILDINGS:
        idx = BUILDING_TO_IDX[bid]
        df_elec = load_series(bid, "electricity_kwh")
        df_water = load_series(bid, "water_lpm")

        if not df_elec.empty:
            elec_vals = df_elec["value"].values
            features[idx, 0] = float(np.mean(elec_vals)) / 500.0  # normalize
        if not df_water.empty:
            water_vals = df_water["value"].values
            features[idx, 1] = float(np.mean(water_vals)) / 100.0  # normalize

        # Static features (will be overridden at inference time)
        features[idx, 2] = 0.5   # temperature (normalized)
        features[idx, 3] = 0.5   # occupancy (normalized)
        features[idx, 4] = 0.5   # hour of day (normalized)

    return features


def train_gnn(epochs=200, tasks=None, verbose=True):
    """Train the multi-task CampusGNN model.

    Args:
        epochs: number of training epochs
        tasks: list of tasks to train ("cascade", "load_optimization", "anomaly_propagation")
               default = all three
        verbose: print progress

    Returns:
        dict with training summary
    """
    if tasks is None:
        tasks = ["cascade", "load_optimization", "anomaly_propagation"]

    # Build graph
    graph = build_campus_graph()

    # Store raw edge info for cascade target computation
    graph["raw_edges"] = [
        (b_a, b_b, d, s) for b_a, b_b, d, s in [
            ("TT", "SMV", 130, True), ("TT", "SJT", 100, True),
            ("TT", "CDMM", 110, False), ("TT", "PRP", 100, False),
            ("SMV", "SJT", 120, True), ("SMV", "GDN", 130, False),
            ("SJT", "GDN", 130, False), ("SJT", "CBMR", 150, False),
            ("PRP", "MB", 60, True), ("PRP", "CBMR", 90, False),
            ("MB", "CBMR", 100, False), ("CDMM", "SMV", 140, False),
            ("CDMM", "PRP", 150, False), ("CBMR", "GDN", 200, False),
        ]
    ]

    # Build targets
    if verbose:
        print("Building training targets from historical data...")
    cascade_targets = _build_cascade_targets(graph)
    anomaly_targets = _build_anomaly_targets()

    # Load optimization target: equal distribution (baseline)
    load_targets = torch.ones(len(BUILDINGS)) / len(BUILDINGS)

    # Build node features
    node_features = _build_node_features(graph)
    edge_index = graph["edge_index"]

    # Initialize model
    device = "cpu"
    model = CampusGNN(
        node_features=5,
        hidden_dim=HIDDEN_DIM,
        n_heads=N_HEADS,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Edge mask for cascade (only compute loss on real edges)
    n = len(BUILDINGS)
    edge_mask = torch.zeros(n, n, dtype=torch.bool)
    for b_a, b_b, _, _ in graph["raw_edges"]:
        i, j = BUILDING_TO_IDX[b_a], BUILDING_TO_IDX[b_b]
        edge_mask[i, j] = True
        edge_mask[j, i] = True
    for i in range(n):
        edge_mask[i, i] = True

    # Training loop
    history = {t: [] for t in tasks}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        epoch_losses = {}

        if "cascade" in tasks:
            pred_cascade = model(node_features, edge_index, task="cascade")
            loss_c = cascade_loss(pred_cascade, cascade_targets, edge_mask)
            total_loss = total_loss + loss_c
            epoch_losses["cascade"] = loss_c.item()

        if "load_optimization" in tasks:
            pred_load = model(node_features, edge_index, task="load_optimization")
            loss_l = load_optimization_loss(pred_load, load_targets)
            total_loss = total_loss + loss_l
            epoch_losses["load_optimization"] = loss_l.item()

        if "anomaly_propagation" in tasks:
            pred_anom = model(node_features, edge_index, task="anomaly_propagation")
            loss_a = anomaly_propagation_loss(pred_anom, anomaly_targets)
            total_loss = total_loss + loss_a
            epoch_losses["anomaly_propagation"] = loss_a.item()

        total_loss.backward()
        optimizer.step()

        for t in tasks:
            history[t].append(epoch_losses.get(t, 0))

        if verbose and epoch % 20 == 0:
            parts = " | ".join(f"{t}: {epoch_losses.get(t, 0):.4f}" for t in tasks)
            print(f"  Epoch {epoch:4d}/{epochs} | total: {total_loss.item():.4f} | {parts}")

    # Save model
    os.makedirs(MODELS_DIR, exist_ok=True)
    save_path = os.path.join(MODELS_DIR, "campus_gnn.pt")
    torch.save({
        "model_state": model.state_dict(),
        "node_features": node_features,
        "edge_index": edge_index,
        "hidden_dim": HIDDEN_DIM,
        "n_heads": N_HEADS,
        "buildings": BUILDINGS,
    }, save_path)

    if verbose:
        print(f"\n  GNN model saved: {save_path}")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    return {
        "save_path": save_path,
        "epochs": epochs,
        "tasks": tasks,
        "final_losses": {t: history[t][-1] if history[t] else 0 for t in tasks},
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Train campus GNN model")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--task", type=str, default=None,
                        choices=["cascade", "load_optimization", "anomaly_propagation"])
    args = parser.parse_args()

    tasks = [args.task] if args.task else None
    result = train_gnn(epochs=args.epochs, tasks=tasks)
    print(f"\nTraining complete. Final losses: {result['final_losses']}")


if __name__ == "__main__":
    main()
