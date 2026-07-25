"""
Campus Digital Twin — GNN Inference
===================================
Loads the trained CampusGNN and provides inference functions for the
three tasks: cascade prediction, load optimization, anomaly propagation.

Usage:
    from app.ml.gnn_inference import (
        predict_cascade,
        predict_load_optimization,
        predict_anomaly_propagation,
    )

    cascade_matrix = predict_cascade()          # [8, 8] pairwise influence
    load_alloc = predict_load_optimization()     # [8] allocation weights
    anomaly_scores = predict_anomaly_propagation()  # [8] anomaly scores
"""

import os
import numpy as np
import torch
import sqlite3
from datetime import datetime

from app.ml.gnn_model import CampusGNN, build_campus_graph, BUILDINGS, BUILDING_TO_IDX
from app.ml.lstm_common import load_series

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "campus_gnn.pt")


def _load_model():
    """Load the trained GNN model and graph."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"GNN model not found at {MODEL_PATH}. Run: python train_gnn.py"
        )

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = CampusGNN(
        node_features=5,
        hidden_dim=checkpoint["hidden_dim"],
        n_heads=checkpoint["n_heads"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    node_features = checkpoint["node_features"]
    edge_index = checkpoint["edge_index"]

    return model, node_features, edge_index


def _build_current_features():
    """Build node features from current/recent data."""
    n = len(BUILDINGS)
    features = torch.zeros(n, 5)

    now = datetime.now()
    current_hour = now.hour + now.minute / 60.0

    for bid in BUILDINGS:
        idx = BUILDING_TO_IDX[bid]
        df_elec = load_series(bid, "electricity_kwh")
        df_water = load_series(bid, "water_lpm")

        if not df_elec.empty:
            # Use the most recent 24h average as current state
            vals = df_elec["value"].values
            recent = vals[-24:] if len(vals) >= 24 else vals
            features[idx, 0] = float(np.mean(recent)) / 500.0

        if not df_water.empty:
            vals = df_water["value"].values
            recent = vals[-24:] if len(vals) >= 24 else vals
            features[idx, 1] = float(np.mean(recent)) / 100.0

        # Time-based features
        features[idx, 2] = 0.5  # temperature placeholder
        features[idx, 3] = _estimate_occupancy(current_hour)
        features[idx, 4] = current_hour / 24.0

    return features


def _estimate_occupancy(hour):
    """Rough occupancy estimate based on time of day."""
    if 8 <= hour <= 17:
        return 0.8  # classes in session
    elif 17 < hour <= 20:
        return 0.5  # evening activities
    elif 20 < hour <= 23:
        return 0.3  # study hours
    else:
        return 0.1  # night


def _get_recent_anomalies():
    """Get anomaly counts from the last 7 days."""
    scores = {bid: 0 for bid in BUILDINGS}
    if not os.path.exists("data/campus_twin.db"):
        return scores

    conn = sqlite3.connect("data/campus_twin.db")
    try:
        cursor = conn.execute(
            "SELECT building_id, COUNT(*) FROM detected_anomalies "
            "WHERE detected_at >= datetime('now', '-7 days') GROUP BY building_id"
        )
        max_count = 1
        raw = {}
        for row in cursor.fetchall():
            raw[row[0]] = row[1]
            max_count = max(max_count, row[1])

        for bid, cnt in raw.items():
            if bid in BUILDING_TO_IDX:
                scores[bid] = min(cnt / max_count, 1.0)
    except Exception:
        pass
    finally:
        conn.close()

    return scores


def predict_cascade():
    """Predict pairwise energy influence between buildings.

    Returns:
        dict with:
            "matrix": list of lists [8][8] — influence[i][j] = how much
                      building i's change influences building j (0-1)
            "buildings": list of building IDs
            "strongest_links": list of top 5 most influential pairs
    """
    model, node_features, edge_index = _load_model()
    current_features = _build_current_features()

    with torch.no_grad():
        cascade_matrix = model(current_features, edge_index, task="cascade")

    matrix = cascade_matrix.numpy().tolist()

    # Find strongest links
    n = len(BUILDINGS)
    links = []
    for i in range(n):
        for j in range(i + 1, n):
            links.append({
                "from": BUILDINGS[i],
                "to": BUILDINGS[j],
                "influence": round(matrix[i][j], 4),
            })
    links.sort(key=lambda x: x["influence"], reverse=True)

    return {
        "matrix": [[round(v, 4) for v in row] for row in matrix],
        "buildings": BUILDINGS,
        "strongest_links": links[:5],
        "note": "Influence values represent predicted energy cascade strength (0-1). "
                "Higher values = stronger inter-building dependency.",
    }


def predict_load_optimization():
    """Suggest optimal load allocation across buildings.

    Returns:
        dict with:
            "allocations": list of {building_id, weight, suggested_action}
            "total_demand_kwh": current total campus demand
            "optimization_note": explanation
    """
    model, node_features, edge_index = _load_model()

    with torch.no_grad():
        load_weights = model(node_features, edge_index, task="load_optimization")

    weights = load_weights.numpy()

    # Get current demand per building
    demands = {}
    for bid in BUILDINGS:
        df = load_series(bid, "electricity_kwh")
        if not df.empty:
            recent = df["value"].values[-24:]
            demands[bid] = float(np.mean(recent)) * 24  # daily kWh
        else:
            demands[bid] = 0

    total_demand = sum(demands.values())

    allocations = []
    for i, bid in enumerate(BUILDINGS):
        w = float(weights[i])
        current = demands.get(bid, 0)

        # Suggest action based on weight vs current share
        current_share = current / total_demand if total_demand > 0 else 1.0 / len(BUILDINGS)
        if w < current_share * 0.8:
            action = "reduce_load"
        elif w > current_share * 1.2:
            action = "increase_allowed"
        else:
            action = "maintain"

        allocations.append({
            "building_id": bid,
            "weight": round(w, 4),
            "current_daily_kwh": round(current, 1),
            "current_share": round(current_share, 4),
            "suggested_action": action,
        })

    return {
        "allocations": allocations,
        "total_demand_kwh": round(total_demand, 1),
        "optimization_note": "Weights are learned optimal allocation fractions. "
                             "'reduce_load' = GNN suggests lowering consumption; "
                             "'increase_allowed' = can accommodate more load.",
    }


def predict_anomaly_propagation():
    """Detect anomalies using inter-building patterns.

    Returns:
        dict with:
            "scores": list of {building_id, gnn_score, isolated_score, confidence_boost}
            "propagation_detected": bool — any building shows propagated anomaly
            "summary": explanation
    """
    model, node_features, edge_index = _load_model()

    with torch.no_grad():
        gnn_scores = model(node_features, edge_index, task="anomaly_propagation")

    # Isolated scores (from DB, ignoring neighbors)
    isolated = _get_recent_anomalies()

    results = []
    propagation_detected = False

    for i, bid in enumerate(BUILDINGS):
        gnn_score = float(gnn_scores[i])
        iso_score = isolated.get(bid, 0)

        # Confidence boost: GNN raises score if neighbors also show anomalies
        confidence_boost = gnn_score - iso_score
        if confidence_boost > 0.1:
            propagation_detected = True

        results.append({
            "building_id": bid,
            "gnn_score": round(gnn_score, 4),
            "isolated_score": round(iso_score, 4),
            "confidence_boost": round(confidence_boost, 4),
            "risk_level": "high" if gnn_score > 0.7 else ("medium" if gnn_score > 0.3 else "low"),
        })

    results.sort(key=lambda x: x["gnn_score"], reverse=True)

    return {
        "scores": results,
        "propagation_detected": propagation_detected,
        "summary": (
            "GNN anomaly scores combine isolated detection with inter-building patterns. "
            "A positive 'confidence_boost' means the GNN's graph context raised the score "
            "beyond what isolated detection shows — indicating potential anomaly propagation."
        ),
    }
