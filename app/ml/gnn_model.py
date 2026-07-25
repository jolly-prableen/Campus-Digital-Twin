"""
Campus Digital Twin — Graph Neural Network
==========================================
Graph Attention Network (GAT) that models spatial relationships between
campus buildings. Operates on a campus graph where:

  Nodes = 8 buildings (TT, SMV, SJT, PRP, MB, GDN, CDMM, CBMR)
  Edges = spatial proximity + shared infrastructure connections
  Node features = [electricity_kwh, water_lpm, temperature, occupancy, hour_of_day]

Three multi-task heads:
  1. Cascade Head   — predict how building i's usage changes when building j
                      changes (energy bleed, shared HVAC influence)
  2. Load Optimization Head — allocate campus-wide load budget across buildings
  3. Anomaly Propagation Head — detect anomalies using inter-building patterns
     (anomaly in building i + unusual pattern in neighbor j = high confidence)

Architecture:
  GAT layer 1 (8 heads) → GAT layer 2 (1 head) → task-specific heads

No PyTorch Geometric required — implements message-passing from scratch.

Usage:
    from app.ml.gnn_model import CampusGNN, build_campus_graph
    graph = build_campus_graph()
    model = CampusGNN(node_features=5, hidden_dim=64, n_heads=8)
    output = model(graph["node_features"], graph["edge_index"], task="cascade")
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------
# Campus Graph Definition
# ---------------------------------------------------------------------
BUILDINGS = ["TT", "SMV", "SJT", "PRP", "MB", "GDN", "CDMM", "CBMR"]
BUILDING_TO_IDX = {b: i for i, b in enumerate(BUILDINGS)}

# Approximate campus positions (relative coordinates, meters)
# Based on VIT Vellore campus layout
BUILDING_POSITIONS = {
    "TT":   (0, 0),       # Main tower — central
    "SMV":  (120, 50),    # Silver Jubilee
    "SJT":  (80, -60),    # Silver Jubilee Tower
    "PRP":  (-90, 30),    # Periyar
    "MB":   (-130, -40),  #>Main Block
    "GDN":  (200, -20),   # Gandhi
    "CDMM": (50, 100),    # Centre for Disaster
    "CBMR": (-60, -100),  #Centre for Biomedical
}

# Edges: (source, distance_meters, shared_infrastructure)
# Edges represent physical proximity and shared systems (HVAC, power grid, water)
CAMPUS_EDGES = [
    # TT connections
    ("TT", "SMV",  130, True),    # Adjacent, shared power bus
    ("TT", "SJT",  100, True),    # Adjacent, shared HVAC zone
    ("TT", "CDMM", 110, False),   # Close, separate systems
    ("TT", "PRP",  100, False),   # Moderate distance
    # SMV connections
    ("SMV", "SJT",  120, True),   # Adjacent, shared cooling plant
    ("SMV", "GDN",  130, False),  # Moderate distance
    # SJT connections
    ("SJT", "GDN",  130, False),  # Moderate distance
    ("SJT", "CBMR", 150, False),  # Far but same grid sector
    # PRP connections
    ("PRP", "MB",    60, True),   # Very close, shared water system
    ("PRP", "CBMR",  90, False),  # Moderate distance
    # MB connections
    ("MB", "CBMR",  100, False),  # Moderate distance
    # CDMM connections
    ("CDMM", "SMV", 140, False),  # Far
    ("CDMM", "PRP", 150, False),  # Far
    # CBMR connections
    ("CBMR", "GDN", 200, False),  # Far
]


def _euclidean_distance(pos_a, pos_b):
    return np.sqrt((pos_a[0] - pos_b[0])**2 + (pos_a[1] - pos_b[1])**2)


def build_campus_graph():
    """Builds the campus graph as a dictionary of tensors.

    Returns:
        dict with keys:
            "node_features": Tensor [8, 5] — placeholder, filled at runtime
            "edge_index":    LongTensor [2, E] — source/target pairs
            "edge_attr":     FloatTensor [E, 3] — distance, shared_infra, normalized_distance
            "adjacency":     FloatTensor [8, 8] — weighted adjacency matrix
            "buildings":     list of building IDs in node order
    """
    n = len(BUILDINGS)
    edges_src = []
    edges_dst = []
    edge_attrs = []

    max_dist = max(d for _, _, d, _ in CAMPUS_EDGES)

    for b_a, b_b, dist, shared in CAMPUS_EDGES:
        i, j = BUILDING_TO_IDX[b_a], BUILDING_TO_IDX[b_b]
        # Undirected: add both directions
        edges_src.extend([i, j])
        edges_dst.extend([j, i])
        norm_dist = dist / max_dist
        edge_attrs.extend([
            [dist, float(shared), norm_dist],
            [dist, float(shared), norm_dist],
        ])

    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)

    # Weighted adjacency (inverse distance, boosted for shared infra)
    adj = torch.zeros(n, n)
    for idx in range(len(edges_src)):
        s, d = edges_src[idx], edges_dst[idx]
        dist = edge_attrs[idx][0]
        shared = edge_attrs[idx][1]
        weight = 1.0 / (dist + 1.0) * (1.5 if shared else 1.0)
        adj[s, d] = weight

    # Normalize adjacency (row-wise)
    row_sums = adj.sum(dim=1, keepdim=True).clamp(min=1e-6)
    adj = adj / row_sums

    node_features = torch.zeros(n, 5)  # placeholder [elec, water, temp, occ, hour]

    return {
        "node_features": node_features,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "adjacency": adj,
        "buildings": BUILDINGS,
        "positions": BUILDING_POSITIONS,
    }


# ---------------------------------------------------------------------
# GAT Layer (no PyTorch Geometric)
# ---------------------------------------------------------------------
class GATLayer(nn.Module):
    """Graph Attention Layer — computes attention-weighted messages from neighbors."""

    def __init__(self, in_dim, out_dim, n_heads=8, dropout=0.1):
        super().__init__()
        assert out_dim % n_heads == 0, "out_dim must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        """
        x: [N, in_dim]
        edge_index: [2, E] — source/target pairs
        returns: [N, out_dim]
        """
        N = x.size(0)
        H, D = self.n_heads, self.head_dim
        E = edge_index.size(1)

        h = self.W(x).view(N, H, D)  # [N, H, D]

        src, dst = edge_index[0], edge_index[1]

        # Attention scores per head: [E, H]
        e_src = (h[src] * self.a_src).sum(dim=-1)  # [E, H]
        e_dst = (h[dst] * self.a_dst).sum(dim=-1)  # [E, H]
        alpha = self.leaky_relu(e_src + e_dst)      # [E, H]

        # Softmax per destination node, per head
        alpha_exp = torch.exp(alpha)  # [E, H]

        # Scatter softmax: sum of exp per (destination, head) pair
        # Use head offsets to make each head's indices unique
        head_offsets = torch.arange(H, device=x.device).unsqueeze(0).expand(E, H)  # [E, H]
        dst_per_head = dst.unsqueeze(1).expand(E, H) * H + head_offsets  # [E, H]

        denominator = torch.zeros(N * H, dtype=torch.float, device=x.device)
        denominator.scatter_add_(0, dst_per_head.reshape(-1), alpha_exp.reshape(-1))
        denominator = denominator[dst_per_head].clamp(min=1e-8)  # [E, H]
        alpha_norm = alpha_exp / denominator  # [E, H]

        alpha_norm = self.dropout(alpha_norm)

        # Weighted aggregation per head
        msg = h[src] * alpha_norm.unsqueeze(-1)  # [E, H, D]

        out = torch.zeros(N, H, D, dtype=torch.float, device=x.device)
        out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(msg), msg)

        return out.reshape(N, H * D)


# ---------------------------------------------------------------------
# Multi-Task GNN
# ---------------------------------------------------------------------
class CampusGNN(nn.Module):
    """Graph Attention Network with 3 task-specific heads.

    Tasks:
      1. Cascade: predict per-pair energy influence [N, N, 1]
      2. Load Optimization: suggest load allocation weights [N, 1]
      3. Anomaly Propagation: inter-building anomaly scores [N, 1]
    """

    def __init__(self, node_features=5, hidden_dim=64, n_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = nn.Linear(node_features, hidden_dim)

        # GAT layers
        self.gat1 = GATLayer(hidden_dim, hidden_dim, n_heads=n_heads, dropout=dropout)
        self.gat2 = GATLayer(hidden_dim, hidden_dim, n_heads=1, dropout=dropout)

        # Task 1: Cascade Head — pairwise energy influence
        self.cascade_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        # Task 2: Load Optimization Head — per-building allocation weight
        self.load_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softmax(dim=0),
        )

        # Task 3: Anomaly Propagation Head — per-building anomaly score
        self.anomaly_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def encode(self, x, edge_index):
        """Shared encoder: node features → hidden embeddings."""
        h = F.relu(self.input_proj(x))
        h = F.relu(self.gat1(h, edge_index))
        h = self.gat2(h, edge_index)
        return h

    def forward(self, x, edge_index, task="cascade"):
        """Forward pass for a specific task.

        Args:
            x: [N, node_features] node feature matrix
            edge_index: [2, E] edge indices
            task: "cascade" | "load_optimization" | "anomaly_propagation"

        Returns:
            Task-specific output tensor
        """
        h = self.encode(x, edge_index)

        if task == "cascade":
            N = h.size(0)
            # Build pairwise features
            h_i = h.unsqueeze(1).expand(N, N, -1)  # [N, N, D]
            h_j = h.unsqueeze(0).expand(N, N, -1)  # [N, N, D]
            pairs = torch.cat([h_i, h_j], dim=-1)  # [N, N, 2D]
            return self.cascade_head(pairs).squeeze(-1)  # [N, N]

        elif task == "load_optimization":
            return self.load_head(h).squeeze(-1)  # [N]

        elif task == "anomaly_propagation":
            return self.anomaly_head(h).squeeze(-1)  # [N]

        else:
            raise ValueError(f"Unknown task: {task}")


# ---------------------------------------------------------------------
# Loss functions for multi-task training
# ---------------------------------------------------------------------
def cascade_loss(pred, target, edge_mask=None):
    """MSE loss for pairwise cascade predictions, optionally masked to real edges."""
    if edge_mask is not None:
        pred_masked = pred[edge_mask]
        target_masked = target[edge_mask]
    else:
        pred_masked = pred.view(-1)
        target_masked = target.view(-1)
    return F.mse_loss(pred_masked, target_masked)


def load_optimization_loss(pred, target):
    """KL divergence for load allocation (both are probability distributions)."""
    return F.kl_div(pred.log(), target, reduction="batchmean")


def anomaly_propagation_loss(pred, target):
    """Binary cross-entropy for anomaly scores."""
    return F.binary_cross_entropy(pred, target)
