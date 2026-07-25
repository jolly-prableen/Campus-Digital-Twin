"""
Campus Digital Twin — Monitoring
================================
Structured health checks and Prometheus-compatible metrics.

Endpoints:
  - GET /health    — comprehensive health check (DB, models, Kafka, cache)
  - GET /metrics   — Prometheus text format (counters, gauges, histograms)

Metrics tracked:
  - api_requests_total           — counter per endpoint + status code
  - api_request_duration_seconds — histogram of response times
  - model_cache_hits_total       — cache hit/miss counters
  - kafka_messages_consumed_total — Kafka consumer message count
  - anomaly_detections_total     — anomaly detection event count
  - active_websocket_connections — current WebSocket connections
  - model_files_count            — number of trained model files
  - database_rows_total          — rows in readings table
"""

import os
import time
import sqlite3
import threading
from collections import defaultdict
from datetime import datetime


# ---------------------------------------------------------------------
# Prometheus-compatible metrics store (in-memory)
# ---------------------------------------------------------------------
class MetricsStore:
    """Thread-safe metrics collector for Prometheus export."""

    def __init__(self):
        self._counters = defaultdict(float)
        self._gauges = {}
        self._histograms = defaultdict(list)
        self._lock = threading.Lock()
        self._start_time = time.time()

    def inc_counter(self, name, labels=None, value=1.0):
        key = self._key(name, labels)
        with self._lock:
            self._counters[key] += value

    def set_gauge(self, name, value, labels=None):
        key = self._key(name, labels)
        with self._lock:
            self._gauges[key] = float(value)

    def observe_histogram(self, name, value, labels=None):
        key = self._key(name, labels)
        with self._lock:
            self._histograms[key].append(value)

    def _key(self, name, labels):
        if labels:
            label_str = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
            return f'{name}{{{label_str}}}'
        return name

    def to_prometheus(self):
        """Export all metrics in Prometheus text exposition format."""
        lines = []
        lines.append("# HELP api_uptime_seconds Time since API start")
        lines.append("# TYPE api_uptime_seconds gauge")
        lines.append(f"api_uptime_seconds {time.time() - self._start_time:.1f}")

        with self._lock:
            # Counters
            counter_names = set()
            for key, val in sorted(self._counters.items()):
                name = key.split("{")[0]
                if name not in counter_names:
                    counter_names.add(name)
                    lines.append(f"# HELP {name} Counter")
                    lines.append(f"# TYPE {name} counter")
                lines.append(f"{key} {val:.0f}")

            # Gauges
            gauge_names = set()
            for key, val in sorted(self._gauges.items()):
                name = key.split("{")[0]
                if name not in gauge_names:
                    gauge_names.add(name)
                    lines.append(f"# HELP {name} Gauge")
                    lines.append(f"# TYPE {name} gauge")
                lines.append(f"{key} {val:.1f}")

            # Histograms
            for key, values in sorted(self._histograms.items()):
                name = key.split("{")[0]
                if not values:
                    continue
                sorted_vals = sorted(values)
                lines.append(f"# HELP {name} Histogram")
                lines.append(f"# TYPE {name} histogram")
                lines.append(f'{name}_count{{}} {len(values)}')
                lines.append(f'{name}_sum{{}} {sum(values):.4f}')
                lines.append(f'{name}{{le="0.1"}} {sum(1 for v in values if v <= 0.1)}')
                lines.append(f'{name}{{le="0.5"}} {sum(1 for v in values if v <= 0.5)}')
                lines.append(f'{name}{{le="1.0"}} {sum(1 for v in values if v <= 1.0)}')
                lines.append(f'{name}{{le="5.0"}} {sum(1 for v in values if v <= 5.0)}')
                lines.append(f'{name}{{le="+Inf"}} {len(values)}')

        return "\n".join(lines) + "\n"


# Global metrics instance
metrics = MetricsStore()


# ---------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------
def check_health():
    """Comprehensive health check across all subsystems."""
    checks = {}

    # Database
    db_path = "data/campus_twin.db"
    if os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path, timeout=2)
            cursor = conn.execute("SELECT COUNT(*) FROM readings")
            row_count = cursor.fetchone()[0]
            conn.close()
            checks["database"] = {
                "status": "healthy",
                "path": db_path,
                "rows": row_count,
            }
        except Exception as e:
            checks["database"] = {"status": "unhealthy", "error": str(e)}
    else:
        checks["database"] = {"status": "unhealthy", "error": "DB file not found"}

    # Models
    models_dir = "models"
    if os.path.exists(models_dir):
        pt_files = [f for f in os.listdir(models_dir) if f.endswith(".pt")]
        npy_files = [f for f in os.listdir(models_dir) if f.endswith(".npy")]
        json_files = [f for f in os.listdir(models_dir) if f.endswith(".json")]
        checks["models"] = {
            "status": "healthy" if len(pt_files) >= 16 else "degraded",
            "lstm_models": len(pt_files),
            "q_tables": len(npy_files),
            "anomaly_detector": len(json_files) > 0,
        }
    else:
        checks["models"] = {"status": "unhealthy", "error": "models/ not found"}

    # Cache
    try:
        from app.cache import cache_stats
        cache_info = cache_stats()
        checks["cache"] = {"status": "healthy", **cache_info}
    except Exception as e:
        checks["cache"] = {"status": "unhealthy", "error": str(e)}

    # Kafka
    try:
        from app.live import kafka_consumer
        checks["kafka"] = {
            "status": "healthy" if kafka_consumer.status.get("connected") else "degraded",
            **kafka_consumer.status,
        }
    except Exception as e:
        checks["kafka"] = {"status": "unknown", "error": str(e)}

    # Overall
    statuses = [c.get("status", "unknown") for c in checks.values()]
    if all(s == "healthy" for s in statuses):
        overall = "healthy"
    elif any(s == "unhealthy" for s in statuses):
        overall = "unhealthy"
    else:
        overall = "degraded"

    return {
        "status": overall,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "checks": checks,
    }


# ---------------------------------------------------------------------
# Request Tracking Middleware Data
# ---------------------------------------------------------------------
def track_request(endpoint, method, status_code, duration):
    """Record request metrics for Prometheus export."""
    labels = {"endpoint": endpoint, "method": method, "status": str(status_code)}
    metrics.inc_counter("api_requests_total", labels)
    metrics.observe_histogram("api_request_duration_seconds", duration,
                              {"endpoint": endpoint})
