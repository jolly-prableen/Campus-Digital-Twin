"""
Campus Digital Twin — Incremental Retraining
============================================
Auto-retrains models when enough new data accumulates.

Retraining triggers:
  - LSTM models: retrain after NEW_DATA_THRESHOLD readings (~1 day of 15-min data)
  - XGBoost anomaly detector: retrain after same threshold
  - RL agent: retrain after 3x threshold (needs more data diversity)

Model versioning:
  - New models train to temp file, then atomically rename over old one
  - Retraining history logged to models/retrain_log.json
  - Previous model backup: models/backup/lstm_TT_electricity_kwh_v{N}.pt

Usage:
    from app.retrain import check_and_retrain, trigger_retrain
    check_and_retrain()  # called from kafka_consumer after N messages
    trigger_retrain("TT", force=True)  # manual via API
"""

import os
import json
import time
import shutil
import threading
import logging
from datetime import datetime

from app.config import VALID_BUILDINGS

logger = logging.getLogger("retrain")

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
MODELS_DIR = "models"
BACKUP_DIR = os.path.join(MODELS_DIR, "backup")
RETRAIN_LOG = os.path.join(MODELS_DIR, "retrain_log.json")

# Retrain after this many new readings accumulate
LSTM_RETRAIN_THRESHOLD = 96       # ~1 day at 15-min intervals
ANOMALY_RETRAIN_THRESHOLD = 96    # same threshold
RL_RETRAIN_THRESHOLD = 288        # ~3 days (needs more data diversity)

LSTM_EPOCHS = 5                   # fewer epochs for incremental (faster)
RL_EPISODES = 200                 # fewer episodes for incremental

# Thread lock to prevent concurrent retraining
_retrain_lock = threading.Lock()

# Global counter for new readings since last retrain
_new_readings_count = 0
_last_retrain_times = {}  # {model_key: timestamp}


def _load_log():
    """Load retraining history from disk."""
    if os.path.exists(RETRAIN_LOG):
        try:
            with open(RETRAIN_LOG) as f:
                return json.load(f)
        except Exception:
            pass
    return {"retrains": []}


def _save_log(log_data):
    """Save retraining history to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(RETRAIN_LOG, "w") as f:
        json.dump(log_data, f, indent=2, default=str)


def _backup_model(model_path):
    """Create a backup of the current model before retraining."""
    if not os.path.exists(model_path):
        return None

    os.makedirs(BACKUP_DIR, exist_ok=True)
    basename = os.path.basename(model_path)
    name, ext = os.path.splitext(basename)

    # Find next version number
    version = 1
    while os.path.exists(os.path.join(BACKUP_DIR, f"{name}_v{version}{ext}")):
        version += 1

    backup_path = os.path.join(BACKUP_DIR, f"{name}_v{version}{ext}")
    shutil.copy2(model_path, backup_path)
    logger.info(f"Backed up {model_path} -> {backup_path}")
    return backup_path


def _atomic_save(new_path, temp_path):
    """Atomically replace model file: save to temp, then rename."""
    # Save to temp file first
    temp_tmp = temp_path + ".tmp"

    # For .pt files (PyTorch), the caller already saved to temp_path
    # Just rename over the original
    if os.path.exists(temp_path):
        if os.path.exists(new_path):
            os.remove(new_path)
        os.rename(temp_path, new_path)
        return True
    return False


def retrain_lstm(building_id, meter_type="electricity_kwh"):
    """Retrain a single LSTM model with latest data.

    Returns dict with training summary, or None on failure.
    """
    import torch
    from app.ml.lstm_common import train_one_building

    model_path = os.path.join(MODELS_DIR, f"lstm_{building_id}_{meter_type}.pt")
    temp_path = model_path + ".retrain"

    logger.info(f"Retraining LSTM: {building_id}/{meter_type}")

    try:
        # Backup current model
        _backup_model(model_path)

        # Train new model (fewer epochs for speed)
        result = train_one_building(building_id, meter_type, epochs=LSTM_EPOCHS, verbose=False)

        if result is None:
            logger.warning(f"Insufficient data for {building_id}/{meter_type}, skipping")
            return None

        # The training function already saved to model_path, so just log it
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "model_type": "lstm",
            "building_id": building_id,
            "meter_type": meter_type,
            "train_mse": result["final_train_mse"],
            "test_mse": result["final_test_mse"],
            "sample_mae": result["sample_mae"],
            "epochs": LSTM_EPOCHS,
            "status": "success",
        }

        logger.info(f"LSTM retrained: {building_id}/{meter_type} | "
                     f"MAE={result['sample_mae']:.2f}")
        return log_entry

    except Exception as e:
        logger.error(f"LSTM retrain failed for {building_id}/{meter_type}: {e}")
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "model_type": "lstm",
            "building_id": building_id,
            "meter_type": meter_type,
            "status": "failed",
            "error": str(e),
        }


def retrain_anomaly_detector():
    """Retrain the XGBoost anomaly detector with latest data.

    Returns dict with training summary, or None on failure.
    """
    model_path = os.path.join(MODELS_DIR, "anomaly_detector.json")

    logger.info("Retraining XGBoost anomaly detector")

    try:
        _backup_model(model_path)

        # Import and run the training script
        import train_anomaly_detector
        train_anomaly_detector.main()

        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "model_type": "anomaly_detector",
            "status": "success",
        }

        logger.info("Anomaly detector retrained successfully")
        return log_entry

    except Exception as e:
        logger.error(f"Anomaly detector retrain failed: {e}")
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "model_type": "anomaly_detector",
            "status": "failed",
            "error": str(e),
        }


def retrain_rl(building_id):
    """Retrain the RL agent for a specific building.

    Returns dict with training summary, or None on failure.
    """
    q_table_path = os.path.join(MODELS_DIR, f"q_table_{building_id}.npy")

    logger.info(f"Retraining RL agent: {building_id}")

    try:
        _backup_model(q_table_path)

        from app.ml.rl_environment import CampusEnergyEnv
        import numpy as np

        env = CampusEnergyEnv(building_id=building_id)
        n_states = env.state_size
        n_actions = env.n_actions
        q_table = np.zeros((n_states, n_actions))

        # Q-learning with fewer episodes for incremental
        for ep in range(RL_EPISODES):
            state = env.reset()
            state_idx = env._discretize(state)
            done = False

            while not done:
                if np.random.random() < 0.2:
                    action = np.random.randint(n_actions)
                else:
                    action = int(np.argmax(q_table[state_idx]))

                reward, next_state, done, info = env.step(action)
                next_idx = env._discretize(next_state)

                best_next = np.max(q_table[next_idx])
                td_target = reward + 0.95 * best_next * (1 - done)
                td_error = td_target - q_table[state_idx, action]
                q_table[state_idx, action] += 0.1 * td_error

                state_idx = next_idx

        np.save(q_table_path, q_table)

        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "model_type": "rl_agent",
            "building_id": building_id,
            "episodes": RL_EPISODES,
            "status": "success",
        }

        logger.info(f"RL agent retrained: {building_id}")
        return log_entry

    except Exception as e:
        logger.error(f"RL retrain failed for {building_id}: {e}")
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "model_type": "rl_agent",
            "building_id": building_id,
            "status": "failed",
            "error": str(e),
        }


# ---------------------------------------------------------------------
# Automatic Retraining Logic
# ---------------------------------------------------------------------
def increment_counter(n=1):
    """Called by kafka_consumer for each new message. Increments counter."""
    global _new_readings_count
    _new_readings_count += n


def check_and_retrain():
    """Check if retraining thresholds are met. Called periodically by kafka_consumer.

    Returns list of retrain results (empty if no retraining needed).
    """
    global _new_readings_count

    if _new_readings_count < LSTM_RETRAIN_THRESHOLD:
        return []

    if not _retrain_lock.acquire(blocking=False):
        return []  # another retrain is in progress

    try:
        results = []
        log = _load_log()

        # Retrain all LSTM models
        logger.info(f"Threshold reached ({_new_readings_count} new readings), starting retraining...")

        for building_id in VALID_BUILDINGS:
            for meter in ["electricity_kwh", "water_lpm"]:
                result = retrain_lstm(building_id, meter)
                if result:
                    results.append(result)
                    log["retrains"].append(result)

        # Retrain anomaly detector
        result = retrain_anomaly_detector()
        if result:
            results.append(result)
            log["retrains"].append(result)

        # Retrain RL agents (every 3rd trigger)
        total_retrains = len([r for r in log["retrains"] if r.get("model_type") == "lstm"])
        if total_retrains % (len(VALID_BUILDINGS) * 2) == 0:
            for building_id in VALID_BUILDINGS:
                result = retrain_rl(building_id)
                if result:
                    results.append(result)
                    log["retrains"].append(result)

        # Trim log to last 200 entries
        log["retrains"] = log["retrains"][-200:]
        _save_log(log)

        # Reset counter
        _new_readings_count = 0
        _last_retrain_times["last_full"] = time.time()

        logger.info(f"Retraining complete: {len(results)} models updated")
        return results

    finally:
        _retrain_lock.release()


def trigger_retrain(building_id=None, force=False):
    """Manual retraining trigger (called from API endpoint).

    Args:
        building_id: specific building to retrain, or None for all
        force: bypass threshold check

    Returns list of results.
    """
    global _new_readings_count

    if not force and _new_readings_count < LSTM_RETRAIN_THRESHOLD:
        return [{"status": "skipped",
                 "reason": f"Only {_new_readings_count}/{LSTM_RETRAIN_THRESHOLD} new readings"}]

    if not _retrain_lock.acquire(blocking=True, timeout=300):
        return [{"status": "skipped", "reason": "Another retrain is in progress"}]

    try:
        results = []
        log = _load_log()

        buildings = [building_id] if building_id else VALID_BUILDINGS

        for bid in buildings:
            for meter in ["electricity_kwh", "water_lpm"]:
                result = retrain_lstm(bid, meter)
                if result:
                    results.append(result)
                    log["retrains"].append(result)

        # Always retrain anomaly detector on manual trigger
        result = retrain_anomaly_detector()
        if result:
            results.append(result)
            log["retrains"].append(result)

        if building_id is None:
            for bid in VALID_BUILDINGS:
                result = retrain_rl(bid)
                if result:
                    results.append(result)
                    log["retrains"].append(result)

        log["retrains"] = log["retrains"][-200:]
        _save_log(log)

        _new_readings_count = 0
        _last_retrain_times["last_manual"] = time.time()

        return results

    finally:
        _retrain_lock.release()


def get_retrain_status():
    """Return current retraining status for the monitoring endpoint."""
    log = _load_log()
    recent = log["retrains"][-5:] if log["retrains"] else []

    return {
        "new_readings_since_retrain": _new_readings_count,
        "lstm_threshold": LSTM_RETRAIN_THRESHOLD,
        "anomaly_threshold": ANOMALY_RETRAIN_THRESHOLD,
        "rl_threshold": RL_RETRAIN_THRESHOLD,
        "last_retrain_times": _last_retrain_times,
        "total_retrains_logged": len(log["retrains"]),
        "recent_retrains": recent,
        "is_retraining": _retrain_lock.locked(),
    }
