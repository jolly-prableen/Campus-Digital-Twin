"""
Campus Digital Twin — Centralized Configuration
================================================
All constants, paths, and settings in one place.
Every module imports from here instead of defining its own constants.

Usage:
    from app.config import VALID_BUILDINGS, DB_PATH, MODELS_DIR
"""

import os


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default

# ---------------------------------------------------------------------
# Project paths (relative to project root)
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(DATA_DIR, "reports")
EXPORTS_DIR = os.path.join(DATA_DIR, "exports")
WEATHER_CACHE_DIR = os.path.join(DATA_DIR, "weather_cache")

DB_PATH = os.path.join(DATA_DIR, "campus_twin.db")
CSV_PATH = os.path.join(DATA_DIR, "sensor_readings.csv")
RETRAIN_LOG_PATH = os.path.join(MODELS_DIR, "retrain_log.json")

# Ensure directories exist
for _d in [DATA_DIR, MODELS_DIR, REPORTS_DIR, EXPORTS_DIR, WEATHER_CACHE_DIR]:
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------
# Campus buildings
# ---------------------------------------------------------------------
VALID_BUILDINGS = ["TT", "SMV", "SJT", "PRP", "MB", "GDN", "CDMM", "CBMR"]

BUILDING_METADATA = {
    "TT":   {"name": "Technology Tower",            "area_sqft": 120000, "floors": 6, "occupancy": 2000, "type": "academic"},
    "SMV":  {"name": "Silver Jubilee Tower",        "area_sqft": 90000,  "floors": 5, "occupancy": 1500, "type": "academic"},
    "SJT":  {"name": "Silver Jubilee Tower (SJT)",  "area_sqft": 100000, "floors": 5, "occupancy": 1800, "type": "academic"},
    "PRP":  {"name": "Periyar Building",            "area_sqft": 80000,  "floors": 4, "occupancy": 1200, "type": "academic"},
    "MB":   {"name": "Main Building",               "area_sqft": 150000, "floors": 4, "occupancy": 3000, "type": "admin"},
    "GDN":  {"name": "Gandhi Block",                "area_sqft": 60000,  "floors": 3, "occupancy": 800,  "type": "lab"},
    "CDMM": {"name": "Centre for Disaster Mitigation", "area_sqft": 70000, "floors": 3, "occupancy": 600, "type": "research"},
    "CBMR": {"name": "Centre for Bio Medical Research", "area_sqft": 65000, "floors": 3, "occupancy": 500, "type": "research"},
}

# ---------------------------------------------------------------------
# Energy & cost constants (documented assumptions — cite in report)
# ---------------------------------------------------------------------
ELECTRICITY_TARIFF_INR_PER_KWH = 8.50     # VIT campus blended tariff
GRID_EMISSION_FACTOR_KG_PER_KWH = 0.82    # Indian grid average (CEA 2023)
WATER_RATE_INR_PER_LITRE = 0.04           # VIT campus estimated water rate
TREE_CO2_ABSORPTION_KG_PER_YEAR = 21      # mature tree absorbs ~21 kg CO2/year

# ---------------------------------------------------------------------
# LSTM model
# ---------------------------------------------------------------------
LOOKBACK_STEPS = 720                       # 720 x 15min = 7 days of history
LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS = 2
LSTM_EPOCHS_FULL = 50
LSTM_EPOCHS_INCREMENTAL = 5
LSTM_LEARNING_RATE = 0.001
LSTM_BATCH_SIZE = 32

# ---------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------
ANOMALY_WINDOW_SIZE = 50                   # rolling deque size for live detection
ANOMALY_THRESHOLD_WARNING = 3              # anomalies/week → warning
ANOMALY_THRESHOLD_CRITICAL = 8             # anomalies/week → critical
ANOMALY_WINDOW_DAYS = 7

# ---------------------------------------------------------------------
# Equipment lifecycle (hours of operation, estimated)
# ---------------------------------------------------------------------
EQUIPMENT_LIFECYCLE_HOURS = {
    "hvac": 60000,
    "lighting": 40000,
    "pumps": 50000,
    "panels": 80000,
    "sensors": 30000,
}

# ---------------------------------------------------------------------
# RL Agent
# ---------------------------------------------------------------------
RL_EPISODES = 200
RL_LEARNING_RATE = 0.1
RL_DISCOUNT_FACTOR = 0.95
RL_EPSILON_START = 1.0
RL_EPSILON_DECAY = 0.995
RL_EPSILON_MIN = 0.01
RL_NUM_STATES = 288                         # 24 hours x 12 occupancy levels
RL_NUM_ACTIONS = 5

# ---------------------------------------------------------------------
# GNN
# ---------------------------------------------------------------------
GNN_EMBEDDING_DIM = 32
GNN_NUM_HEADS = 3
GNN_NUM_LAYERS = 2
GNN_DROPOUT = 0.3
GNN_LEARNING_RATE = 0.005
GNN_EPOCHS = 200

# ---------------------------------------------------------------------
# What-if scenarios
# ---------------------------------------------------------------------
SCENARIOS = [
    "led_swap", "solar_panels", "classes_online", "time_of_use",
    "rainwater_harvesting", "occupancy_optimization",
    "canteen_one_sitting", "demand_response",
]

# ---------------------------------------------------------------------
# Weather (VIT Vellore campus)
# ---------------------------------------------------------------------
CAMPUS_LATITUDE = 12.9692
CAMPUS_LONGITUDE = 79.1559
CAMPUS_TIMEZONE = "Asia/Kolkata"

# ---------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------
CACHE_DEFAULT_TTL = 300                    # 5 minutes
CACHE_MAX_SIZE = 512

# ---------------------------------------------------------------------
# Scheduler — report generation cron
# ---------------------------------------------------------------------
REPORT_SCHEDULES = {
    "daily":   {"cron_hour": 6,  "cron_minute": 0,  "report_days": 1,  "description": "Daily summary at 6:00 AM"},
    "weekly":  {"cron_hour": 7,  "cron_minute": 30, "cron_day_of_week": "mon", "report_days": 7,  "description": "Weekly report every Monday at 7:30 AM"},
    "monthly": {"cron_hour": 8,  "cron_minute": 0,  "cron_day": 1,     "report_days": 30, "description": "Monthly report on the 1st at 8:00 AM"},
}

# ---------------------------------------------------------------------
# Retraining thresholds
# ---------------------------------------------------------------------
RETRAIN_LSTM_THRESHOLD = 96               # readings (~1 day at 15-min)
RETRAIN_ANOMALY_THRESHOLD = 96
RETRAIN_RL_EVERY_N = 3                    # retrain RL every Nth cycle
RETRAIN_RL_EPISODES = 200

# ---------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------
JWT_SECRET = os.getenv("JWT_SECRET", "campus-digital-twin-secret-change-in-production")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRY_HOURS = _get_int("JWT_EXPIRY_HOURS", 24)

USERS = {
    "admin": {
        "password": os.getenv("ADMIN_PASSWORD", "admin123"),
        "role": "admin",
        "name": os.getenv("ADMIN_NAME", "Administrator"),
    },
    "student": {
        "password": os.getenv("STUDENT_PASSWORD", "student123"),
        "role": "student",
        "name": os.getenv("STUDENT_NAME", "Student User"),
    },
}

# ---------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------
ENABLE_NOTIFICATIONS = _get_bool("ENABLE_NOTIFICATIONS", False)
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = _get_int("SMTP_PORT", 587)
ALERT_EMAIL_FROM = os.getenv("ALERT_EMAIL_FROM", "campus-twin@example.com")
ALERT_EMAIL_PASSWORD = os.getenv("ALERT_EMAIL_PASSWORD", "")
ALERT_EMAIL_TO = os.getenv("ALERT_EMAIL_TO", "admin@vit.ac.in")

# ---------------------------------------------------------------------
# Weather cache
# ---------------------------------------------------------------------
WEATHER_CACHE_TTL = 1800                  # 30 minutes

# ---------------------------------------------------------------------
# Period multipliers (for cost/carbon/reporting)
# ---------------------------------------------------------------------
PERIOD_MULTIPLIERS = {"daily": 1, "weekly": 7, "monthly": 30}
HISTORICAL_WINDOW_DAYS = 30

# ---------------------------------------------------------------------
# Heatmap thresholds
# ---------------------------------------------------------------------
HEATMAP_RED_THRESHOLD = 1.15
HEATMAP_GREEN_THRESHOLD = 0.85
