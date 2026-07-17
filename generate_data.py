"""
Campus Digital Twin — Step 1: Synthetic Sensor Data Generator
================================================================
Generates realistic 15-minute electricity and water readings for
multiple campus buildings over several months.

Patterns modeled:
- Weekday occupancy curve (spikes ~9am and ~2pm, near-zero ~3am)
- Weekend low-usage days
- Exam week (higher baseline load, later "night study" usage)
- Public holidays (near-zero occupancy)
- Weather correlation (electricity rises with temperature via HVAC)
- Random anomaly spikes (for the anomaly-detection model later)

Output: data/sensor_readings.csv
Columns: timestamp, building_id, meter_type, value, temperature_c
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ---------------------------------------------------------------------
# CONFIG — tweak these to fit your workshop scope
# ---------------------------------------------------------------------
START_DATE = datetime(2026, 1, 1)
END_DATE = datetime(2026, 6, 30)
FREQ_MINUTES = 15

BUILDINGS = {
    "TT":    {"base_kwh": 10, "base_water_lpm": 12, "size": "large"},   # Technology Tower - academic, dense labs
    "SMV":   {"base_kwh": 9,  "base_water_lpm": 10, "size": "large"},   # SMV block - academic + auditoriums
    "SJT":   {"base_kwh": 11, "base_water_lpm": 14, "size": "large"},   # SJT - large academic block, many labs
    "PRP":   {"base_kwh": 6,  "base_water_lpm": 8,  "size": "medium"},  # PRP block - academic
    "MB":    {"base_kwh": 5,  "base_water_lpm": 7,  "size": "medium"},  # Men's Hostel Block
    "GDN":   {"base_kwh": 3,  "base_water_lpm": 5,  "size": "small"},   # Gents Diamond/Nostalgia hostel-ish block
    "CDMM":  {"base_kwh": 4,  "base_water_lpm": 20, "size": "medium"},  # CDMM - food court / mess-like water use
    "CBMR":  {"base_kwh": 7,  "base_water_lpm": 9,  "size": "medium"},  # CBMR - research block
}

# Exam weeks (inclusive date ranges) — higher load, later usage
EXAM_WEEKS = [
    (datetime(2026, 2, 16), datetime(2026, 2, 22)),
    (datetime(2026, 5, 4),  datetime(2026, 5, 10)),
]

# Public holidays — near-zero occupancy
HOLIDAYS = {
    datetime(2026, 1, 26).date(),
    datetime(2026, 3, 14).date(),
    datetime(2026, 4, 14).date(),
}

ANOMALY_PROBABILITY = 0.0015  # chance per reading of an injected anomaly

rng = np.random.default_rng(42)


def is_exam_week(dt):
    for start, end in EXAM_WEEKS:
        if start.date() <= dt.date() <= end.date():
            return True
    return False


def synthetic_temperature(dt):
    """Simple seasonal + daily temperature curve for Mumbai-like climate (deg C)."""
    day_of_year = dt.timetuple().tm_yday
    seasonal = 27 + 6 * np.sin(2 * np.pi * (day_of_year - 60) / 365)  # peak ~May
    daily = 3 * np.sin(2 * np.pi * (dt.hour - 6) / 24)  # warmer midday
    noise = rng.normal(0, 0.6)
    return round(seasonal + daily + noise, 1)


def occupancy_factor(dt, building_size):
    """Returns a 0-1ish multiplier representing how 'busy' the building is."""
    hour = dt.hour + dt.minute / 60
    weekday = dt.weekday()  # 0=Mon ... 6=Sun
    is_weekend = weekday >= 5
    is_holiday = dt.date() in HOLIDAYS

    if is_holiday:
        return 0.05 + rng.normal(0, 0.01)

    # Base daily curve: two peaks at 9am and 2pm, near-zero at 3am
    morning_peak = np.exp(-((hour - 9) ** 2) / (2 * 2.2 ** 2))
    afternoon_peak = np.exp(-((hour - 14) ** 2) / (2 * 2.5 ** 2))
    night_floor = 0.05
    curve = night_floor + 0.9 * morning_peak + 0.75 * afternoon_peak

    if is_weekend:
        curve *= 0.35  # much quieter on weekends

    if is_exam_week(dt):
        # Higher baseline all day + a "late night study" bump around 10pm-1am
        curve = curve * 1.25 + 0.25
        late_night = np.exp(-((hour - 23) % 24) ** 2 / (2 * 2 ** 2))
        curve += 0.3 * late_night

    return max(0.02, curve)


def generate_readings():
    timestamps = pd.date_range(START_DATE, END_DATE, freq=f"{FREQ_MINUTES}min")
    rows = []

    for dt in timestamps:
        temp = synthetic_temperature(dt)
        for building_id, props in BUILDINGS.items():
            occ = occupancy_factor(dt, props["size"])

            # Electricity: base load + occupancy-driven load + HVAC (temperature-driven)
            hvac_load = max(0, (temp - 24)) * 0.35 * occ
            electricity = (
                props["base_kwh"] * 0.3          # always-on baseline (fridges, servers, corridor lights)
                + props["base_kwh"] * occ * 1.4   # occupancy-driven lighting/equipment
                + hvac_load
                + rng.normal(0, 0.3)
            )
            electricity = max(0.1, electricity)

            # Water: mostly occupancy-driven, small constant leakage baseline
            water = (
                props["base_water_lpm"] * occ * 1.1
                + 0.5  # baseline leakage/tank top-up
                + rng.normal(0, 0.4)
            )
            water = max(0.0, water)

            # Inject anomalies (e.g. equipment left on, leak, midnight spike)
            elec_anomaly = 0
            water_anomaly = 0
            if rng.random() < ANOMALY_PROBABILITY:
                if rng.random() < 0.5:
                    electricity *= rng.uniform(2.5, 4.0)  # power spike
                    elec_anomaly = 1
                else:
                    water *= rng.uniform(3.0, 6.0)        # leak spike
                    water_anomaly = 1

            rows.append((dt, building_id, "electricity_kwh", round(electricity, 3), temp, elec_anomaly))
            rows.append((dt, building_id, "water_lpm", round(water, 3), temp, water_anomaly))

    df = pd.DataFrame(rows, columns=["timestamp", "building_id", "meter_type", "value", "temperature_c", "is_anomaly"])
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    print("Generating synthetic sensor data...")
    df = generate_readings()
    out_path = "data/sensor_readings.csv"
    df.to_csv(out_path, index=False)
    print(f"Done. {len(df):,} rows written to {out_path}")
    print("\nSample:")
    print(df.head(10).to_string(index=False))
    print(f"\nDate range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Buildings: {list(BUILDINGS.keys())}")
