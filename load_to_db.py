"""
Campus Digital Twin — Step 2a: Load data into SQLite
=======================================================
Takes the flat CSV from generate_data.py and loads it into a SQLite
database with a proper schema and indexes, so later steps (model
training, FastAPI backend) can query fast instead of loading the
whole CSV into memory every time.

Output: data/campus_twin.db
Table: readings(timestamp, building_id, meter_type, value, temperature_c)
"""

import sqlite3
import pandas as pd
import os

CSV_PATH = "data/sensor_readings.csv"
DB_PATH = "data/campus_twin.db"


def load_csv_to_sqlite():
    print(f"Reading {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    print(f"Loaded {len(df):,} rows into memory")

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    print("Writing to SQLite (this may take a moment for large CSVs)...")
    df.to_sql("readings", conn, if_exists="replace", index=False, chunksize=50_000)

    # Indexes make building/time-range queries fast
    cur = conn.cursor()
    cur.execute("CREATE INDEX IF NOT EXISTS idx_building_meter ON readings(building_id, meter_type)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON readings(timestamp)")
    conn.commit()

    # Sanity check query
    cur.execute("SELECT building_id, meter_type, COUNT(*) FROM readings GROUP BY building_id, meter_type")
    print("\nRows per building/meter_type:")
    for row in cur.fetchall():
        print(f"  {row[0]:8s} {row[1]:18s} {row[2]:,}")

    conn.close()
    print(f"\nDone. Database written to {DB_PATH}")


# ---------------------------------------------------------------------
# Single-row insert — used by kafka_consumer.py for live ingestion
# ---------------------------------------------------------------------
def insert_single_reading(row_dict: dict):
    """Insert one reading dict into the readings table."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO readings (timestamp, building_id, meter_type, value, temperature_c, is_anomaly) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            str(row_dict["timestamp"]),
            row_dict["building_id"],
            row_dict["meter_type"],
            row_dict["value"],
            row_dict["temperature_c"],
            row_dict.get("is_anomaly", 0),
        ),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------
# Detected anomalies table — stores live anomaly flags from the stream
# ---------------------------------------------------------------------
def _ensure_anomalies_table():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS detected_anomalies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            building_id TEXT,
            meter_type TEXT,
            timestamp TEXT,
            value REAL,
            confidence REAL,
            detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_da_timestamp ON detected_anomalies(timestamp)")
    conn.commit()
    conn.close()


def log_detected_anomaly(building_id: str, meter_type: str, timestamp, value: float, confidence: float):
    """Persist a live-detected anomaly so /live/anomalies can query it."""
    _ensure_anomalies_table()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO detected_anomalies (building_id, meter_type, timestamp, value, confidence) "
        "VALUES (?, ?, ?, ?, ?)",
        (building_id, meter_type, str(timestamp), value, confidence),
    )
    conn.commit()
    conn.close()


def get_latest_readings(building_id: str = None, limit: int = 50) -> pd.DataFrame:
    """Return the most recent readings, optionally filtered by building."""
    conn = sqlite3.connect(DB_PATH)
    if building_id:
        query = (
            "SELECT * FROM readings WHERE building_id = ? "
            "ORDER BY timestamp DESC LIMIT ?"
        )
        df = pd.read_sql(query, conn, params=(building_id, limit), parse_dates=["timestamp"])
    else:
        query = "SELECT * FROM readings ORDER BY timestamp DESC LIMIT ?"
        df = pd.read_sql(query, conn, params=(limit,), parse_dates=["timestamp"])
    conn.close()
    return df


def get_recent_detected_anomalies(limit: int = 20) -> pd.DataFrame:
    """Return the most recent live-detected anomalies."""
    _ensure_anomalies_table()
    conn = sqlite3.connect(DB_PATH)
    query = "SELECT * FROM detected_anomalies ORDER BY detected_at DESC LIMIT ?"
    df = pd.read_sql(query, conn, params=(limit,), parse_dates=["timestamp", "detected_at"])
    conn.close()
    return df


def example_query():
    """Shows how to pull data back out for a specific building."""
    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT timestamp, value, temperature_c
        FROM readings
        WHERE building_id = 'TT' AND meter_type = 'electricity_kwh'
        ORDER BY timestamp
        LIMIT 5
    """
    df = pd.read_sql(query, conn, parse_dates=["timestamp"])
    conn.close() 
    print("\nExample query result (TT electricity, first 5 rows):")
    print(df.to_string(index=False))


if __name__ == "__main__":
    load_csv_to_sqlite()
    example_query()
