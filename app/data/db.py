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

from app.config import DB_PATH, CSV_PATH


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


# ---------------------------------------------------------------------
# Alert history — paginated + filtered queries
# ---------------------------------------------------------------------
def get_alert_history(
    building_id: str = None,
    meter_type: str = None,
    start_date: str = None,
    end_date: str = None,
    page: int = 1,
    per_page: int = 50,
) -> dict:
    """Paginated alert history with optional filters. Returns dict with
    summary stats + alerts list."""
    _ensure_anomalies_table()
    conn = sqlite3.connect(DB_PATH)

    where_clauses = []
    params = []

    if building_id:
        where_clauses.append("building_id = ?")
        params.append(building_id)
    if meter_type:
        where_clauses.append("meter_type = ?")
        params.append(meter_type)
    if start_date:
        where_clauses.append("timestamp >= ?")
        params.append(start_date)
    if end_date:
        where_clauses.append("timestamp <= ?")
        params.append(end_date)

    where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    # Total count
    count_query = f"SELECT COUNT(*) FROM detected_anomalies{where_sql}"
    total = conn.execute(count_query, params).fetchone()[0]

    # Summary stats
    summary_query = f"""
        SELECT COUNT(*) as total,
               AVG(confidence) as avg_confidence,
               building_id as most_affected_building,
               meter_type as most_affected_meter
        FROM detected_anomalies{where_sql}
        GROUP BY building_id, meter_type
        ORDER BY COUNT(*) DESC
        LIMIT 1
    """
    summary_row = conn.execute(summary_query, params).fetchone()
    if summary_row and summary_row[0]:
        summary = {
            "total_anomalies": total,
            "avg_confidence": round(summary_row[1], 4) if summary_row[1] else 0,
            "most_affected_building": summary_row[2],
            "most_affected_meter": summary_row[3],
        }
    else:
        summary = {
            "total_anomalies": total,
            "avg_confidence": 0,
            "most_affected_building": None,
            "most_affected_meter": None,
        }

    # Paginated results
    offset = (page - 1) * per_page
    data_query = f"SELECT * FROM detected_anomalies{where_sql} ORDER BY detected_at DESC LIMIT ? OFFSET ?"
    df = pd.read_sql(data_query, conn, params=params + [per_page, offset], parse_dates=["timestamp", "detected_at"])
    conn.close()

    return {
        "total": total,
        "page": page,
        "per_page": per_page,
        "summary": summary,
        "alerts": df.to_dict(orient="records"),
    }


def get_alert_summary(days: int = 30) -> list:
    """Anomaly count per building for the last N days."""
    _ensure_anomalies_table()
    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT building_id,
               COUNT(*) as total_anomalies,
               SUM(CASE WHEN meter_type = 'electricity_kwh' THEN 1 ELSE 0 END) as electricity_anomalies,
               SUM(CASE WHEN meter_type = 'water_lpm' THEN 1 ELSE 0 END) as water_anomalies,
               AVG(confidence) as avg_confidence
        FROM detected_anomalies
        WHERE detected_at >= datetime('now', ?)
        GROUP BY building_id
        ORDER BY total_anomalies DESC
    """
    df = pd.read_sql(query, conn, params=(f"-{days} days",))
    conn.close()

    result = df.to_dict(orient="records")
    for row in result:
        row["avg_confidence"] = round(row["avg_confidence"], 4) if row["avg_confidence"] else 0
    return result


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
