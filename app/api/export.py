"""
Campus Digital Twin — Data Export
==================================
Provides CSV and Excel export of sensor readings, anomaly logs, and
building summaries. Supports time-range filtering and building selection.

Usage:
    from app.api.export import export_readings_csv, export_readings_excel, export_summary
"""

import os
import io
import sqlite3
from datetime import datetime, timedelta

import pandas as pd

from app.config import VALID_BUILDINGS

DB_PATH = "data/campus_twin.db"
EXPORT_DIR = "data/exports"


def _get_readings_df(building_id=None, meter_type=None, start_date=None,
                     end_date=None, limit=10000):
    """Query readings from SQLite with optional filters."""
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()

    conn = sqlite3.connect(DB_PATH)
    where = []
    params = []

    if building_id:
        where.append("building_id = ?")
        params.append(building_id)
    if meter_type:
        where.append("meter_type = ?")
        params.append(meter_type)
    if start_date:
        where.append("timestamp >= ?")
        params.append(start_date)
    if end_date:
        where.append("timestamp <= ?")
        params.append(end_date)

    where_sql = (" WHERE " + " AND ".join(where)) if where else ""
    query = f"SELECT * FROM readings{where_sql} ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)

    df = pd.read_sql(query, conn, params=params, parse_dates=["timestamp"])
    conn.close()
    return df


def _get_anomalies_df(building_id=None, meter_type=None, start_date=None,
                      end_date=None, limit=5000):
    """Query detected anomalies from SQLite with optional filters."""
    anomalies_path = "data/campus_twin.db"
    if not os.path.exists(anomalies_path):
        return pd.DataFrame()

    conn = sqlite3.connect(anomalies_path)
    where = []
    params = []

    if building_id:
        where.append("building_id = ?")
        params.append(building_id)
    if meter_type:
        where.append("meter_type = ?")
        params.append(meter_type)
    if start_date:
        where.append("timestamp >= ?")
        params.append(start_date)
    if end_date:
        where.append("timestamp <= ?")
        params.append(end_date)

    where_sql = (" WHERE " + " AND ".join(where)) if where else ""
    query = f"SELECT * FROM detected_anomalies{where_sql} ORDER BY detected_at DESC LIMIT ?"
    params.append(limit)

    try:
        df = pd.read_sql(query, conn, params=params, parse_dates=["timestamp", "detected_at"])
    except Exception:
        df = pd.DataFrame()
    conn.close()
    return df


def export_readings_csv(building_id=None, meter_type=None, start_date=None,
                        end_date=None, limit=10000):
    """Export sensor readings as CSV string.
    Returns the CSV content as a string for direct download."""
    df = _get_readings_df(building_id, meter_type, start_date, end_date, limit)
    if df.empty:
        return {"status": "empty", "csv": "", "row_count": 0}

    csv_content = df.to_csv(index=False)
    return {
        "status": "ok",
        "csv": csv_content,
        "row_count": len(df),
        "columns": list(df.columns),
    }


def export_readings_file(building_id=None, meter_type=None, start_date=None,
                         end_date=None, limit=10000):
    """Export sensor readings and save to a file. Returns file path."""
    os.makedirs(EXPORT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    building_part = building_id or "all"
    filename = f"readings_{building_part}_{timestamp}.csv"
    file_path = os.path.join(EXPORT_DIR, filename)

    result = export_readings_csv(building_id, meter_type, start_date, end_date, limit)
    if result["status"] == "empty":
        return None

    with open(file_path, "w") as f:
        f.write(result["csv"])

    return {
        "file_path": file_path,
        "filename": filename,
        "row_count": result["row_count"],
        "file_size_bytes": os.path.getsize(file_path),
    }


def export_anomalies_csv(building_id=None, meter_type=None, start_date=None,
                         end_date=None, limit=5000):
    """Export anomaly records as CSV string."""
    df = _get_anomalies_df(building_id, meter_type, start_date, end_date, limit)
    if df.empty:
        return {"status": "empty", "csv": "", "row_count": 0}

    csv_content = df.to_csv(index=False)
    return {
        "status": "ok",
        "csv": csv_content,
        "row_count": len(df),
        "columns": list(df.columns),
    }


def export_readings_excel(building_id=None, meter_type=None, start_date=None,
                          end_date=None, limit=10000):
    """Export readings as Excel (.xlsx) binary content.
    Returns bytes for direct download via FileResponse."""
    df = _get_readings_df(building_id, meter_type, start_date, end_date, limit)
    if df.empty:
        return None

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Readings")

        if "building_id" in df.columns:
            summary = df.groupby("building_id").agg(
                reading_count=("value", "count"),
                mean_value=("value", "mean"),
                min_value=("value", "min"),
                max_value=("value", "max"),
            ).round(3)
            summary.to_excel(writer, sheet_name="Summary")

    buffer.seek(0)
    return buffer


def export_summary(building_id=None, days=30):
    """Generate a statistical summary of readings for export."""
    start_date = (datetime.now() - timedelta(days=days)).isoformat()
    df = _get_readings_df(building_id=building_id, start_date=start_date, limit=100000)

    if df.empty:
        return {"status": "empty", "message": "No readings found for the specified filters"}

    if "building_id" in df.columns and "meter_type" in df.columns:
        grouped = df.groupby(["building_id", "meter_type"]).agg(
            reading_count=("value", "count"),
            mean_value=("value", "mean"),
            std_value=("value", "std"),
            min_value=("value", "min"),
            max_value=("value", "max"),
            median_value=("value", "median"),
        ).round(3)
        summary_rows = grouped.reset_index().to_dict(orient="records")
    else:
        summary_rows = []

    anomalies_df = _get_anomalies_df(building_id=building_id, start_date=start_date)
    anomaly_count = len(anomalies_df) if not anomalies_df.empty else 0

    return {
        "status": "ok",
        "period_days": days,
        "building_filter": building_id,
        "total_readings": len(df),
        "total_anomalies": anomaly_count,
        "buildings_included": list(df["building_id"].unique()) if "building_id" in df.columns else [],
        "meter_types": list(df["meter_type"].unique()) if "meter_type" in df.columns else [],
        "summary_by_building_meter": summary_rows,
        "generated_at": datetime.now().isoformat(),
    }


def export_weather_csv(weather_data):
    """Export weather forecast data as CSV string."""
    hourly = weather_data.get("hourly", [])
    if not hourly:
        return {"status": "empty", "csv": "", "row_count": 0}

    df = pd.DataFrame(hourly)
    csv_content = df.to_csv(index=False)
    return {
        "status": "ok",
        "csv": csv_content,
        "row_count": len(df),
        "columns": list(df.columns),
    }
