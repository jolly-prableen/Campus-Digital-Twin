"""
Campus Digital Twin — Predictive Maintenance
=============================================
Uses anomaly patterns, time-based heuristics, and equipment lifecycle data
to predict when building systems need maintenance before failure occurs.

Approach:
  1. Anomaly frequency analysis — rising anomaly rate = degrading equipment
  2. Seasonal patterns — monsoon stress on HVAC, summer peak load
  3. Equipment lifecycle tracking — age-based replacement recommendations
  4. Severity scoring — combined risk assessment per building/system

Usage:
    from app.api.maintenance import get_maintenance_schedule, get_building_maintenance
    schedule = get_maintenance_schedule()
    building = get_building_maintenance("TT")
"""

import os
import sqlite3
from datetime import datetime, timedelta

import numpy as np

from app.config import VALID_BUILDINGS

# ---------------------------------------------------------------------
# Equipment lifecycle constants (hours of operation, estimated)
# ---------------------------------------------------------------------
EQUIPMENT_LIFECYCLE_HOURS = {
    "hvac": 60000,        # ~8 years at 20h/day
    "lighting": 40000,    # ~5 years at 22h/day
    "pumps": 50000,       # ~7 years
    "panels": 80000,      # ~10 years
    "sensors": 30000,     # ~4 years
}

ANOMALY_THRESHOLD_WARNING = 3     # anomalies per week triggers warning
ANOMALY_THRESHOLD_CRITICAL = 8    # anomalies per week triggers critical
ANOMALY_WINDOW_DAYS = 7

DB_PATH = "data/campus_twin.db"


def _get_anomaly_frequency(building_id, days=ANOMALY_WINDOW_DAYS):
    """Count anomalies for a building over the last N days, broken down by meter type."""
    if not os.path.exists(DB_PATH):
        return {"electricity": 0, "water": 0, "total": 0}

    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.execute(
            "SELECT meter_type, COUNT(*) as cnt FROM detected_anomalies "
            "WHERE building_id = ? AND detected_at >= datetime('now', ?) "
            "GROUP BY meter_type",
            (building_id, f"-{days} days"),
        )
        rows = cursor.fetchall()
        elec = sum(cnt for mt, cnt in rows if mt == "electricity_kwh")
        water = sum(cnt for mt, cnt in rows if mt == "water_lpm")
        return {"electricity": elec, "water": water, "total": elec + water}
    except Exception:
        return {"electricity": 0, "water": 0, "total": 0}
    finally:
        conn.close()


def _get_anomaly_trend(building_id, weeks=4):
    """Get anomaly count per week for the last N weeks to detect increasing trends."""
    if not os.path.exists(DB_PATH):
        return []

    conn = sqlite3.connect(DB_PATH)
    trend = []
    try:
        for w in range(weeks):
            start_offset = (w + 1) * 7
            end_offset = w * 7
            cursor = conn.execute(
                "SELECT COUNT(*) FROM detected_anomalies "
                "WHERE building_id = ? "
                "AND detected_at >= datetime('now', ?) "
                "AND detected_at < datetime('now', ?)",
                (building_id, f"-{start_offset} days", f"-{end_offset} days"),
            )
            count = cursor.fetchone()[0]
            trend.append({"week": f"Week -{w + 1}" if w > 0 else "This week", "anomaly_count": count})
        trend.reverse()
    except Exception:
        trend = []
    finally:
        conn.close()
    return trend


def _assess_hvac_risk(building_id):
    """Assess HVAC maintenance risk based on anomaly patterns and seasonal stress."""
    anomalies = _get_anomaly_frequency(building_id)
    month = datetime.now().month

    if month in (6, 7, 8, 9):
        seasonal_risk = "high"
        seasonal_note = "Monsoon season: increased humidity stresses HVAC filters and coils"
    elif month in (3, 4, 5):
        seasonal_risk = "high"
        seasonal_note = "Peak summer: maximum HVAC load, increased wear on compressors"
    elif month in (11, 12, 1, 2):
        seasonal_risk = "low"
        seasonal_note = "Cool season: minimal HVAC usage, ideal for maintenance window"
    else:
        seasonal_risk = "moderate"
        seasonal_note = "Transitional season: moderate HVAC usage"

    elec_anomalies = anomalies["electricity"]
    if elec_anomalies >= ANOMALY_THRESHOLD_CRITICAL:
        risk = "critical"
        action = "Immediate HVAC inspection recommended. Anomaly rate suggests component degradation."
    elif elec_anomalies >= ANOMALY_THRESHOLD_WARNING:
        risk = "warning"
        action = "Schedule HVAC preventive maintenance within 2 weeks."
    elif seasonal_risk == "high":
        risk = "moderate"
        action = f"Preventive check before/during {seasonal_note.split(':')[0].lower()} season."
    else:
        risk = "low"
        action = "No immediate action needed. Continue routine maintenance schedule."

    return {
        "system": "HVAC",
        "risk_level": risk,
        "anomaly_count_week": elec_anomalies,
        "seasonal_risk": seasonal_risk,
        "seasonal_note": seasonal_note,
        "recommended_action": action,
        "estimated_hours_to_service": _estimate_hours_to_service(risk, seasonal_risk),
    }


def _assess_lighting_risk(building_id):
    """Assess lighting system risk based on electricity anomaly patterns."""
    anomalies = _get_anomaly_frequency(building_id)
    elec_anomalies = anomalies["electricity"]

    if elec_anomalies >= ANOMALY_THRESHOLD_CRITICAL:
        risk = "warning"
        action = "Check for lighting circuit anomalies — possible ballast or LED driver failures."
    elif elec_anomalies >= ANOMALY_THRESHOLD_WARNING:
        risk = "moderate"
        action = "Inspect high-traffic area lighting for flickering or uneven output."
    else:
        risk = "low"
        action = "No immediate concern. Next scheduled check in routine cycle."

    return {
        "system": "Lighting",
        "risk_level": risk,
        "anomaly_count_week": elec_anomalies,
        "recommended_action": action,
    }


def _assess_plumbing_risk(building_id):
    """Assess plumbing/water system risk based on water anomaly patterns."""
    anomalies = _get_anomaly_frequency(building_id)
    water_anomalies = anomalies["water"]

    if water_anomalies >= ANOMALY_THRESHOLD_CRITICAL:
        risk = "critical"
        action = "Immediate plumbing inspection. High water anomaly rate suggests leaks or pipe degradation."
    elif water_anomalies >= ANOMALY_THRESHOLD_WARNING:
        risk = "warning"
        action = "Schedule plumbing audit within 1 week. Check for hidden leaks."
    else:
        risk = "low"
        action = "Routine plumbing maintenance on schedule."

    return {
        "system": "Plumbing/Water",
        "risk_level": risk,
        "anomaly_count_week": water_anomalies,
        "recommended_action": action,
    }


def _estimate_hours_to_service(risk, seasonal_risk):
    """Estimate hours until service is needed based on risk levels."""
    base = {"low": 2000, "moderate": 800, "warning": 200, "critical": 24}
    hours = base.get(risk, 500)
    if seasonal_risk == "high":
        hours = int(hours * 0.6)
    return hours


def _risk_to_priority(risk):
    return {"critical": 1, "warning": 2, "moderate": 3, "low": 4}.get(risk, 5)


def _risk_color(risk):
    return {"critical": "red", "warning": "orange", "moderate": "yellow", "low": "green"}.get(risk, "gray")


def get_building_maintenance(building_id):
    """Get full maintenance assessment for a single building."""
    if building_id not in VALID_BUILDINGS:
        return {"status": "error", "message": f"Unknown building '{building_id}'"}

    hvac = _assess_hvac_risk(building_id)
    lighting = _assess_lighting_risk(building_id)
    plumbing = _assess_plumbing_risk(building_id)
    trend = _get_anomaly_trend(building_id)
    anomalies = _get_anomaly_frequency(building_id)

    systems = [hvac, lighting, plumbing]
    worst_risk = min(systems, key=lambda s: _risk_to_priority(s["risk_level"]))
    overall_risk = worst_risk["risk_level"]

    if overall_risk == "critical":
        summary = "Critical maintenance needed. One or more systems require immediate attention."
    elif overall_risk == "warning":
        summary = "Warning: elevated risk detected. Schedule preventive maintenance soon."
    elif overall_risk == "moderate":
        summary = "Moderate risk. Some systems showing early warning signs."
    else:
        summary = "All systems operating within normal parameters."

    return {
        "building_id": building_id,
        "overall_risk": overall_risk,
        "overall_risk_color": _risk_color(overall_risk),
        "summary": summary,
        "anomaly_frequency": anomalies,
        "anomaly_trend": trend,
        "systems": systems,
        "generated_at": datetime.now().isoformat(),
    }


def get_maintenance_schedule():
    """Get maintenance schedule for all buildings, ranked by priority."""
    results = []
    for bid in VALID_BUILDINGS:
        assessment = get_building_maintenance(bid)
        results.append(assessment)

    results.sort(key=lambda r: _risk_to_priority(r.get("overall_risk", "low")))

    critical_count = sum(1 for r in results if r.get("overall_risk") == "critical")
    warning_count = sum(1 for r in results if r.get("overall_risk") == "warning")

    return {
        "buildings": results,
        "summary": {
            "total_buildings": len(results),
            "critical": critical_count,
            "warning": warning_count,
            "moderate": sum(1 for r in results if r.get("overall_risk") == "moderate"),
            "low": sum(1 for r in results if r.get("overall_risk") == "low"),
        },
        "next_review_date": (datetime.now() + timedelta(days=7)).isoformat(),
        "generated_at": datetime.now().isoformat(),
    }
