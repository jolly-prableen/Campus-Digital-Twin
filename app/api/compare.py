"""
Campus Digital Twin — Building Comparison Analytics
====================================================
Side-by-side comparison of two or more buildings, normalized by
area and occupancy where applicable. Provides fair, apples-to-apples
efficiency comparisons across differently-sized buildings.

Usage:
    from app.api.compare import app.api.compare_buildings, get_efficiency_ranking
    result = compare_buildings("TT", "SJT", period="weekly")
    ranking = get_efficiency_ranking(days=7)
"""

import os
import numpy as np
import pandas as pd

from app.ml.whatif import (
    get_baseline_forecast,
    ELECTRICITY_TARIFF_INR_PER_KWH,
    GRID_EMISSION_FACTOR_KG_PER_KWH,
    VALID_BUILDINGS,
)
from app.ml.lstm_common import load_series
from app.ml.cost_carbon import _get_historical_daily_average, _get_period_totals

# ---------------------------------------------------------------------
# Building metadata for normalization (estimated, documented assumptions)
# ---------------------------------------------------------------------
BUILDING_METADATA = {
    "TT": {"name": "Technology Tower", "area_sqft": 120000, "floors": 6, "occupancy": 2000,
           "type": "academic"},
    "SMV": {"name": "Silver Jubilee Tower", "area_sqft": 90000, "floors": 5, "occupancy": 1500,
            "type": "academic"},
    "SJT": {"name": "Silver Jubilee Tower (SJT)", "area_sqft": 100000, "floors": 5, "occupancy": 1800,
            "type": "academic"},
    "PRP": {"name": "Periyar Building", "area_sqft": 80000, "floors": 4, "occupancy": 1200,
            "type": "academic"},
    "MB": {"name": "Main Building", "area_sqft": 150000, "floors": 4, "occupancy": 3000,
           "type": "admin"},
    "GDN": {"name": "Gandhi Block", "area_sqft": 60000, "floors": 3, "occupancy": 800,
            "type": "lab"},
    "CDMM": {"name": "Centre for Disaster Mitigation", "area_sqft": 70000, "floors": 3, "occupancy": 600,
             "type": "research"},
    "CBMR": {"name": "Centre for Bio Medical Research", "area_sqft": 65000, "floors": 3, "occupancy": 500,
             "type": "research"},
}


def _get_building_stats(building_id, days=7):
    """Get key stats for one building over a period."""
    elec = _get_period_totals(building_id, "electricity_kwh", days, offset_days=0)
    if elec is None:
        return None

    meta = BUILDING_METADATA.get(building_id, {})
    area = meta.get("area_sqft", 100000)
    occupancy = meta.get("occupancy", 1000)

    cost = elec * ELECTRICITY_TARIFF_INR_PER_KWH
    co2 = elec * GRID_EMISSION_FACTOR_KG_PER_KWH

    daily_avg = elec / days if days > 0 else 0
    per_sqft = elec / area if area > 0 else 0
    per_person = elec / occupancy if occupancy > 0 else 0

    hist_avg = _get_historical_daily_average(building_id, "electricity_kwh")

    return {
        "building_id": building_id,
        "name": meta.get("name", building_id),
        "type": meta.get("type", "unknown"),
        "area_sqft": area,
        "occupancy": occupancy,
        "period_days": days,
        "total_kwh": round(elec, 2),
        "daily_avg_kwh": round(daily_avg, 2),
        "cost_inr": round(cost, 2),
        "co2_kg": round(co2, 2),
        "kwh_per_sqft": round(per_sqft, 4),
        "kwh_per_person": round(per_person, 4),
        "kwh_per_sqft_per_day": round(per_sqft / days, 6) if days > 0 else 0,
        "kwh_per_person_per_day": round(per_person / days, 6) if days > 0 else 0,
        "hist_daily_avg_kwh": round(hist_avg, 2),
    }


def compare_buildings(building_a, building_b, days=7):
    """Side-by-side comparison of two buildings.
    Returns metrics, normalized efficiency, and a verdict."""
    if building_a not in VALID_BUILDINGS:
        return {"status": "error", "message": f"Unknown building '{building_a}'"}
    if building_b not in VALID_BUILDINGS:
        return {"status": "error", "message": f"Unknown building '{building_b}'"}

    stats_a = _get_building_stats(building_a, days)
    stats_b = _get_building_stats(building_b, days)

    if not stats_a:
        return {"status": "error", "message": f"No data for '{building_a}'"}
    if not stats_b:
        return {"status": "error", "message": f"No data for '{building_b}'"}

    # Efficiency comparison: lower kwh_per_sqft_per_day is better
    eff_a = stats_a["kwh_per_sqft_per_day"]
    eff_b = stats_b["kwh_per_sqft_per_day"]

    if eff_a > 0 and eff_b > 0:
        ratio = eff_a / eff_b
        if ratio < 0.95:
            more_efficient = building_a
            less_efficient = building_b
        elif ratio > 1.05:
            more_efficient = building_b
            less_efficient = building_a
        else:
            more_efficient = "tied"
            less_efficient = "tied"
    else:
        more_efficient = "unknown"
        less_efficient = "unknown"

    cost_diff = stats_a["cost_inr"] - stats_b["cost_inr"]
    co2_diff = stats_a["co2_kg"] - stats_b["co2_kg"]

    potential_saving_kwh = max(0, max(eff_a, eff_b) - min(eff_a, eff_b)) * min(
        stats_a["area_sqft"], stats_b["area_sqft"])
    potential_saving_inr = potential_saving_kwh * ELECTRICITY_TARIFF_INR_PER_KWH

    return {
        "status": "ok",
        "period_days": days,
        "building_a": stats_a,
        "building_b": stats_b,
        "comparison": {
            "more_efficient": more_efficient,
            "less_efficient": less_efficient,
            "cost_difference_inr": round(cost_diff, 2),
            "co2_difference_kg": round(co2_diff, 2),
            "efficiency_ratio_a_to_b": round(eff_a / eff_b, 3) if eff_b > 0 else None,
            "potential_saving_kwh_if_aligned": round(potential_saving_kwh, 2),
            "potential_saving_inr_if_aligned": round(potential_saving_inr, 2),
        },
        "normalized_metrics": {
            "kwh_per_sqft_per_day": {
                building_a: stats_a["kwh_per_sqft_per_day"],
                building_b: stats_b["kwh_per_sqft_per_day"],
            },
            "kwh_per_person_per_day": {
                building_a: stats_a["kwh_per_person_per_day"],
                building_b: stats_b["kwh_per_person_per_day"],
            },
        },
    }


def get_efficiency_ranking(days=7):
    """Rank all buildings by energy efficiency (kWh per sqft per day).
    Normalized ranking that is fair across different building sizes."""
    rows = []
    for bid in VALID_BUILDINGS:
        stats = _get_building_stats(bid, days)
        if stats:
            rows.append(stats)

    if not rows:
        return {"status": "error", "message": "No building data available"}

    rows.sort(key=lambda r: r["kwh_per_sqft_per_day"])

    for i, row in enumerate(rows, 1):
        row["efficiency_rank"] = i

    best = rows[0]
    worst = rows[-1]

    return {
        "status": "ok",
        "period_days": days,
        "ranking": rows,
        "summary": {
            "most_efficient": {
                "building_id": best["building_id"],
                "kwh_per_sqft_per_day": best["kwh_per_sqft_per_day"],
            },
            "least_efficient": {
                "building_id": worst["building_id"],
                "kwh_per_sqft_per_day": worst["kwh_per_sqft_per_day"],
            },
            "efficiency_spread": round(worst["kwh_per_sqft_per_day"] - best["kwh_per_sqft_per_day"], 6),
            "campus_avg_kwh_per_sqft_per_day": round(
                np.mean([r["kwh_per_sqft_per_day"] for r in rows]), 6),
        },
        "building_metadata": BUILDING_METADATA,
    }


def compare_multi(building_ids=None, days=7):
    """Compare 3+ buildings at once, returning a matrix of pairwise efficiency differences."""
    if building_ids is None:
        building_ids = VALID_BUILDINGS

    invalid = [b for b in building_ids if b not in VALID_BUILDINGS]
    if invalid:
        return {"status": "error", "message": f"Unknown buildings: {invalid}"}

    stats = {}
    for bid in building_ids:
        s = _get_building_stats(bid, days)
        if s:
            stats[bid] = s

    if len(stats) < 2:
        return {"status": "error", "message": "Need at least 2 buildings with data"}

    # Pairwise comparison matrix
    ids = list(stats.keys())
    matrix = {}
    for i, a in enumerate(ids):
        matrix[a] = {}
        for j, b in enumerate(ids):
            if i == j:
                matrix[a][b] = 1.0
            else:
                eff_a = stats[a]["kwh_per_sqft_per_day"]
                eff_b = stats[b]["kwh_per_sqft_per_day"]
                matrix[a][b] = round(eff_a / eff_b, 3) if eff_b > 0 else None

    total_kwh = sum(s["total_kwh"] for s in stats.values())
    total_cost = sum(s["cost_inr"] for s in stats.values())
    total_co2 = sum(s["co2_kg"] for s in stats.values())

    return {
        "status": "ok",
        "period_days": days,
        "buildings_compared": len(stats),
        "building_stats": stats,
        "efficiency_matrix": matrix,
        "campus_totals": {
            "total_kwh": round(total_kwh, 2),
            "total_cost_inr": round(total_cost, 2),
            "total_co2_kg": round(total_co2, 2),
        },
        "note": "Efficiency matrix values < 1.0 mean the row building is more efficient than the column building.",
    }
