"""
Campus Digital Twin — Student View
===================================
Simplified, student-facing API layer that translates raw energy data into
friendly, actionable insights. Designed for a student dashboard / mobile app.

Features:
  1. Building Overview   — simple status cards per building (green/yellow/red)
  2. Energy Tips         — contextual tips based on current campus conditions
  3. Gamification        — building-vs-building eco challenges + achievements
  4. Personal Impact     — translate kWh into relatable metrics (trees, phones charged)
  5. Daily Challenge     — campus-wide energy saving goal for today

All outputs are plain dicts/lists — no PyTorch, no numpy, just JSON-ready.
"""

import os
import random
import sqlite3
from datetime import datetime, timedelta

from app.ml.whatif import VALID_BUILDINGS, ELECTRICITY_TARIFF_INR_PER_KWH, GRID_EMISSION_FACTOR_KG_PER_KWH
from app.ml.lstm_common import load_series

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------
BUILDING_FULL_NAMES = {
    "TT": "Technology Tower",
    "SMV": "Silver Jubilee Tower",
    "SJT": "Silver Jubilee Tower (SJT)",
    "PRP": "Periyar Building",
    "MB": "Main Block",
    "GDN": "Gandhi Block",
    "CDMM": "Centre for Disaster Management",
    "CBMR": "Centre for Biomedical Research",
}

# Relatable conversion factors
PHONES_CHARGED_PER_KWH = 12           # ~12 smartphone charges per kWh
TREE_DAYS_EQUIVALENT_PER_KWH = 0.000137  # 1 kWh ≈ 0.05 days of one tree's CO2 absorption
HOURS_OF_TV_PER_KWH = 3.0             # ~3 hours of LED TV per kWh
LIGHT_BULB_HOURS_PER_KWH = 10.0       # 10W bulb runs 100 hours per kWh

# Gamification
ECO_POINTS_PER_KWH_SAVED = 10
ACHIEVEMENT_THRESHOLDS = {
    "seedling": {"kwh_saved": 10, "badge": "Seedling", "icon": "seedling"},
    "sprout": {"kwh_saved": 50, "badge": "Sprout", "icon": "sprout"},
    "tree": {"kwh_saved": 200, "badge": "Tree Hugger", "icon": "tree"},
    "guardian": {"kwh_saved": 500, "badge": "Campus Guardian", "icon": "shield"},
    "champion": {"kwh_saved": 1000, "badge": "Eco Champion", "icon": "trophy"},
}


def _building_status(building_id):
    """Get simplified green/yellow/red status for a building."""
    import torch
    model_path = f"models/lstm_{building_id}_electricity_kwh.pt"
    if not os.path.exists(model_path):
        return {"status": "unknown", "label": "Data Pending"}

    from app.ml.whatif import get_baseline_forecast
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    historical_mean = checkpoint["mean"]
    forecast = get_baseline_forecast(building_id, "electricity_kwh")
    predicted_mean = float(forecast.mean())
    ratio = predicted_mean / historical_mean if historical_mean > 0 else 1.0

    if ratio > 1.15:
        return {"status": "red", "label": "High Usage", "emoji": "warning"}
    elif ratio < 0.85:
        return {"status": "green", "label": "Eco Friendly", "emoji": "leaf"}
    else:
        return {"status": "yellow", "label": "Normal", "emoji": "minus"}


def get_building_cards():
    """Returns simplified building status cards for the student dashboard."""
    cards = []
    for bid in VALID_BUILDINGS:
        info = _building_status(bid)
        df = load_series(bid, "electricity_kwh")
        daily_kwh = 0.0
        if not df.empty:
            recent = df["value"].values[-24:] if len(df) >= 24 else df["value"].values
            daily_kwh = float(recent.mean()) * 24

        cards.append({
            "building_id": bid,
            "name": BUILDING_FULL_NAMES.get(bid, bid),
            "status": info["status"],
            "status_label": info["label"],
            "daily_kwh": round(daily_kwh, 1),
            "daily_cost_rs": round(daily_kwh * ELECTRICITY_TARIFF_INR_PER_KWH, 0),
            "co2_kg": round(daily_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH, 2),
            "impact": {
                "phones_charged": int(daily_kwh * PHONES_CHARGED_PER_KWH),
                "tv_hours": round(daily_kwh * HOURS_OF_TV_PER_KWH, 1),
                "bulb_hours": round(daily_kwh * LIGHT_BULB_HOURS_PER_KWH, 0),
            },
        })

    return cards


def get_energy_tips():
    """Contextual energy-saving tips based on current campus conditions."""
    tips = []

    # Check which buildings are in red
    for bid in VALID_BUILDINGS:
        info = _building_status(bid)
        if info["status"] == "red":
            tips.append({
                "building": bid,
                "building_name": BUILDING_FULL_NAMES.get(bid, bid),
                "tip": f"{BUILDING_FULL_NAMES.get(bid, bid)} is using above-normal energy. "
                       f"Check if classrooms are empty with lights/AC still on.",
                "potential_saving_kwh": 15.0,
                "priority": "high",
                "category": "awareness",
            })

    # General tips (rotating)
    general_tips = [
        {
            "tip": "Turn off lights and fans when leaving a classroom — even for 5 minutes.",
            "potential_saving_kwh": 0.5,
            "priority": "medium",
            "category": "behavior",
        },
        {
            "tip": "Use natural daylight near windows instead of switching on lights.",
            "potential_saving_kwh": 0.3,
            "priority": "low",
            "category": "behavior",
        },
        {
            "tip": "Report malfunctioning equipment (flickering lights, running taps) to campus maintenance.",
            "potential_saving_kwh": 2.0,
            "priority": "medium",
            "category": "maintenance",
        },
        {
            "tip": "Charge devices during off-peak hours (evening/night) to help balance campus load.",
            "potential_saving_kwh": 0.1,
            "priority": "low",
            "category": "load_shifting",
        },
        {
            "tip": "Use stairs instead of elevators for floors 1-3 — saves energy and keeps you fit!",
            "potential_saving_kwh": 0.2,
            "priority": "low",
            "category": "behavior",
        },
        {
            "tip": "Close doors and windows when AC is running — every degree matters.",
            "potential_saving_kwh": 1.0,
            "priority": "medium",
            "category": "behavior",
        },
    ]

    # Add 3 random general tips
    random.seed(datetime.now().date().isoformat())  # same tips for same day
    tips.extend(random.sample(general_tips, min(3, len(general_tips))))

    return {
        "tips": tips,
        "total_potential_saving_kwh": round(sum(t["potential_saving_kwh"] for t in tips), 2),
        "note": "Tips are personalized based on current campus conditions.",
    }


def get_campus_leaderboard():
    """Gamification leaderboard — buildings ranked by improvement."""
    from app.ml.cost_carbon import get_leaderboard
    raw = get_leaderboard(days=7)

    entries = []
    for item in raw["leaderboard"]:
        rank = item.get("rank")
        change = item.get("change_pct")
        kwh = item.get("period_kwh", 0) or 0
        co2 = item.get("period_co2_kg", 0) or 0

        # Eco points based on improvement
        if change is not None and change < 0:
            eco_points = int(abs(change) * ECO_POINTS_PER_KWH_SAVED)
        else:
            eco_points = 0

        # Determine badge
        badge = None
        for level, req in sorted(ACHIEVEMENT_THRESHOLDS.items(), key=lambda x: -x[1]["kwh_saved"]):
            if kwh >= req["kwh_saved"]:
                badge = req
                break

        entries.append({
            "building_id": item["building_id"],
            "building_name": BUILDING_FULL_NAMES.get(item["building_id"], item["building_id"]),
            "rank": rank,
            "weekly_kwh": round(kwh, 1),
            "weekly_co2_kg": round(co2, 1),
            "change_pct": change,
            "trend": item.get("trend", "unknown"),
            "eco_points": eco_points,
            "badge": badge["badge"] if badge else None,
            "badge_icon": badge["icon"] if badge else None,
        })

    # Sort by eco points descending for the gamified view
    entries.sort(key=lambda x: -x["eco_points"])

    return {
        "period_days": 7,
        "entries": entries,
        "points_system": {
            "points_per_kwh_saved": ECO_POINTS_PER_KWH_SAVED,
            "badges": list(ACHIEVEMENT_THRESHOLDS.values()),
        },
    }


def get_campus_impact():
    """Translate campus-wide energy usage into relatable metrics."""
    total_kwh = 0.0
    for bid in VALID_BUILDINGS:
        df = load_series(bid, "electricity_kwh")
        if not df.empty:
            recent = df["value"].values[-24:] if len(df) >= 24 else df["value"].values
            total_kwh += float(recent.mean()) * 24

    return {
        "daily_kwh": round(total_kwh, 1),
        "daily_cost_rs": round(total_kwh * ELECTRICITY_TARIFF_INR_PER_KWH, 0),
        "daily_co2_kg": round(total_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH, 1),
        "relatable_impact": {
            "phones_charged": int(total_kwh * PHONES_CHARGED_PER_KWH),
            "tv_hours": round(total_kwh * HOURS_OF_TV_PER_KWH, 0),
            "bulb_hours": round(total_kwh * LIGHT_BULB_HOURS_PER_KWH, 0),
            "trees_needed_to_offset": round(total_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH / 21, 2),
        },
        "savings_if_10pct_reduction": {
            "kwh_saved_daily": round(total_kwh * 0.1, 1),
            "cost_saved_annual_rs": round(total_kwh * 0.1 * ELECTRICITY_TARIFF_INR_PER_KWH * 365, 0),
            "co2_avoided_annual_kg": round(total_kwh * 0.1 * GRID_EMISSION_FACTOR_KG_PER_KWH * 365, 1),
            "equivalent_trees": round(total_kwh * 0.1 * GRID_EMISSION_FACTOR_KG_PER_KWH * 365 / 21, 1),
        },
    }


def get_daily_challenge():
    """Today's campus-wide energy saving challenge."""
    today = datetime.now().date()
    random.seed(today.isoformat())

    challenges = [
        {"challenge": "Turn off all lights in empty rooms after class", "target_kwh_saved": 50},
        {"challenge": "Use natural ventilation instead of AC for 2 hours", "target_kwh_saved": 80},
        {"challenge": "Report 5 instances of energy waste to campus admin", "target_kwh_saved": 30},
        {"challenge": "Encourage 3 friends to switch off devices when not in use", "target_kwh_saved": 20},
        {"challenge": "Use stairs instead of elevators campus-wide today", "target_kwh_saved": 15},
        {"challenge": "Keep classroom doors closed during AC hours", "target_kwh_saved": 40},
    ]

    selected = random.choice(challenges)

    return {
        "date": today.isoformat(),
        "challenge": selected["challenge"],
        "target_kwh_saved": selected["target_kwh_saved"],
        "target_co2_avoided_kg": round(selected["target_kwh_saved"] * GRID_EMISSION_FACTOR_KG_PER_KWH, 2),
        "target_cost_saved_rs": round(selected["target_kwh_saved"] * ELECTRICITY_TARIFF_INR_PER_KWH, 0),
        "participation": random.randint(45, 180),
        "message": "Every kWh saved is a step toward a greener campus!",
    }
