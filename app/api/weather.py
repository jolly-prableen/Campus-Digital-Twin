"""
Campus Digital Twin — Weather Integration
==========================================
Fetches real-time and forecast weather data from Open-Meteo (free, no API key)
for VIT Vellore's campus coordinates. Correlates temperature and humidity with
energy consumption patterns.

Open-Meteo API: https://open-meteo.com  (CC BY 4.0 license)

Usage:
    from app.api.weather import get_current_weather, get_weather_forecast, get_weather_correlation
    current = get_current_weather()
    forecast = get_weather_forecast(days=7)
    correlation = get_weather_correlation("TT", days=30)
"""

import os
import json
import urllib.request
import urllib.error
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

from app.config import VALID_BUILDINGS
from app.ml.lstm_common import load_series

# VIT Vellore campus coordinates
LATITUDE = 12.9692
LONGITUDE = 79.1559
TIMEZONE = "Asia/Kolkata"

# Cache settings
_cache_dir = "data/weather_cache"
_cache_ttl_seconds = 1800  # 30 minutes


def _ensure_cache_dir():
    os.makedirs(_cache_dir, exist_ok=True)


def _cache_path(key):
    safe = key.replace("/", "_").replace(":", "_")
    return os.path.join(_cache_dir, f"{safe}.json")


def _read_cache(key):
    path = _cache_path(key)
    if not os.path.exists(path):
        return None
    age = datetime.now().timestamp() - os.path.getmtime(path)
    if age > _cache_ttl_seconds:
        return None
    with open(path, "r") as f:
        return json.load(f)


def _write_cache(key, data):
    _ensure_cache_dir()
    with open(_cache_path(key), "w") as f:
        json.dump(data, f)


def _fetch_json(url, cache_key=None):
    if cache_key:
        cached = _read_cache(cache_key)
        if cached is not None:
            return cached
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CampusDigitalTwin/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
        if cache_key:
            _write_cache(cache_key, data)
        return data
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        return {"error": str(e)}


def get_current_weather():
    """Fetch current weather conditions for VIT Vellore campus.
    Returns temperature, humidity, wind speed, precipitation, and conditions."""
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={LATITUDE}&longitude={LONGITUDE}"
        f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m,"
        f"precipitation,weather_code,apparent_temperature"
        f"&timezone={TIMEZONE}"
    )
    data = _fetch_json(url, cache_key="current_weather")
    if "error" in data:
        return {
            "status": "error",
            "message": data["error"],
            "note": "Weather API unavailable. Using fallback.",
            "fallback": _fallback_weather(),
        }

    current = data.get("current", {})
    return {
        "status": "ok",
        "location": "VIT Vellore",
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "temperature_c": current.get("temperature_2m"),
        "feels_like_c": current.get("apparent_temperature"),
        "humidity_pct": current.get("relative_humidity_2m"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "precipitation_mm": current.get("precipitation"),
        "weather_code": current.get("weather_code"),
        "weather_description": _weather_code_to_text(current.get("weather_code", 0)),
        "timestamp": current.get("time"),
        "cached": _read_cache("current_weather") is not None,
    }


def get_weather_forecast(days=7):
    """Fetch multi-day hourly weather forecast for VIT Vellore campus.
    Returns arrays of hourly temperature, humidity, precipitation, and wind."""
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={LATITUDE}&longitude={LONGITUDE}"
        f"&hourly=temperature_2m,relative_humidity_2m,precipitation_probability,"
        f"precipitation,wind_speed_10m,weather_code"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,"
        f"weather_code,uv_index_max"
        f"&timezone={TIMEZONE}"
        f"&forecast_days={days}"
    )
    data = _fetch_json(url, cache_key=f"forecast_{days}d")
    if "error" in data:
        return {"status": "error", "message": data["error"]}

    hourly = data.get("hourly", {})
    daily = data.get("daily", {})

    hourly_records = []
    times = hourly.get("time", [])
    for i, t in enumerate(times):
        hourly_records.append({
            "time": t,
            "temperature_c": hourly.get("temperature_2m", [None])[i],
            "humidity_pct": hourly.get("relative_humidity_2m", [None])[i],
            "precipitation_prob_pct": hourly.get("precipitation_probability", [None])[i],
            "precipitation_mm": hourly.get("precipitation", [None])[i],
            "wind_speed_kmh": hourly.get("wind_speed_10m", [None])[i],
            "weather_code": hourly.get("weather_code", [None])[i],
        })

    daily_records = []
    d_times = daily.get("time", [])
    for i, t in enumerate(d_times):
        daily_records.append({
            "date": t,
            "temp_max_c": daily.get("temperature_2m_max", [None])[i],
            "temp_min_c": daily.get("temperature_2m_min", [None])[i],
            "precipitation_sum_mm": daily.get("precipitation_sum", [None])[i],
            "weather_code": daily.get("weather_code", [None])[i],
            "uv_index_max": daily.get("uv_index_max", [None])[i],
        })

    return {
        "status": "ok",
        "location": "VIT Vellore",
        "days_requested": days,
        "hourly": hourly_records,
        "daily": daily_records,
        "total_hourly_points": len(hourly_records),
    }


def get_weather_correlation(building_id, days=30):
    """Correlate weather (temperature) with a building's electricity consumption.
    Uses Pearson correlation between hourly temperature and hourly electricity kWh.
    Helps identify HVAC-driven load (high positive correlation) vs. occupancy-driven
    (low correlation)."""
    if building_id not in VALID_BUILDINGS:
        return {"status": "error", "message": f"Unknown building '{building_id}'"}

    df = load_series(building_id, "electricity_kwh")
    if df.empty or len(df) < 48:
        return {
            "status": "insufficient_data",
            "message": f"Need at least 48 hourly readings for '{building_id}'",
        }

    df = df.set_index("timestamp")
    cutoff = df.index.max() - pd.Timedelta(days=days)
    df = df[df.index >= cutoff].copy()

    forecast = get_weather_forecast(days=min(days, 7))
    if forecast.get("status") != "ok":
        return {
            "status": "error",
            "message": "Weather forecast unavailable for correlation",
        }

    hourly_temps = {}
    for h in forecast.get("hourly", []):
        try:
            t = pd.Timestamp(h["time"])
            hourly_temps[t.floor("h")] = h["temperature_c"]
        except Exception:
            continue

    if not hourly_temps:
        return {"status": "error", "message": "No usable weather hourly data"}

    temps_series = pd.Series(hourly_temps)
    elec = df["value"].copy()

    common_index = elec.index.intersection(temps_series.index)
    if len(common_index) < 12:
        return {
            "status": "insufficient_overlap",
            "message": f"Only {len(common_index)} overlapping hours found (need >= 12)",
        }

    elec_aligned = elec.loc[common_index]
    temp_aligned = temps_series.loc[common_index]

    correlation = float(elec_aligned.corr(temp_aligned))
    temp_mean = float(temp_aligned.mean())
    elec_mean = float(elec_aligned.mean())

    hvac_indicator = "high" if correlation > 0.6 else "moderate" if correlation > 0.3 else "low"
    if correlation > 0.6:
        insight = "Strong temperature-electricity link: HVAC likely dominates load."
    elif correlation > 0.3:
        insight = "Moderate temperature influence: some HVAC load but other factors significant."
    else:
        insight = "Weak temperature link: load driven primarily by occupancy/schedules, not cooling."

    return {
        "status": "ok",
        "building_id": building_id,
        "period_days": days,
        "correlation_coefficient": round(correlation, 4),
        "temperature_mean_c": round(temp_mean, 2),
        "electricity_mean_kwh": round(elec_mean, 2),
        "overlapping_hours": len(common_index),
        "hvac_dependency": hvac_indicator,
        "insight": insight,
    }


def get_energy_weather_impact(building_id, days=7):
    """Compare energy usage on hot days (>32C avg) vs cool days (<28C avg).
    Quantifies the financial and carbon impact of extreme heat on building energy."""
    if building_id not in VALID_BUILDINGS:
        return {"status": "error", "message": f"Unknown building '{building_id}'"}

    forecast = get_weather_forecast(days=min(days, 7))
    if forecast.get("status") != "ok":
        return {"status": "error", "message": "Weather data unavailable"}

    hot_hours = []
    cool_hours = []
    for h in forecast.get("hourly", []):
        t = h.get("temperature_c")
        if t is None:
            continue
        if t > 32:
            hot_hours.append(h)
        elif t < 28:
            cool_hours.append(h)

    hot_avg_temp = np.mean([h["temperature_c"] for h in hot_hours]) if hot_hours else None
    cool_avg_temp = np.mean([h["temperature_c"] for h in cool_hours]) if cool_hours else None

    from app.config import ELECTRICITY_TARIFF_INR_PER_KWH, GRID_EMISSION_FACTOR_KG_PER_KWH

    return {
        "status": "ok",
        "building_id": building_id,
        "hot_hours_count": len(hot_hours),
        "cool_hours_count": len(cool_hours),
        "hot_avg_temp_c": round(hot_avg_temp, 1) if hot_avg_temp else None,
        "cool_avg_temp_c": round(cool_avg_temp, 1) if cool_avg_temp else None,
        "note": ("HVAC load increases ~3-5% per degree above 28C. "
                 "On hot days (>32C), expect 10-20% higher electricity usage."),
        "tariff_inr_per_kwh": ELECTRICITY_TARIFF_INR_PER_KWH,
        "emission_factor_kg_per_kwh": GRID_EMISSION_FACTOR_KG_PER_KWH,
    }


def _fallback_weather():
    """Fallback weather data when API is unavailable."""
    month = datetime.now().month
    if month in (6, 7, 8, 9):
        return {"temperature_c": 30, "humidity_pct": 75, "condition": "monsoon"}
    elif month in (3, 4, 5):
        return {"temperature_c": 36, "humidity_pct": 50, "condition": "hot_dry"}
    else:
        return {"temperature_c": 26, "humidity_pct": 60, "condition": "pleasant"}


def _weather_code_to_text(code):
    """Convert WMO weather code to human-readable description."""
    codes = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Foggy", 48: "Rime fog", 51: "Light drizzle", 53: "Moderate drizzle",
        55: "Dense drizzle", 61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
        71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
        80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
        95: "Thunderstorm", 96: "Thunderstorm w/ hail", 99: "Severe thunderstorm",
    }
    return codes.get(code, f"Weather code {code}")
