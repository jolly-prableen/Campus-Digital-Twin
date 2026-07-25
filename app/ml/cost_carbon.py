"""
Campus Digital Twin — Cost Breakdown & Carbon Tracker
==========================================================
Two related features that both compare a building's LSTM forecast
against its own historical baseline:

  - compute_cost_breakdown() : rupee cost, electricity + water
  - compute_carbon_tracker()  : kg CO2 emissions, electricity only
    (water doesn't have a direct grid emission factor in this project)

Both reuse get_baseline_forecast() from whatif.py (the same trained LSTM
forecasts used everywhere else) so these numbers are consistent with
/forecast and /whatif — not a separate, disconnected calculation.

"Historical average" is computed from the SAME hourly-resampled series
the LSTM was trained on (via lstm_common.load_series), summed into daily
totals, then averaged over the trailing N days — this keeps forecast and
historical numbers on an apples-to-apples basis (both are "sum of 24
hourly averages for one day").
"""

import pandas as pd

from app.ml.whatif import (
    get_baseline_forecast,
    ELECTRICITY_TARIFF_INR_PER_KWH,
    GRID_EMISSION_FACTOR_KG_PER_KWH,
    VALID_BUILDINGS,
)
from app.ml.lstm_common import load_series

# ---------------------------------------------------------------------
# ASSUMPTIONS — editable, cite these in your report
# ---------------------------------------------------------------------
WATER_RATE_INR_PER_LITRE = 0.04         # VIT campus estimated water rate
TREE_CO2_ABSORPTION_KG_PER_YEAR = 21    # a mature tree absorbs ~21 kg CO2/year (commonly cited estimate)

PERIOD_MULTIPLIERS = {"daily": 1, "weekly": 7, "monthly": 30}
HISTORICAL_WINDOW_DAYS = 30


def _validate_period(period):
    if period not in PERIOD_MULTIPLIERS:
        raise ValueError(f"Invalid period '{period}'. Must be one of: {list(PERIOD_MULTIPLIERS.keys())}")
    return PERIOD_MULTIPLIERS[period]


def _get_historical_daily_average(building_id, meter_type, litres_conversion=False, days=HISTORICAL_WINDOW_DAYS):
    """Returns the average DAILY TOTAL over the trailing `days` days, using
    the same hourly-resampled series the LSTM trains on. If litres_conversion
    is True, converts hourly LPM averages to litres (value * 60) before
    summing — matching how water forecasts are converted in the cost endpoint.

    Returns 0.0 if there isn't enough historical data yet (e.g. a very new
    building), rather than raising — callers treat that as "no baseline
    to compare against."
    """
    df = load_series(building_id, meter_type)  # already resampled to hourly mean
    if df.empty:
        return 0.0

    df = df.set_index("timestamp")
    cutoff = df.index.max() - pd.Timedelta(days=days)
    recent = df[df.index >= cutoff].copy()
    if recent.empty:
        return 0.0

    if litres_conversion:
        recent["value"] = recent["value"] * 60  # LPM -> litres for that hour

    daily_totals = recent["value"].resample("1D").sum()
    # Drop days with zero data (e.g. a partial first/last day in the window)
    daily_totals = daily_totals[daily_totals > 0]
    if daily_totals.empty:
        return 0.0

    return float(daily_totals.mean())


def _pct_change(new_value, baseline_value):
    if baseline_value == 0:
        return None  # no meaningful baseline to compare against
    return round((new_value - baseline_value) / baseline_value * 100, 2)


def _get_period_totals(building_id, meter_type, days, offset_days=0):
    """Returns the total (sum of daily totals) for a `days`-day window, offset
    backward by `offset_days` from the most recent data. offset_days=0 means
    'the most recent `days` days'; offset_days=days means 'the `days` days
    before that' — used for period-over-period comparison in the leaderboard.
    Returns None if there isn't enough data for that window.
    """
    df = load_series(building_id, meter_type)
    if df.empty:
        return None

    df = df.set_index("timestamp")
    latest = df.index.max()
    window_end = latest - pd.Timedelta(days=offset_days)
    window_start = window_end - pd.Timedelta(days=days)

    window = df[(df.index > window_start) & (df.index <= window_end)]
    if window.empty:
        return None

    return float(window["value"].sum())


def get_leaderboard(days=7):
    """Ranks all buildings by improvement in electricity consumption:
    comparing the most recent `days`-day period against the `days`-day
    period immediately before it. Most-improved (largest % reduction)
    ranks #1 — this is fair across differently-sized buildings, since each
    building is only compared against its own recent history, not against
    other buildings' absolute usage.
    """
    rows = []
    for building_id in VALID_BUILDINGS:
        recent_kwh = _get_period_totals(building_id, "electricity_kwh", days, offset_days=0)
        previous_kwh = _get_period_totals(building_id, "electricity_kwh", days, offset_days=days)

        if recent_kwh is None:
            rows.append({
                "building_id": building_id,
                "status": "no_data",
                "period_kwh": None,
                "period_co2_kg": None,
                "change_pct": None,
            })
            continue

        change_pct = _pct_change(recent_kwh, previous_kwh) if previous_kwh else None

        rows.append({
            "building_id": building_id,
            "status": "ok",
            "period_kwh": round(recent_kwh, 2),
            "period_co2_kg": round(recent_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH, 2),
            "change_pct": change_pct,  # negative = improved (used less than before)
        })

    # Rank: buildings with real comparison data first, sorted by change_pct
    # ascending (most negative = most improved = rank 1). Buildings with no
    # baseline to compare against go to the bottom, unranked.
    rankable = [r for r in rows if r["change_pct"] is not None]
    unrankable = [r for r in rows if r["change_pct"] is None]

    rankable.sort(key=lambda r: r["change_pct"])
    for i, row in enumerate(rankable, start=1):
        row["rank"] = i
        row["trend"] = "improving" if row["change_pct"] < 0 else "worsening"

    for row in unrankable:
        row["rank"] = None
        row["trend"] = "insufficient_data"

    return {
        "period_days": days,
        "leaderboard": rankable + unrankable,
    }


# ---------------------------------------------------------------------
# 1. Cost Breakdown
# ---------------------------------------------------------------------
def compute_cost_breakdown(building_id, period="daily"):
    if building_id not in VALID_BUILDINGS:
        raise ValueError(f"Unknown building '{building_id}'")
    multiplier = _validate_period(period)

    # --- Electricity ---
    elec_forecast = get_baseline_forecast(building_id, "electricity_kwh")
    elec_daily_kwh = float(elec_forecast.sum())
    elec_daily_cost = elec_daily_kwh * ELECTRICITY_TARIFF_INR_PER_KWH

    elec_hist_avg_kwh = _get_historical_daily_average(building_id, "electricity_kwh")
    elec_hist_avg_cost = elec_hist_avg_kwh * ELECTRICITY_TARIFF_INR_PER_KWH
    elec_change_pct = _pct_change(elec_daily_kwh, elec_hist_avg_kwh)

    # --- Water ---
    water_forecast = get_baseline_forecast(building_id, "water_lpm")
    water_daily_litres = float((water_forecast * 60).sum())  # LPM -> litres per hour, summed
    water_daily_cost = water_daily_litres * WATER_RATE_INR_PER_LITRE

    # --- Scale to requested period ---
    electricity = {
        "forecast_kwh": round(elec_daily_kwh * multiplier, 2),
        "cost_inr": round(elec_daily_cost * multiplier, 2),
        "historical_avg_kwh": round(elec_hist_avg_kwh * multiplier, 2),
        "historical_avg_cost_inr": round(elec_hist_avg_cost * multiplier, 2),
        "change_pct": elec_change_pct,  # percentage is period-independent (a ratio)
    }

    water = {
        "forecast_litres": round(water_daily_litres * multiplier, 2),
        "cost_inr": round(water_daily_cost * multiplier, 2),
        "note": f"Water cost estimated at Rs {WATER_RATE_INR_PER_LITRE}/litre (VIT campus rate)",
    }

    return {
        "building_id": building_id,
        "period": period,
        "electricity": electricity,
        "water": water,
        "total_cost_inr": round(electricity["cost_inr"] + water["cost_inr"], 2),
    }


# ---------------------------------------------------------------------
# 2. Carbon Tracker
# ---------------------------------------------------------------------
def compute_carbon_tracker(building_id, period="daily"):
    if building_id not in VALID_BUILDINGS:
        raise ValueError(f"Unknown building '{building_id}'")
    multiplier = _validate_period(period)

    elec_forecast = get_baseline_forecast(building_id, "electricity_kwh")
    elec_daily_kwh = float(elec_forecast.sum())
    elec_daily_co2 = elec_daily_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH

    elec_hist_avg_kwh = _get_historical_daily_average(building_id, "electricity_kwh")
    elec_hist_avg_co2 = elec_hist_avg_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH
    change_pct = _pct_change(elec_daily_kwh, elec_hist_avg_kwh)

    period_co2_kg = elec_daily_co2 * multiplier
    period_hist_avg_co2_kg = elec_hist_avg_co2 * multiplier

    # A stable "if this rate continues all year" figure, independent of
    # whichever period was requested — useful for the trees-equivalent stat.
    annual_projection_kg = elec_daily_co2 * 365
    trees_equivalent_annual = round(annual_projection_kg / TREE_CO2_ABSORPTION_KG_PER_YEAR, 1)

    return {
        "building_id": building_id,
        "period": period,
        "electricity": {
            "forecast_kwh": round(elec_daily_kwh * multiplier, 2),
            "co2_kg": round(period_co2_kg, 2),
            "historical_avg_kwh": round(elec_hist_avg_kwh * multiplier, 2),
            "historical_avg_co2_kg": round(period_hist_avg_co2_kg, 2),
            "change_pct": change_pct,
        },
        "annual_projection_kg": round(annual_projection_kg, 1),
        "trees_equivalent_annual": trees_equivalent_annual,
        "note": (f"Trees-equivalent uses ~{TREE_CO2_ABSORPTION_KG_PER_YEAR} kg CO2 absorbed "
                 f"per mature tree per year (commonly cited estimate)."),
    }
