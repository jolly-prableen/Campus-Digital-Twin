"""
Campus Digital Twin — Step 4: What-If Simulation Engine
============================================================
This is the "unique feature" from the report: admins ask hypothetical
questions and get instant projected numbers.

How it works:
1. Load a building's trained LSTM model
2. Get its baseline forecast for the next 24 hours (what WOULD happen)
3. Apply a scenario transformation to that forecast (what WOULD CHANGE)
4. Report the difference in concrete units: kWh saved/day, Rs saved/year,
   kg CO2 offset/year

Scenarios implemented (from the report's Section 5 table):
  - led_swap             : replace all lighting with LED
  - solar_panels         : install N solar panels on a building's rooftop
  - classes_online       : classes go fully online for a period
  - time_of_use          : shift non-essential loads to cheaper grid hours
  - rainwater_harvesting : install rooftop rainwater collection
  - occupancy_optimization : consolidate classes into fewer buildings
  - canteen_one_sitting  : canteen shifts from 2 sittings to 1
  - demand_response      : shift high-load lab equipment to off-peak hours

Usage:
  python3 whatif.py --building TT --scenario led_swap
  python3 whatif.py --building SJT --scenario solar_panels --num_panels 200
  python3 whatif.py --building TT --scenario classes_online
  python3 whatif.py --building TT --scenario time_of_use
  python3 whatif.py --building TT --scenario rainwater_harvesting
  python3 whatif.py --building TT --scenario occupancy_optimization
  python3 whatif.py --building CDMM --scenario canteen_one_sitting
  python3 whatif.py --building TT --scenario demand_response

All assumptions (tariff rate, emission factor, LED savings %, panel
capacity) are declared as constants at the top — clearly labelled so
you can defend them to judges or tweak them for your report.
"""

import argparse
import numpy as np
import torch

from app.ml.lstm_common import LSTMForecaster, LOOKBACK_STEPS, load_series

# ---------------------------------------------------------------------
# ASSUMPTIONS — cite these in your report; all are editable here
# ---------------------------------------------------------------------
ELECTRICITY_TARIFF_INR_PER_KWH = 8.0     # typical institutional/commercial tariff (India)
GRID_EMISSION_FACTOR_KG_PER_KWH = 0.82   # India grid average CO2 emission factor (CEA baseline)

# LED swap assumptions
LIGHTING_FRACTION_OF_LOAD = 0.30         # lighting is ~30% of a typical academic building's electricity
LED_EFFICIENCY_GAIN = 0.55               # LEDs cut lighting energy use by ~55% vs conventional lighting

# Solar panel assumptions
PANEL_CAPACITY_KW = 0.40                 # standard rooftop panel, 400W
PANEL_INSTALL_COST_INR = 22000           # approx installed cost per panel (India, 2026 est.)

# Classes-online assumptions
CLASSES_ONLINE_ELECTRICITY_CUT = 0.45    # empty classrooms -> ~45% less lighting/AC load
CLASSES_ONLINE_WATER_CUT = 0.55          # far fewer people on campus -> ~55% less water use

# Time-of-use tariff assumptions (Indian institutional TOU rates)
TOU_PEAK_TARIFF = 10.0                   # Rs/kWh during peak hours (10am-6pm)
TOU_OFFPEAK_TARIFF = 6.0                 # Rs/kWh during off-peak hours (6pm-10am)
TOU_SHIFTABLE_FRACTION = 0.30            # 30% of load is shiftable (water heaters, EVs, etc.)
TOU_PEAK_START = 10                      # hour (inclusive)
TOU_PEAK_END = 18                        # hour (exclusive)

# Rainwater harvesting assumptions
RAINFALL_MM_PER_YEAR = 1200              # Vellore average annual rainfall
COLLECTION_EFFICIENCY = 0.80             # 80% of rooftop runoff captured
WATER_COST_INR_PER_LITRE = 0.04          # VIT campus water tariff estimate
ROOFTOP_AREA_SQM = {                     # approximate rooftop area by building size
    "large": 2000,
    "medium": 1200,
    "small": 800,
}
BUILDING_SIZES = {                       # maps building_id to size category
    "TT": "large", "SMV": "large", "SJT": "large",
    "PRP": "medium", "MB": "medium", "GDN": "small",
    "CDMM": "medium", "CBMR": "medium",
}

# Occupancy optimization assumptions
OCC_LOW_OCCUPANCY_BUILDINGS_FRACTION = 0.40  # shut down 40% of buildings during off-peak
OCC_ACTIVE_BUILDING_LOAD_INCREASE = 0.15     # remaining buildings see 15% load increase
OCC_WEEKEND_CUT = 0.50                       # weekends: 50% buildings active
OCC_WEEKEND_LOAD_INCREASE = 0.10             # remaining buildings see 10% load increase
OCC_WEEKDAY_OFFPEAK_START = 18               # after 6pm = low occupancy
OCC_WEEKDAY_OFFPEAK_END = 8                  # before 8am = low occupancy

# Canteen one-sitting assumptions
CANTEEN_ELECTRICITY_REDUCTION = 0.35         # 35% less electricity with 1 sitting
CANTEEN_WATER_REDUCTION = 0.30               # 30% less water with 1 sitting
CANTEEN_PEAK_HOURS = [11, 12, 13, 14, 18, 19, 20, 21]  # meal hours: 11am-2pm, 6pm-9pm

# Demand response assumptions
DR_PEAK_TARIFF = 10.0                        # Rs/kWh during peak hours (10am-6pm)
DR_OFFPEAK_TARIFF = 6.0                      # Rs/kWh during off-peak hours (10pm-6am)
DR_SHIFTABLE_FRACTION = 0.25                 # 25% of peak load is lab equipment
DR_PEAK_START = 10                           # hour (inclusive)
DR_PEAK_END = 18                             # hour (exclusive)

VALID_BUILDINGS = ["TT", "SMV", "SJT", "PRP", "MB", "GDN", "CDMM", "CBMR"]


# ---------------------------------------------------------------------
# 1. Load a trained model and get its baseline forecast
# ---------------------------------------------------------------------
def load_trained_model(building_id, meter_type="electricity_kwh"):
    path = f"models/lstm_{building_id}_{meter_type}.pt"
    checkpoint = torch.load(path, map_location="cpu")
    model = LSTMForecaster()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["mean"], checkpoint["std"]


def get_baseline_forecast(building_id, meter_type="electricity_kwh"):
    """Returns a 24-element array: the model's predicted hourly usage
    for the next day, using the most recent LOOKBACK_STEPS of real data."""
    model, mean, std = load_trained_model(building_id, meter_type)
    df = load_series(building_id, meter_type)
    values = df["value"].values.astype(np.float32)

    last_window = values[-LOOKBACK_STEPS:]
    norm_window = (last_window - mean) / std
    x = torch.tensor(norm_window, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)

    with torch.no_grad():
        pred_norm = model(x).numpy().flatten()

    return pred_norm * std + mean  # back to real kWh / LPM units


# ---------------------------------------------------------------------
# 2. Scenario transformations
# ---------------------------------------------------------------------
def scenario_led_swap(baseline_electricity_kwh):
    """What if all lights are replaced with LED?"""
    hourly_savings = baseline_electricity_kwh * LIGHTING_FRACTION_OF_LOAD * LED_EFFICIENCY_GAIN
    new_forecast = baseline_electricity_kwh - hourly_savings

    daily_kwh_saved = hourly_savings.sum()
    annual_kwh_saved = daily_kwh_saved * 365
    annual_rupees_saved = annual_kwh_saved * ELECTRICITY_TARIFF_INR_PER_KWH
    annual_co2_saved_kg = annual_kwh_saved * GRID_EMISSION_FACTOR_KG_PER_KWH

    return {
        "scenario": "LED Lighting Swap",
        "baseline_forecast": baseline_electricity_kwh,
        "new_forecast": new_forecast,
        "daily_kwh_saved": daily_kwh_saved,
        "annual_kwh_saved": annual_kwh_saved,
        "annual_rupees_saved": annual_rupees_saved,
        "annual_co2_saved_kg": annual_co2_saved_kg,
    }


def scenario_solar_panels(baseline_electricity_kwh, num_panels=200):
    """What if N solar panels are installed on the building's rooftop?"""
    total_capacity_kw = num_panels * PANEL_CAPACITY_KW

    # Generation curve: zero before 6am/after 6pm, bell-shaped, peaks at noon
    hours = np.arange(24)
    generation = np.where(
        (hours >= 6) & (hours <= 18),
        total_capacity_kw * np.sin(np.pi * (hours - 6) / 12).clip(min=0),
        0.0,
    )

    offset = np.minimum(baseline_electricity_kwh, generation)
    new_forecast = baseline_electricity_kwh - offset

    daily_kwh_offset = offset.sum()
    annual_kwh_offset = daily_kwh_offset * 365
    annual_co2_offset_kg = annual_kwh_offset * GRID_EMISSION_FACTOR_KG_PER_KWH
    annual_rupees_saved = annual_kwh_offset * ELECTRICITY_TARIFF_INR_PER_KWH

    total_install_cost = num_panels * PANEL_INSTALL_COST_INR
    payback_years = total_install_cost / annual_rupees_saved if annual_rupees_saved > 0 else float("inf")

    return {
        "scenario": f"Install {num_panels} Solar Panels",
        "baseline_forecast": baseline_electricity_kwh,
        "new_forecast": new_forecast,
        "generation_curve": generation,
        "daily_kwh_offset": daily_kwh_offset,
        "annual_kwh_offset": annual_kwh_offset,
        "annual_co2_offset_kg": annual_co2_offset_kg,
        "annual_rupees_saved": annual_rupees_saved,
        "payback_years": payback_years,
    }


def scenario_classes_online(baseline_electricity_kwh, baseline_water_lpm=None):
    """What if classes go fully online for a week?"""
    new_electricity = baseline_electricity_kwh * (1 - CLASSES_ONLINE_ELECTRICITY_CUT)
    daily_kwh_saved = (baseline_electricity_kwh - new_electricity).sum()
    weekly_kwh_saved = daily_kwh_saved * 7
    weekly_co2_saved_kg = weekly_kwh_saved * GRID_EMISSION_FACTOR_KG_PER_KWH
    weekly_rupees_saved = weekly_kwh_saved * ELECTRICITY_TARIFF_INR_PER_KWH

    result = {
        "scenario": "Classes Go Fully Online (1 week)",
        "baseline_forecast": baseline_electricity_kwh,
        "new_forecast": new_electricity,
        "daily_kwh_saved": daily_kwh_saved,
        "weekly_kwh_saved": weekly_kwh_saved,
        "weekly_co2_saved_kg": weekly_co2_saved_kg,
        "weekly_rupees_saved": weekly_rupees_saved,
    }

    if baseline_water_lpm is not None:
        new_water = baseline_water_lpm * (1 - CLASSES_ONLINE_WATER_CUT)
        daily_litres_saved = (baseline_water_lpm - new_water).sum() * 60  # LPM -> litres/hour already summed
        result["baseline_water_forecast"] = baseline_water_lpm
        result["new_water_forecast"] = new_water
        result["daily_litres_saved"] = daily_litres_saved

    return result


def scenario_time_of_use(baseline_electricity_kwh):
    """What if we shift non-essential loads to cheaper off-peak grid hours?"""
    hours = np.arange(24)

    # Determine peak vs off-peak tariff per hour
    tariff = np.where(
        (hours >= TOU_PEAK_START) & (hours < TOU_PEAK_END),
        TOU_PEAK_TARIFF,
        TOU_OFFPEAK_TARIFF,
    )

    # Cost under current flat tariff
    daily_cost_baseline = float((baseline_electricity_kwh * ELECTRICITY_TARIFF_INR_PER_KWH).sum())

    # Identify shiftable load during peak hours
    shiftable_load = baseline_electricity_kwh * TOU_SHIFTABLE_FRACTION
    peak_mask = (hours >= TOU_PEAK_START) & (hours < TOU_PEAK_END)
    offpeak_mask = ~peak_mask

    # Shift peak shiftable load to off-peak (redistribute evenly)
    peak_shiftable_total = shiftable_load[peak_mask].sum()
    offpeak_hours_count = int(offpeak_mask.sum())
    offpeak_addition = peak_shiftable_total / offpeak_hours_count if offpeak_hours_count > 0 else 0

    new_forecast = baseline_electricity_kwh.copy()
    new_forecast[peak_mask] -= shiftable_load[peak_mask]
    new_forecast[offpeak_mask] += offpeak_addition

    # Cost under time-of-use tariff
    daily_cost_optimized = float((new_forecast * tariff).sum())
    daily_savings = daily_cost_baseline - daily_cost_optimized
    annual_savings = daily_savings * 365

    return {
        "scenario": "Time-of-Use Tariff Optimization",
        "baseline_forecast": baseline_electricity_kwh,
        "new_forecast": new_forecast,
        "daily_cost_baseline_inr": daily_cost_baseline,
        "daily_cost_optimized_inr": daily_cost_optimized,
        "daily_savings_inr": daily_savings,
        "annual_savings_inr": annual_savings,
    }


def scenario_rainwater_harvesting(baseline_water_lpm):
    """What if we install rooftop rainwater collection to offset water usage?"""
    building_id = None  # will be set by caller if needed

    # Find building size (default to medium if unknown)
    # This function doesn't receive building_id, so use average rooftop
    avg_rooftop = np.mean(list(ROOFTOP_AREA_SQM.values()))

    daily_rainfall_m = RAINFALL_MM_PER_YEAR / 365 / 1000  # mm -> metres
    daily_collection_litres = daily_rainfall_m * avg_rooftop * COLLECTION_EFFICIENCY * 1000  # m3 -> litres

    # Convert baseline water from LPM to daily litres
    daily_water_usage_litres = float(baseline_water_lpm.sum()) * 60  # LPM * 60min = litres/hour, summed over 24h

    # Offset: can't collect more than you use
    daily_offset_litres = min(daily_collection_litres, daily_water_usage_litres)
    annual_offset_litres = daily_offset_litres * 365
    annual_cost_savings = annual_offset_litres * WATER_COST_INR_PER_LITRE

    return {
        "scenario": "Rainwater Harvesting",
        "baseline_water_forecast": baseline_water_lpm,
        "daily_collection_litres": daily_collection_litres,
        "daily_offset_litres": daily_offset_litres,
        "annual_offset_litres": annual_offset_litres,
        "annual_cost_savings_inr": annual_cost_savings,
        "collection_efficiency": COLLECTION_EFFICIENCY,
        "avg_rooftop_area_sqm": avg_rooftop,
    }


def scenario_occupancy_optimization(baseline_electricity_kwh, baseline_water_lpm=None):
    """What if we consolidate classes into fewer buildings during low-occupancy hours?"""
    hours = np.arange(24)

    # Identify low-occupancy hours: before 8am or after 6pm on weekdays, all hours on weekends
    # For simplicity, we apply weekday off-peak logic (the forecast is for a typical day)
    offpeak_mask = (hours < OCC_WEEKDAY_OFFPEAK_END) | (hours >= OCC_WEEKDAY_OFFPEAK_START)
    weekday_mask = np.ones(24, dtype=bool)  # assume weekday for forecast

    new_elec = baseline_electricity_kwh.copy()

    # Off-peak hours: shut down fraction of buildings
    offpeak_active = 1 - OCC_LOW_OCCUPANCY_BUILDINGS_FRACTION
    offpeak_increase = 1 + OCC_ACTIVE_BUILDING_LOAD_INCREASE
    new_elec[offpeak_mask] = baseline_electricity_kwh[offpeak_mask] * offpeak_active * offpeak_increase

    # Peak hours (8am-6pm): no change
    # (already copied from baseline)

    daily_kwh_saved = float((baseline_electricity_kwh - new_elec).sum())
    annual_kwh_saved = daily_kwh_saved * 365
    annual_rupees_saved = annual_kwh_saved * ELECTRICITY_TARIFF_INR_PER_KWH
    annual_co2_saved_kg = annual_kwh_saved * GRID_EMISSION_FACTOR_KG_PER_KWH

    result = {
        "scenario": "Occupancy-Based Load Consolidation",
        "baseline_forecast": baseline_electricity_kwh,
        "new_forecast": new_elec,
        "daily_kwh_saved": daily_kwh_saved,
        "annual_kwh_saved": annual_kwh_saved,
        "annual_rupees_saved": annual_rupees_saved,
        "annual_co2_saved_kg": annual_co2_saved_kg,
    }

    if baseline_water_lpm is not None:
        new_water = baseline_water_lpm.copy()
        new_water[offpeak_mask] = baseline_water_lpm[offpeak_mask] * offpeak_active * offpeak_increase
        daily_litres_saved = float((baseline_water_lpm - new_water).sum()) * 60
        result["baseline_water_forecast"] = baseline_water_lpm
        result["new_water_forecast"] = new_water
        result["daily_litres_saved"] = daily_litres_saved

    return result


def scenario_canteen_one_sitting(baseline_electricity_kwh, baseline_water_lpm=None):
    """What if the canteen shifts from 2 sittings to 1 sitting?"""
    hours = np.arange(24)
    peak_hours_mask = np.isin(hours, CANTEEN_PEAK_HOURS)

    new_elec = baseline_electricity_kwh.copy()
    new_elec[peak_hours_mask] = baseline_electricity_kwh[peak_hours_mask] * (1 - CANTEEN_ELECTRICITY_REDUCTION)

    daily_kwh_saved = float((baseline_electricity_kwh - new_elec).sum())
    annual_kwh_saved = daily_kwh_saved * 365
    annual_rupees_saved = annual_kwh_saved * ELECTRICITY_TARIFF_INR_PER_KWH
    annual_co2_saved_kg = annual_kwh_saved * GRID_EMISSION_FACTOR_KG_PER_KWH

    result = {
        "scenario": "Canteen One Sitting",
        "baseline_forecast": baseline_electricity_kwh,
        "new_forecast": new_elec,
        "daily_kwh_saved": daily_kwh_saved,
        "annual_kwh_saved": annual_kwh_saved,
        "annual_rupees_saved": annual_rupees_saved,
        "annual_co2_saved_kg": annual_co2_saved_kg,
    }

    if baseline_water_lpm is not None:
        new_water = baseline_water_lpm.copy()
        new_water[peak_hours_mask] = baseline_water_lpm[peak_hours_mask] * (1 - CANTEEN_WATER_REDUCTION)
        daily_litres_saved = float((baseline_water_lpm - new_water).sum()) * 60
        result["baseline_water_forecast"] = baseline_water_lpm
        result["new_water_forecast"] = new_water
        result["daily_litres_saved"] = daily_litres_saved

    return result


def scenario_demand_response(baseline_electricity_kwh):
    """What if we shift high-load lab equipment to off-peak hours (10pm-6am)?"""
    hours = np.arange(24)

    peak_mask = (hours >= DR_PEAK_START) & (hours < DR_PEAK_END)
    offpeak_mask = (hours >= 22) | (hours < 6)  # 10pm-6am

    # Extract shiftable load from peak hours
    shiftable_load = baseline_electricity_kwh[peak_mask] * DR_SHIFTABLE_FRACTION
    total_shiftable = shiftable_load.sum()

    # Redistribute across off-peak hours
    offpeak_hours_count = int(offpeak_mask.sum())
    offpeak_addition = total_shiftable / offpeak_hours_count if offpeak_hours_count > 0 else 0

    new_forecast = baseline_electricity_kwh.copy()
    new_forecast[peak_mask] -= shiftable_load
    new_forecast[offpeak_mask] += offpeak_addition

    # Cost comparison
    daily_cost_baseline = float((baseline_electricity_kwh * DR_PEAK_TARIFF).sum())
    # For simplicity, assume all hours at peak tariff for baseline (worst case)
    daily_cost_baseline_simple = float(baseline_electricity_kwh.sum()) * ELECTRICITY_TARIFF_INR_PER_KWH

    # Cost with demand response: peak hours reduced, off-peak slightly increased
    tariff = np.where(peak_mask, DR_PEAK_TARIFF, DR_OFFPEAK_TARIFF)
    daily_cost_optimized = float((new_forecast * tariff).sum())
    daily_savings = daily_cost_baseline_simple - daily_cost_optimized
    annual_savings = daily_savings * 365

    peak_demand_reduction = float(baseline_electricity_kwh.max() - new_forecast.max())

    return {
        "scenario": "Demand Response — Shift Lab Equipment to Off-Peak",
        "baseline_forecast": baseline_electricity_kwh,
        "new_forecast": new_forecast,
        "peak_demand_reduction_kw": peak_demand_reduction,
        "daily_cost_baseline_inr": daily_cost_baseline_simple,
        "daily_cost_optimized_inr": daily_cost_optimized,
        "daily_savings_inr": daily_savings,
        "annual_savings_inr": annual_savings,
    }


# ---------------------------------------------------------------------
# 3. Pretty-print a scenario result
# ---------------------------------------------------------------------
def print_result(building_id, result):
    print(f"\n{'='*60}")
    print(f"WHAT-IF: {result['scenario']}  —  Building: {building_id}")
    print(f"{'='*60}")

    print("\nBaseline (predicted) next-24h electricity, by hour:")
    print("  " + "  ".join(f"{v:5.1f}" for v in result["baseline_forecast"]))
    print("New forecast under this scenario:")
    print("  " + "  ".join(f"{v:5.1f}" for v in result["new_forecast"]))

    print()
    for key, value in result.items():
        if key in ("scenario", "baseline_forecast", "new_forecast",
                    "generation_curve", "baseline_water_forecast", "new_water_forecast"):
            continue
        label = key.replace("_", " ").title()
        if "rupees" in key or "cost" in key:
            print(f"  {label}: Rs {value:,.0f}")
        elif "co2" in key:
            print(f"  {label}: {value:,.1f} kg")
        elif "years" in key:
            print(f"  {label}: {value:.1f} years")
        elif "litres" in key or "water" in key:
            print(f"  {label}: {value:,.0f} litres")
        elif "efficiency" in key or "fraction" in key:
            print(f"  {label}: {value:.0%}")
        elif "area" in key:
            print(f"  {label}: {value:,.0f} sqm")
        else:
            print(f"  {label}: {value:,.1f} kWh")


# ---------------------------------------------------------------------
# 4. CLI entry point
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Run a what-if scenario for a campus building.")
    parser.add_argument("--building", default="TT", choices=VALID_BUILDINGS)
    parser.add_argument("--scenario", default="led_swap",
                         choices=["led_swap", "solar_panels", "classes_online",
                                  "time_of_use", "rainwater_harvesting", "occupancy_optimization",
                                  "canteen_one_sitting", "demand_response"])
    parser.add_argument("--num_panels", type=int, default=200,
                         help="Only used for solar_panels scenario")
    args = parser.parse_args()

    print(f"Loading trained model and generating baseline forecast for {args.building}...")
    baseline_elec = get_baseline_forecast(args.building, "electricity_kwh")

    if args.scenario == "led_swap":
        result = scenario_led_swap(baseline_elec)
    elif args.scenario == "solar_panels":
        result = scenario_solar_panels(baseline_elec, num_panels=args.num_panels)
    elif args.scenario == "classes_online":
        baseline_water = get_baseline_forecast(args.building, "water_lpm")
        result = scenario_classes_online(baseline_elec, baseline_water)
    elif args.scenario == "time_of_use":
        result = scenario_time_of_use(baseline_elec)
    elif args.scenario == "rainwater_harvesting":
        baseline_water = get_baseline_forecast(args.building, "water_lpm")
        result = scenario_rainwater_harvesting(baseline_water)
    elif args.scenario == "occupancy_optimization":
        result = scenario_occupancy_optimization(baseline_elec)
    elif args.scenario == "canteen_one_sitting":
        baseline_water = get_baseline_forecast(args.building, "water_lpm")
        result = scenario_canteen_one_sitting(baseline_elec, baseline_water)
    elif args.scenario == "demand_response":
        result = scenario_demand_response(baseline_elec)

    print_result(args.building, result)


if __name__ == "__main__":
    main()
