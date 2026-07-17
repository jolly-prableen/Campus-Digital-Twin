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
  - led_swap        : replace all lighting with LED
  - solar_panels     : install N solar panels on a building's rooftop
  - classes_online   : classes go fully online for a period

Usage:
  python3 whatif.py --building TT --scenario led_swap
  python3 whatif.py --building SJT --scenario solar_panels --num_panels 200
  python3 whatif.py --building TT --scenario classes_online

All assumptions (tariff rate, emission factor, LED savings %, panel
capacity) are declared as constants at the top — clearly labelled so
you can defend them to judges or tweak them for your report.
"""

import argparse
import numpy as np
import torch

from lstm_common import LSTMForecaster, LOOKBACK_STEPS, load_series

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
        if "rupees" in key:
            print(f"  {label}: Rs {value:,.0f}")
        elif "co2" in key:
            print(f"  {label}: {value:,.1f} kg")
        elif "years" in key:
            print(f"  {label}: {value:.1f} years")
        elif "litres" in key:
            print(f"  {label}: {value:,.0f} litres")
        else:
            print(f"  {label}: {value:,.1f} kWh")


# ---------------------------------------------------------------------
# 4. CLI entry point
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Run a what-if scenario for a campus building.")
    parser.add_argument("--building", default="TT", choices=VALID_BUILDINGS)
    parser.add_argument("--scenario", default="led_swap",
                         choices=["led_swap", "solar_panels", "classes_online"])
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

    print_result(args.building, result)


if __name__ == "__main__":
    main()
