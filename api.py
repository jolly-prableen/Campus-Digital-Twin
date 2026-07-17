"""
Campus Digital Twin — FastAPI Backend
===================================================
Serves everything the dashboard needs:
  - GET  /buildings              -> which buildings have trained models
  - GET  /forecast/{building}    -> next-24h forecast for one building
  - GET  /whatif/{building}      -> run a what-if scenario
  - GET  /heatmap                -> efficiency status for every building (green/yellow/red)
  - WS   /ws/live                -> live sensor readings + anomaly alerts
  - GET  /live/latest            -> most recent readings (optionally filtered by building)
  - GET  /live/anomalies         -> recently flagged anomalies
  - GET  /kafka/status           -> is the Kafka consumer connected and running

Run:
  pip install -r requirements.txt
  uvicorn api:app --reload

Then open http://127.0.0.1:8000/docs for interactive API testing (FastAPI
auto-generates this — no frontend needed to try it out).

On startup, this launches the Kafka consumer as a background thread, so
live ingestion (kafka_producer.py) works the moment the API is running —
no separate process needed for the consumer side.
"""

import os
import asyncio
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from whatif import (
    get_baseline_forecast,
    scenario_led_swap,
    scenario_solar_panels,
    scenario_classes_online,
    VALID_BUILDINGS,
)
import torch

import load_to_db as db
import kafka_consumer
from websocket_manager import manager
from cost_carbon import compute_cost_breakdown, compute_carbon_tracker

app = FastAPI(title="Campus Digital Twin API")

# Allow the frontend (running on a different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def model_exists(building_id, meter_type):
    return os.path.exists(f"models/lstm_{building_id}_{meter_type}.pt")


# ---------------------------------------------------------------------
_consumer_thread = None
_consumer_stop_event = None


@app.on_event("startup")
def launch_kafka_consumer():
    """Starts the Kafka consumer as a background daemon thread the moment
    the API comes up. If Kafka isn't running yet, the consumer thread just
    retries in the background — it doesn't block API startup either way."""
    global _consumer_thread, _consumer_stop_event
    main_loop = asyncio.get_event_loop()
    _consumer_thread, _consumer_stop_event = kafka_consumer.start_consumer_thread(main_event_loop=main_loop)


# ---------------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "message": "Campus Digital Twin API is running"}


# ---------------------------------------------------------------------
@app.get("/buildings")
def list_buildings():
    """Returns every building and whether its models are ready yet."""
    result = []
    for b in VALID_BUILDINGS:
        result.append({
            "building_id": b,
            "electricity_model_ready": model_exists(b, "electricity_kwh"),
            "water_model_ready": model_exists(b, "water_lpm"),
        })
    return result


# ---------------------------------------------------------------------
@app.get("/forecast/{building_id}")
def forecast(building_id: str, meter: str = "electricity_kwh"):
    """Next-24h forecast for one building. meter = electricity_kwh | water_lpm"""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    if not model_exists(building_id, meter):
        raise HTTPException(status_code=503, detail=f"Model for {building_id}/{meter} is still training")

    forecast_values = get_baseline_forecast(building_id, meter)
    return {
        "building_id": building_id,
        "meter": meter,
        "hourly_forecast": [round(float(v), 2) for v in forecast_values],
        "daily_total": round(float(forecast_values.sum()), 2),
    }


# ---------------------------------------------------------------------
@app.get("/whatif/{building_id}")
def whatif(building_id: str, scenario: str = "led_swap", num_panels: int = 200):
    """Run a what-if scenario. scenario = led_swap | solar_panels | classes_online"""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    if not model_exists(building_id, "electricity_kwh"):
        raise HTTPException(status_code=503, detail=f"Electricity model for {building_id} is still training")

    baseline_elec = get_baseline_forecast(building_id, "electricity_kwh")

    if scenario == "led_swap":
        result = scenario_led_swap(baseline_elec)
    elif scenario == "solar_panels":
        result = scenario_solar_panels(baseline_elec, num_panels=num_panels)
    elif scenario == "classes_online":
        if not model_exists(building_id, "water_lpm"):
            raise HTTPException(status_code=503, detail=f"Water model for {building_id} is still training")
        baseline_water = get_baseline_forecast(building_id, "water_lpm")
        result = scenario_classes_online(baseline_elec, baseline_water)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown scenario '{scenario}'")

    # Strip numpy arrays down to plain lists so FastAPI can return them as JSON
    clean_result = {}
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            clean_result[key] = [round(float(v), 2) for v in value.tolist()]
        elif isinstance(value, (int, float, np.floating, np.integer)):
            clean_result[key] = round(float(value), 2)
        else:
            clean_result[key] = value

    clean_result["building_id"] = building_id
    return clean_result


# ---------------------------------------------------------------------
@app.get("/cost/{building_id}")
def cost_breakdown(building_id: str, period: str = "daily"):
    """Electricity + water cost projection, compared against the building's
    own 30-day historical average. period = daily | weekly | monthly"""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    if not model_exists(building_id, "electricity_kwh") or not model_exists(building_id, "water_lpm"):
        raise HTTPException(status_code=503, detail=f"Models for {building_id} are still training")

    try:
        return compute_cost_breakdown(building_id, period)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------------------
@app.get("/carbon/{building_id}")
def carbon_tracker(building_id: str, period: str = "daily"):
    """CO2 emissions projection (electricity only), compared against the
    building's own 30-day historical average, plus an annualized
    trees-equivalent figure. period = daily | weekly | monthly"""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    if not model_exists(building_id, "electricity_kwh"):
        raise HTTPException(status_code=503, detail=f"Electricity model for {building_id} is still training")

    try:
        return compute_carbon_tracker(building_id, period)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------------------
@app.get("/heatmap")
def heatmap():
    """Efficiency status per building: compares tomorrow's predicted average
    usage to that building's own historical average (stored in the model
    checkpoint). green = efficient, yellow = normal, red = wasteful."""
    result = []
    for b in VALID_BUILDINGS:
        if not model_exists(b, "electricity_kwh"):
            result.append({"building_id": b, "status": "training_pending"})
            continue

        checkpoint = torch.load(f"models/lstm_{b}_electricity_kwh.pt", map_location="cpu")
        historical_mean = checkpoint["mean"]

        forecast_values = get_baseline_forecast(b, "electricity_kwh")
        predicted_mean = float(forecast_values.mean())

        ratio = predicted_mean / historical_mean if historical_mean > 0 else 1.0
        if ratio > 1.15:
            status = "red"       # predicted usage notably above normal
        elif ratio < 0.85:
            status = "green"     # predicted usage notably below normal
        else:
            status = "yellow"    # roughly normal

        result.append({
            "building_id": b,
            "status": status,
            "predicted_avg_kwh": round(predicted_mean, 2),
            "historical_avg_kwh": round(float(historical_mean), 2),
        })

    return result


# ---------------------------------------------------------------------
# LIVE INGESTION — WebSocket + live data endpoints
# ---------------------------------------------------------------------
@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket):
    """Streams live sensor readings and anomaly alerts as they arrive.
    Each message is JSON: {"type": "reading" | "anomaly_alert", "data": {...}}"""
    await manager.connect(websocket)
    try:
        while True:
            # We don't expect the client to send anything; just keep the
            # connection open and let broadcast() push messages to it.
            # This also lets us detect disconnects via the receive call.
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.get("/live/latest")
def live_latest(building_id: str = None, limit: int = 50):
    """Most recent readings, optionally filtered by building."""
    if building_id and building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")

    df = db.get_latest_readings(building_id=building_id, limit=limit)
    return df.to_dict(orient="records")


@app.get("/live/anomalies")
def live_anomalies(limit: int = 20):
    """Recently flagged anomalies from the live stream (persisted in SQLite,
    so this survives an API restart)."""
    df = db.get_recent_detected_anomalies(limit=limit)
    return df.to_dict(orient="records")


@app.get("/kafka/status")
def kafka_status():
    """Is the Kafka consumer connected and processing messages?"""
    return kafka_consumer.status
