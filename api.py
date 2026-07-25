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
import time
import asyncio
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Depends
from fastapi.middleware.cors import CORSMiddleware

from app.ml.whatif import (
    get_baseline_forecast,
    scenario_led_swap,
    scenario_solar_panels,
    scenario_classes_online,
    scenario_time_of_use,
    scenario_rainwater_harvesting,
    scenario_occupancy_optimization,
    scenario_canteen_one_sitting,
    scenario_demand_response,
)
from app.config import VALID_BUILDINGS
import torch

import app.data.db as db
import app.live.kafka_consumer as kafka_consumer
from app.live.websocket_manager import manager
import datetime as _dt
from app.ml.cost_carbon import compute_cost_breakdown, compute_carbon_tracker, get_leaderboard
from app.config import GRID_EMISSION_FACTOR_KG_PER_KWH
from app.data.report_generator import generate_weekly_report
from app.cache import cache_get, cache_set, invalidate, cache_stats
from app.auth import create_token, verify_user, require_role, SECURITY_SCHEME, User
from app.monitoring import check_health, metrics, track_request

app = FastAPI(
    title="Campus Digital Twin API",
    openapi_security=[SECURITY_SCHEME],
)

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
# Request tracking middleware
# ---------------------------------------------------------------------
_SKIP_TRACKING = {"/health", "/metrics", "/", "/docs", "/openapi.json"}

@app.middleware("http")
async def track_requests(request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    if request.url.path not in _SKIP_TRACKING:
        track_request(request.url.path, request.method, response.status_code, duration)
    return response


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

    # Start scheduled report scheduler
    try:
        from app.scheduler import start_scheduler
        start_scheduler()
    except Exception as e:
        import logging
        logging.getLogger("api").warning(f"Scheduler failed to start: {e}")


# ---------------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "message": "Campus Digital Twin API is running"}


# ---------------------------------------------------------------------
# MONITORING — Health & Metrics
# ---------------------------------------------------------------------
@app.get("/health")
def health_check():
    """Comprehensive health check: database, models, cache, Kafka.
    Returns overall status + per-subsystem details."""
    return check_health()


@app.get("/metrics")
def metrics_endpoint():
    """Prometheus-compatible metrics in text exposition format.
    Tracks request counts, durations, cache hits, and system gauges."""
    from fastapi.responses import PlainTextResponse
    # Update gauges before export
    try:
        from app.cache import cache_stats
        cache_info = cache_stats()
        metrics.set_gauge("cache_size", cache_info.get("size", 0))
    except Exception:
        pass

    metrics.set_gauge("model_files_count", len([
        f for f in os.listdir("models") if f.endswith((".pt", ".npy"))
    ])) if os.path.exists("models") else metrics.set_gauge("model_files_count", 0)

    return PlainTextResponse(content=metrics.to_prometheus(), media_type="text/plain")


# ---------------------------------------------------------------------
# AUTH — Login endpoint
# ---------------------------------------------------------------------
@app.post("/auth/login")
def auth_login(username: str, password: str):
    """Authenticate and get a JWT token.
    - admin / admin123 : full access to all endpoints
    - student / student123 : read-only access to student + public endpoints"""
    user = verify_user(username, password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_token(username)
    return {
        "access_token": token,
        "token_type": "bearer",
        "role": user["role"],
        "name": user["name"],
        "expires_in_hours": 24,
    }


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
def forecast(building_id: str, meter: str = "electricity_kwh",
             user: User = Depends(require_role("admin", "student"))):
    """Next-24h forecast for one building. meter = electricity_kwh | water_lpm"""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    if not model_exists(building_id, meter):
        raise HTTPException(status_code=503, detail=f"Model for {building_id}/{meter} is still training")

    cache_key = f"forecast:{building_id}:{meter}"
    cached_result = cache_get(cache_key)
    if cached_result is not None:
        return cached_result

    forecast_values = get_baseline_forecast(building_id, meter)
    result = {
        "building_id": building_id,
        "meter": meter,
        "hourly_forecast": [round(float(v), 2) for v in forecast_values],
        "daily_total": round(float(forecast_values.sum()), 2),
    }
    cache_set(cache_key, result, ttl=300)
    return result


# ---------------------------------------------------------------------
@app.get("/whatif/{building_id}")
def whatif(building_id: str, scenario: str = "led_swap", num_panels: int = 200,
           user: User = Depends(require_role("admin"))):
    """Run a what-if scenario.
    scenario = led_swap | solar_panels | classes_online | time_of_use | rainwater_harvesting | occupancy_optimization | canteen_one_sitting | demand_response"""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    if not model_exists(building_id, "electricity_kwh"):
        raise HTTPException(status_code=503, detail=f"Electricity model for {building_id} is still training")

    from app.cache import cache_get, cache_set
    cache_key = f"whatif:{building_id}:{scenario}:{num_panels}"
    cached_result = cache_get(cache_key)
    if cached_result is not None:
        return cached_result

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
    elif scenario == "time_of_use":
        result = scenario_time_of_use(baseline_elec)
    elif scenario == "rainwater_harvesting":
        if not model_exists(building_id, "water_lpm"):
            raise HTTPException(status_code=503, detail=f"Water model for {building_id} is still training")
        baseline_water = get_baseline_forecast(building_id, "water_lpm")
        result = scenario_rainwater_harvesting(baseline_water)
    elif scenario == "occupancy_optimization":
        result = scenario_occupancy_optimization(baseline_elec)
    elif scenario == "canteen_one_sitting":
        if not model_exists(building_id, "water_lpm"):
            raise HTTPException(status_code=503, detail=f"Water model for {building_id} is still training")
        baseline_water = get_baseline_forecast(building_id, "water_lpm")
        result = scenario_canteen_one_sitting(baseline_elec, baseline_water)
    elif scenario == "demand_response":
        result = scenario_demand_response(baseline_elec)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown scenario '{scenario}'. Valid: led_swap, solar_panels, classes_online, time_of_use, rainwater_harvesting, occupancy_optimization, canteen_one_sitting, demand_response")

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
    cache_set(cache_key, clean_result, ttl=300)
    return clean_result


# ---------------------------------------------------------------------
@app.get("/cost/{building_id}")
def cost_breakdown(building_id: str, period: str = "daily",
                   user: User = Depends(require_role("admin"))):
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
def carbon_tracker(building_id: str, period: str = "daily",
                   user: User = Depends(require_role("admin"))):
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
@app.get("/leaderboard")
def leaderboard(days: int = 7,
                user: User = Depends(require_role("admin", "student"))):
    """Ranks all 8 buildings by improvement in electricity consumption
    over the last `days` days vs. the equivalent period before that.
    Most-improved (largest % reduction vs its own recent history) ranks
    #1 — buildings are only compared against themselves, not each other's
    absolute usage, so this is fair across differently-sized buildings.
    """
    if days < 1 or days > 90:
        raise HTTPException(status_code=400, detail="days must be between 1 and 90")

    from app.cache import cache_get, cache_set
    cache_key = f"leaderboard:{days}"
    cached_result = cache_get(cache_key)
    if cached_result is not None:
        return cached_result
    result = get_leaderboard(days=days)
    cache_set(cache_key, result, ttl=300)
    return result


# ---------------------------------------------------------------------
@app.get("/heatmap")
def heatmap(user: User = Depends(require_role("admin", "student"))):
    """Efficiency status per building: compares tomorrow's predicted average
    usage to that building's own historical average (stored in the model
    checkpoint). green = efficient, yellow = normal, red = wasteful."""
    from app.cache import cache_get, cache_set
    cached_result = cache_get("heatmap:all")
    if cached_result is not None:
        return cached_result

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

    cache_set("heatmap:all", result, ttl=300)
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
def live_latest(building_id: str = None, limit: int = 50,
                user: User = Depends(require_role("admin"))):
    """Most recent readings, optionally filtered by building."""
    if building_id and building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")

    df = db.get_latest_readings(building_id=building_id, limit=limit)
    return df.to_dict(orient="records")


@app.get("/live/anomalies")
def live_anomalies(limit: int = 20,
                   user: User = Depends(require_role("admin"))):
    """Recently flagged anomalies from the live stream (persisted in SQLite,
    so this survives an API restart)."""
    df = db.get_recent_detected_anomalies(limit=limit)
    return df.to_dict(orient="records")


@app.get("/kafka/status")
def kafka_status():
    """Is the Kafka consumer connected and processing messages?"""
    return kafka_consumer.status


@app.get("/cache/stats")
def cache_stats_endpoint():
    """Cache statistics — backend type, memory usage, key count."""
    return cache_stats()


# ---------------------------------------------------------------------
# ADMIN — Model retraining
# ---------------------------------------------------------------------
@app.get("/admin/retrain/status")
def retrain_status(user: User = Depends(require_role("admin"))):
    """Current retraining status: new readings count, thresholds, last retrain times."""
    from app.retrain import get_retrain_status
    return get_retrain_status()


@app.post("/admin/retrain")
def retrain_trigger(building_id: str = None, force: bool = False,
                    user: User = Depends(require_role("admin"))):
    """Trigger model retraining. By default, respects threshold (96 new readings).
    Use force=true to retrain immediately regardless of data count.
    Optionally specify building_id to retrain only one building."""
    from app.retrain import trigger_retrain
    results = trigger_retrain(building_id=building_id, force=force)
    return {
        "triggered": True,
        "building_id": building_id,
        "force": force,
        "results": results,
    }


# ---------------------------------------------------------------------
# REPORTS — Weekly PDF Report
# ---------------------------------------------------------------------
@app.get("/reports/weekly")
def weekly_report(days: int = 7,
                  user: User = Depends(require_role("admin"))):
    """Generate and download a weekly sustainability PDF report.
    Includes executive summary, building breakdown, anomaly summary,
    and auto-generated recommendations."""
    if days < 1 or days > 30:
        raise HTTPException(status_code=400, detail="days must be between 1 and 30")

    try:
        file_path = generate_weekly_report(days=days)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate report: {e}")

    from fastapi.responses import FileResponse
    filename = os.path.basename(file_path)
    return FileResponse(
        path=file_path,
        media_type="application/pdf",
        filename=filename,
    )


# ---------------------------------------------------------------------
# CARBON LIVE — Real-time CO2 counter
# ---------------------------------------------------------------------
@app.get("/carbon/live")
def carbon_live(user: User = Depends(require_role("admin"))):
    """Real-time campus-wide CO2 counter. Returns today's cumulative CO2
    emissions from electricity, an hourly breakdown for today so far,
    and the current run rate projected to end-of-day."""
    today_str = _dt.date.today().isoformat()
    total_co2_kg = 0.0
    hourly_breakdown = []

    for bid in VALID_BUILDINGS:
        df = db.get_latest_readings(building_id=bid, limit=96 * 5)
        if df.empty:
            continue

        df["timestamp"] = _dt.datetime.fromisoformat(df["timestamp"]) if "timestamp" in df.columns else df.index
        if "timestamp" not in df.columns:
            continue

        df = df.set_index("timestamp")
        today = df[df.index.date == _dt.date.today()]

        for _, row in today.iterrows():
            if row.get("meter") == "electricity_kwh":
                val = float(row.get("value", 0))
                total_co2_kg += val * GRID_EMISSION_FACTOR_KG_PER_KWH

        hour_rows = today[today.get("meter") == "electricity_kwh"] if "meter" in today.columns else today
        if "value" in today.columns and "meter" in today.columns:
            elec_today = today[today["meter"] == "electricity_kwh"]
            for hour in range(24):
                hour_data = elec_today[elec_today.index.hour == hour]
                if not hour_data.empty:
                    hourly_breakdown.append({
                        "hour": hour,
                        "co2_kg": round(float(hour_data["value"].sum()) * GRID_EMISSION_FACTOR_KG_PER_KWH, 4),
                    })

    now = _dt.datetime.now()
    hours_elapsed = now.hour + now.minute / 60
    run_rate_kg_per_hour = total_co2_kg / hours_elapsed if hours_elapsed > 0 else 0
    projected_eod_kg = run_rate_kg_per_hour * 24

    return {
        "date": today_str,
        "cumulative_co2_kg": round(total_co2_kg, 2),
        "hours_elapsed": round(hours_elapsed, 2),
        "run_rate_kg_per_hour": round(run_rate_kg_per_hour, 4),
        "projected_eod_co2_kg": round(projected_eod_kg, 2),
        "hourly_breakdown": hourly_breakdown,
        "note": "CO2 calculated using grid emission factor of 0.82 kg CO2/kWh",
    }


# ---------------------------------------------------------------------
# RECOMMENDATIONS — RL Agent daily actions
# ---------------------------------------------------------------------
@app.get("/recommendations/{building_id}")
def get_recommendations(building_id: str,
                        user: User = Depends(require_role("admin"))):
    """AI-generated energy management recommendations for a building.
    Uses the trained RL agent to suggest optimal actions for today."""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")

    q_table_path = f"models/q_table_{building_id}.npy"
    if not os.path.exists(q_table_path):
        raise HTTPException(status_code=503,
                            detail=f"RL agent for {building_id} not yet trained. "
                                   f"Run: python train_rl_agent.py")

    from app.ml.rl_environment import CampusEnergyEnv
    env = CampusEnergyEnv(building_id=building_id)
    q_table = np.load(q_table_path)
    state = env.reset()
    state_idx = env._discretize(state)

    action_probs = q_table[state_idx]
    best_action_idx = int(np.argmax(action_probs))
    action_name = env.action_names[best_action_idx]

    action_descriptions = {
        0: "Reduce HVAC load during low-occupancy hours",
        1: "Switch to energy-efficient lighting mode",
        2: "Deferrable load shifting to off-peak hours",
        3: "Optimize water recycling system usage",
        4: "Normal operation — no changes needed",
    }

    reward, next_state, done, info = env.step(best_action_idx)

    recommendations_list = []
    sorted_actions = np.argsort(-action_probs)
    for a_idx in sorted_actions[:3]:
        recommendations_list.append({
            "action": env.action_names[a_idx],
            "description": action_descriptions.get(a_idx, ""),
            "q_value": round(float(action_probs[a_idx]), 4),
            "priority": "high" if a_idx == sorted_actions[0] else "medium",
        })

    return {
        "building_id": building_id,
        "current_state": {
            "time_of_day": _dt.datetime.now().strftime("%H:%M"),
            "occupancy_level": round(float(env.current_occupancy), 2),
            "temperature_c": round(float(env.current_temp), 1),
        },
        "primary_recommendation": {
            "action": action_name,
            "description": action_descriptions.get(best_action_idx, ""),
            "q_value": round(float(action_probs[best_action_idx]), 4),
            "expected_reward": round(float(reward), 4),
        },
        "all_recommendations": recommendations_list,
        "note": "Recommendations based on Q-learning agent trained on historical data. "
                "Action priorities reflect Q-values (higher = more beneficial in this state).",
    }


# ---------------------------------------------------------------------
# GNN — Graph Neural Network endpoints
# ---------------------------------------------------------------------
@app.get("/gnn/cascade")
def gnn_cascade(user: User = Depends(require_role("admin"))):
    """Predicts pairwise energy cascade influence between buildings.
    Shows how changes in one building's usage ripple to its neighbors
    through shared infrastructure (HVAC, power grid, water systems)."""
    from app.ml.gnn_inference import predict_cascade
    from app.cache import cache_get, cache_set
    cached_result = cache_get("gnn:cascade")
    if cached_result is not None:
        return cached_result
    try:
        result = predict_cascade()
        cache_set("gnn:cascade", result, ttl=300)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/gnn/load_optimization")
def gnn_load_optimization(user: User = Depends(require_role("admin"))):
    """Suggests optimal campus-wide load allocation across buildings.
    Uses the GNN's learned graph structure to distribute energy demand
    efficiently, considering building interdependencies."""
    from app.ml.gnn_inference import predict_load_optimization
    from app.cache import cache_get, cache_set
    cached_result = cache_get("gnn:load_opt")
    if cached_result is not None:
        return cached_result
    try:
        result = predict_load_optimization()
        cache_set("gnn:load_opt", result, ttl=300)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/gnn/anomaly_propagation")
def gnn_anomaly_propagation(user: User = Depends(require_role("admin"))):
    """Detects anomalies using inter-building graph patterns.
    Combines isolated anomaly detection with neighborhood context:
    if building A shows an anomaly AND its connected neighbors also
    show unusual patterns, confidence increases — catching anomalies
    that isolated detection might miss."""
    from app.ml.gnn_inference import predict_anomaly_propagation
    from app.cache import cache_get, cache_set
    cached_result = cache_get("gnn:anomaly")
    if cached_result is not None:
        return cached_result
    try:
        result = predict_anomaly_propagation()
        cache_set("gnn:anomaly", result, ttl=300)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


# ---------------------------------------------------------------------
# STUDENT VIEW — simplified student-facing endpoints
# ---------------------------------------------------------------------
@app.get("/student/buildings")
def student_buildings():
    """Simplified building status cards for the student dashboard.
    Shows green/yellow/red status, daily usage, cost, and relatable
    impact metrics (phones charged, TV hours, etc.)."""
    from app.api.student_view import get_building_cards
    return get_building_cards()


@app.get("/student/tips")
def student_tips():
    """Contextual energy-saving tips based on current campus conditions.
    High-priority tips appear when buildings are flagged red."""
    from app.api.student_view import get_energy_tips
    return get_energy_tips()


@app.get("/student/leaderboard")
def student_leaderboard():
    """Gamified building leaderboard ranked by eco-points.
    Buildings earn points for reducing energy consumption week-over-week.
    Includes badges: Seedling, Sprout, Tree Hugger, Guardian, Champion."""
    from app.api.student_view import get_campus_leaderboard
    return get_campus_leaderboard()


@app.get("/student/impact")
def student_impact():
    """Campus-wide energy impact translated into relatable metrics:
    phones charged, TV hours, trees needed to offset CO2, and
    potential savings from a 10% reduction."""
    from app.api.student_view import get_campus_impact
    return get_campus_impact()


@app.get("/student/challenge")
def student_challenge():
    """Today's campus-wide energy saving challenge.
    A daily goal to motivate collective action."""
    from app.api.student_view import get_daily_challenge
    return get_daily_challenge()


# ---------------------------------------------------------------------
# WEATHER — Open-Meteo integration
# ---------------------------------------------------------------------
@app.get("/weather/current")
def weather_current(user: User = Depends(require_role("admin", "student"))):
    """Current weather conditions for VIT Vellore campus.
    Temperature, humidity, wind speed, precipitation from Open-Meteo API."""
    from app.api.weather import get_current_weather
    from app.cache import cache_get, cache_set
    cached_result = cache_get("weather:current")
    if cached_result is not None:
        return cached_result
    result = get_current_weather()
    cache_set("weather:current", result, ttl=1800)
    return result


@app.get("/weather/forecast")
def weather_forecast(days: int = 7, user: User = Depends(require_role("admin", "student"))):
    """Multi-day hourly weather forecast for VIT Vellore.
    Includes temperature, humidity, precipitation probability, wind, and UV index."""
    if days < 1 or days > 14:
        raise HTTPException(status_code=400, detail="days must be between 1 and 14")
    from app.api.weather import get_weather_forecast
    from app.cache import cache_get, cache_set
    cache_key = f"weather:forecast:{days}"
    cached_result = cache_get(cache_key)
    if cached_result is not None:
        return cached_result
    result = get_weather_forecast(days=days)
    cache_set(cache_key, result, ttl=1800)
    return result


@app.get("/weather/correlation/{building_id}")
def weather_correlation(building_id: str, days: int = 30,
                        user: User = Depends(require_role("admin"))):
    """Correlate weather temperature with a building's electricity consumption.
    Identifies HVAC-driven load vs occupancy-driven patterns."""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    from app.api.weather import get_weather_correlation
    return get_weather_correlation(building_id, days=days)


@app.get("/weather/energy_impact/{building_id}")
def weather_energy_impact(building_id: str, days: int = 7,
                          user: User = Depends(require_role("admin"))):
    """Compare energy usage on hot vs cool days to quantify HVAC impact."""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    from app.api.weather import get_energy_weather_impact
    return get_energy_weather_impact(building_id, days=days)


# ---------------------------------------------------------------------
# SCHEDULED REPORTS — Auto-generation
# ---------------------------------------------------------------------
@app.get("/reports/schedule")
def report_schedule_status(user: User = Depends(require_role("admin"))):
    """Status of the automated report scheduler.
    Shows active jobs, next run times, and recent generation history."""
    from app.scheduler import get_schedule_status
    return get_schedule_status()


@app.post("/reports/schedule/trigger")
def report_schedule_trigger(report_type: str = "weekly",
                            user: User = Depends(require_role("admin"))):
    """Manually trigger a scheduled report without waiting for cron.
    report_type = daily | weekly | monthly"""
    from app.scheduler import trigger_scheduled_report
    result = trigger_scheduled_report(report_type)
    return result


# ---------------------------------------------------------------------
# PREDICTIVE MAINTENANCE
# ---------------------------------------------------------------------
@app.get("/maintenance")
def maintenance_schedule(user: User = Depends(require_role("admin"))):
    """Building maintenance priority list. Ranks all buildings by risk
    based on anomaly frequency, seasonal stress, and equipment patterns."""
    from app.api.maintenance import get_maintenance_schedule
    return get_maintenance_schedule()


@app.get("/maintenance/{building_id}")
def building_maintenance(building_id: str, user: User = Depends(require_role("admin"))):
    """Detailed maintenance assessment for a single building.
    Covers HVAC, lighting, and plumbing systems with risk levels
    and recommended actions."""
    if building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    from app.api.maintenance import get_building_maintenance
    return get_building_maintenance(building_id)


# ---------------------------------------------------------------------
# DATA EXPORT — CSV / Excel
# ---------------------------------------------------------------------
@app.get("/export/readings")
def export_readings(building_id: str = None, meter_type: str = None,
                    start_date: str = None, end_date: str = None,
                    limit: int = 5000, fmt: str = "csv",
                    user: User = Depends(require_role("admin"))):
    """Export sensor readings as CSV or Excel.
    Filters: building_id, meter_type, start_date (ISO), end_date (ISO).
    fmt = csv | excel"""
    if building_id and building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    if limit < 1 or limit > 100000:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 100000")

    if fmt == "excel":
        from app.api.export import export_readings_excel
        buffer = export_readings_excel(building_id, meter_type, start_date, end_date, limit)
        if buffer is None:
            raise HTTPException(status_code=404, detail="No data found for the specified filters")
        from fastapi.responses import StreamingResponse
        return StreamingResponse(
            buffer,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f"attachment; filename=readings_{building_id or 'all'}.xlsx"},
        )
    else:
        from app.api.export import export_readings_csv
        result = export_readings_csv(building_id, meter_type, start_date, end_date, limit)
        from fastapi.responses import Response
        return Response(
            content=result["csv"],
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=readings_{building_id or 'all'}.csv"},
        )


@app.get("/export/anomalies")
def export_anomalies(building_id: str = None, meter_type: str = None,
                     start_date: str = None, end_date: str = None,
                     limit: int = 5000, user: User = Depends(require_role("admin"))):
    """Export detected anomalies as CSV."""
    if building_id and building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    from app.api.export import export_anomalies_csv
    result = export_anomalies_csv(building_id, meter_type, start_date, end_date, limit)
    from fastapi.responses import Response
    return Response(
        content=result["csv"],
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=anomalies.csv"},
    )


@app.get("/export/summary")
def export_summary(building_id: str = None, days: int = 30,
                   user: User = Depends(require_role("admin"))):
    """Statistical summary of readings for a period (JSON).
    Useful for quick analysis before downloading full data."""
    if building_id and building_id not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_id}'")
    from app.api.export import export_summary as build_summary
    return build_summary(building_id=building_id, days=days)


# ---------------------------------------------------------------------
# BUILDING COMPARISON — Side-by-side analytics
# ---------------------------------------------------------------------
@app.get("/compare")
def compare_two(building_a: str = "TT", building_b: str = "SJT", days: int = 7,
                user: User = Depends(require_role("admin", "student"))):
    """Compare two buildings side by side. Normalized by area and occupancy.
    Shows efficiency ranking, cost/CO2 differences, and potential savings."""
    if building_a not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_a}'")
    if building_b not in VALID_BUILDINGS:
        raise HTTPException(status_code=404, detail=f"Unknown building '{building_b}'")
    if days < 1 or days > 90:
        raise HTTPException(status_code=400, detail="days must be between 1 and 90")
    from app.api.compare import compare_buildings
    result = compare_buildings(building_a, building_b, days=days)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result["message"])
    return result


@app.get("/compare/ranking")
def efficiency_ranking(days: int = 7, user: User = Depends(require_role("admin", "student"))):
    """Rank all buildings by energy efficiency (kWh per sqft per day).
    Normalized ranking that fairly compares buildings of different sizes."""
    if days < 1 or days > 90:
        raise HTTPException(status_code=400, detail="days must be between 1 and 90")
    from app.api.compare import get_efficiency_ranking
    return get_efficiency_ranking(days=days)


@app.get("/compare/multi")
def compare_multi(buildings: str = None, days: int = 7,
                  user: User = Depends(require_role("admin"))):
    """Compare 3+ buildings at once. Pass comma-separated building IDs.
    Returns pairwise efficiency matrix and campus totals.
    Example: /compare/multi?buildings=TT,SJT,SMV,MB"""
    if buildings:
        building_list = [b.strip() for b in buildings.split(",")]
    else:
        building_list = list(VALID_BUILDINGS)
    from app.api.compare import compare_multi as multi_compare
    result = multi_compare(building_ids=building_list, days=days)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result["message"])
    return result
