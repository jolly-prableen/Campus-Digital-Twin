"""
Campus Digital Twin — Unit Tests
================================
Pytest suite covering API endpoints, models, what-if scenarios, GNN, RL, student view, and auth.

Run:
    pytest tests/ -v
    pytest tests/ -v --tb=short   (shorter tracebacks)
"""

import os
import sys
import numpy as np
import pytest

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient

# Set env before importing api
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from api import app
from app.config import VALID_BUILDINGS, ELECTRICITY_TARIFF_INR_PER_KWH, GRID_EMISSION_FACTOR_KG_PER_KWH
from app.auth import create_token

client = TestClient(app)


def admin_headers():
    token = create_token("admin")
    return {"Authorization": f"Bearer {token}"}


def student_headers():
    token = create_token("student")
    return {"Authorization": f"Bearer {create_token('student')}"}


# =====================================================================
# 1. Auth
# =====================================================================
class TestAuth:
    def test_login_admin(self):
        r = client.post("/auth/login?username=admin&password=admin123")
        assert r.status_code == 200
        data = r.json()
        assert "access_token" in data
        assert data["role"] == "admin"

    def test_login_student(self):
        r = client.post("/auth/login?username=student&password=student123")
        assert r.status_code == 200
        data = r.json()
        assert data["role"] == "student"

    def test_login_invalid(self):
        r = client.post("/auth/login?username=admin&password=wrong")
        assert r.status_code == 401

    def test_protected_no_token(self):
        r = client.get("/forecast/TT")
        assert r.status_code == 401

    def test_protected_bad_token(self):
        r = client.get("/forecast/TT", headers={"Authorization": "Bearer invalidtoken"})
        assert r.status_code == 401

    def test_student_cannot_access_admin(self):
        r = client.get("/whatif/TT", headers=student_headers())
        assert r.status_code == 403

    def test_admin_can_access_all(self):
        r = client.get("/forecast/TT", headers=admin_headers())
        assert r.status_code == 200


# =====================================================================
# 2. Core API Endpoints
# =====================================================================
class TestCoreEndpoints:
    def test_root(self):
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_buildings(self):
        r = client.get("/buildings")
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 8
        for b in data:
            assert "building_id" in b
            assert "electricity_model_ready" in b
            assert "water_model_ready" in b

    def test_buildings_ids(self):
        r = client.get("/buildings")
        ids = [b["building_id"] for b in r.json()]
        assert set(ids) == set(VALID_BUILDINGS)

    def test_forecast_valid(self):
        r = client.get("/forecast/TT", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["building_id"] == "TT"
        assert len(data["hourly_forecast"]) == 24
        assert data["daily_total"] > 0

    def test_forecast_water(self):
        r = client.get("/forecast/TT?meter=water_lpm", headers=admin_headers())
        assert r.status_code == 200
        assert r.json()["meter"] == "water_lpm"

    def test_forecast_unknown_building(self):
        r = client.get("/forecast/INVALID", headers=admin_headers())
        assert r.status_code == 404

    def test_heatmap(self):
        r = client.get("/heatmap", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 8
        for entry in data:
            assert entry["status"] in ("green", "yellow", "red", "training_pending")

    def test_leaderboard(self):
        r = client.get("/leaderboard", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert "leaderboard" in data
        assert len(data["leaderboard"]) == 8

    def test_leaderboard_invalid_days(self):
        r = client.get("/leaderboard?days=0", headers=admin_headers())
        assert r.status_code == 400
        r2 = client.get("/leaderboard?days=100", headers=admin_headers())
        assert r2.status_code == 400


# =====================================================================
# 3. What-If Scenarios
# =====================================================================
class TestWhatIf:
    SCENARIOS = [
        "led_swap", "solar_panels", "classes_online", "time_of_use",
        "rainwater_harvesting", "occupancy_optimization",
        "canteen_one_sitting", "demand_response",
    ]

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_scenario_valid(self, scenario):
        r = client.get(f"/whatif/TT?scenario={scenario}", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["building_id"] == "TT"
        assert len(data) > 1

    def test_unknown_scenario(self):
        r = client.get("/whatif/TT?scenario=bogus", headers=admin_headers())
        assert r.status_code == 400

    def test_unknown_building(self):
        r = client.get("/whatif/INVALID?scenario=led_swap", headers=admin_headers())
        assert r.status_code == 404

    def test_solar_panels_custom_count(self):
        r = client.get("/whatif/TT?scenario=solar_panels&num_panels=100", headers=admin_headers())
        assert r.status_code == 200


# =====================================================================
# 4. Cost & Carbon
# =====================================================================
class TestCostCarbon:
    def test_cost_breakdown(self):
        r = client.get("/cost/TT", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert "electricity" in data
        assert "water" in data
        assert data["total_cost_inr"] > 0

    def test_cost_weekly(self):
        r = client.get("/cost/TT?period=weekly", headers=admin_headers())
        assert r.status_code == 200
        assert r.json()["period"] == "weekly"

    def test_carbon_tracker(self):
        r = client.get("/carbon/TT", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["electricity"]["co2_kg"] > 0
        assert data["trees_equivalent_annual"] > 0

    def test_carbon_invalid_period(self):
        r = client.get("/cost/TT?period=hourly", headers=admin_headers())
        assert r.status_code == 400


# =====================================================================
# 5. GNN Endpoints
# =====================================================================
class TestGNN:
    def test_cascade(self):
        r = client.get("/gnn/cascade", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert len(data["matrix"]) == 8
        assert len(data["strongest_links"]) > 0

    def test_load_optimization(self):
        r = client.get("/gnn/load_optimization", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert len(data["allocations"]) == 8

    def test_anomaly_propagation(self):
        r = client.get("/gnn/anomaly_propagation", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert len(data["scores"]) == 8
        assert "propagation_detected" in data


# =====================================================================
# 6. RL Recommendations
# =====================================================================
class TestRL:
    def test_recommendations_valid(self):
        r = client.get("/recommendations/TT", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["building_id"] == "TT"
        assert "primary_recommendation" in data
        assert len(data["all_recommendations"]) == 3

    def test_recommendations_unknown(self):
        r = client.get("/recommendations/INVALID", headers=admin_headers())
        assert r.status_code == 404


# =====================================================================
# 7. Student View
# =====================================================================
class TestStudentView:
    def test_student_buildings(self):
        r = client.get("/student/buildings")
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 8
        for card in data:
            assert "status" in card
            assert "daily_kwh" in card
            assert "impact" in card

    def test_student_tips(self):
        r = client.get("/student/tips")
        assert r.status_code == 200
        data = r.json()
        assert "tips" in data
        assert len(data["tips"]) > 0

    def test_student_leaderboard(self):
        r = client.get("/student/leaderboard")
        assert r.status_code == 200
        data = r.json()
        assert len(data["entries"]) == 8
        assert "points_system" in data

    def test_student_impact(self):
        r = client.get("/student/impact")
        assert r.status_code == 200
        data = r.json()
        assert data["daily_kwh"] > 0
        assert "relatable_impact" in data
        assert "savings_if_10pct_reduction" in data

    def test_student_challenge(self):
        r = client.get("/student/challenge")
        assert r.status_code == 200
        data = r.json()
        assert "challenge" in data
        assert data["target_kwh_saved"] > 0


# =====================================================================
# 8. Live & Kafka
# =====================================================================
class TestLive:
    def test_live_latest(self):
        r = client.get("/live/latest", headers=admin_headers())
        assert r.status_code == 200

    def test_live_anomalies(self):
        r = client.get("/live/anomalies", headers=admin_headers())
        assert r.status_code == 200

    def test_kafka_status(self):
        r = client.get("/kafka/status")
        assert r.status_code == 200


# =====================================================================
# 9. Monitoring
# =====================================================================
class TestMonitoring:
    def test_health(self):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] in ("healthy", "degraded", "unhealthy")
        assert "checks" in data
        assert "database" in data["checks"]
        assert "models" in data["checks"]

    def test_health_database(self):
        r = client.get("/health")
        db = r.json()["checks"]["database"]
        assert db["status"] == "healthy"
        assert db["rows"] > 0

    def test_metrics(self):
        r = client.get("/metrics")
        assert r.status_code == 200
        assert "api_uptime_seconds" in r.text
        assert "api_requests_total" in r.text

    def test_metrics_format(self):
        r = client.get("/metrics")
        assert r.headers["content-type"] == "text/plain; charset=utf-8"


# =====================================================================
# 10. Retraining
# =====================================================================
class TestRetrain:
    def test_retrain_status(self):
        r = client.get("/admin/retrain/status", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert "new_readings_since_retrain" in data
        assert "lstm_threshold" in data

    def test_retrain_requires_admin(self):
        r = client.get("/admin/retrain/status", headers=student_headers())
        assert r.status_code == 403

    def test_retrain_trigger_force(self):
        from app.retrain import _new_readings_count
        r = client.post("/admin/retrain?force=true&building_id=INVALID", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["triggered"] is True


# =====================================================================
# 11. Model Unit Tests (non-API)
# =====================================================================
class TestModels:
    def test_gnn_graph_build(self):
        from app.ml.gnn_model import build_campus_graph
        graph = build_campus_graph()
        assert graph["node_features"].shape == (8, 5)
        assert graph["edge_index"].shape[0] == 2
        assert graph["adjacency"].shape == (8, 8)

    def test_gnn_forward(self):
        from app.ml.gnn_model import CampusGNN, build_campus_graph
        graph = build_campus_graph()
        model = CampusGNN(node_features=5, hidden_dim=32, n_heads=4)
        model.eval()
        with __import__("torch").no_grad():
            out = model(graph["node_features"], graph["edge_index"], task="cascade")
            assert out.shape == (8, 8)
            out2 = model(graph["node_features"], graph["edge_index"], task="load_optimization")
            assert out2.shape == (8,)
            out3 = model(graph["node_features"], graph["edge_index"], task="anomaly_propagation")
            assert out3.shape == (8,)

    def test_rl_environment(self):
        from app.ml.rl_environment import CampusEnergyEnv
        env = CampusEnergyEnv("TT")
        state = env.reset()
        assert len(state) == 3
        reward, next_state, done, info = env.step(0)
        assert isinstance(reward, (int, float))
        assert len(next_state) == 3

    def test_rl_q_table_shape(self):
        q = np.load("models/q_table_TT.npy")
        assert q.shape == (288, 5)

    def test_whatif_constants(self):
        from app.config import ELECTRICITY_TARIFF_INR_PER_KWH, GRID_EMISSION_FACTOR_KG_PER_KWH
        assert ELECTRICITY_TARIFF_INR_PER_KWH > 0
        assert GRID_EMISSION_FACTOR_KG_PER_KWH > 0
        assert len(VALID_BUILDINGS) == 8


# =====================================================================
# 12. Weather
# =====================================================================
class TestWeather:
    def test_weather_current_fallback(self):
        from app.api.weather import get_current_weather, _fallback_weather
        fb = _fallback_weather()
        assert "temperature_c" in fb
        assert "humidity_pct" in fb

    def test_weather_code_to_text(self):
        from app.api.weather import _weather_code_to_text
        assert _weather_code_to_text(0) == "Clear sky"
        assert _weather_code_to_text(61) == "Slight rain"
        assert "code" in _weather_code_to_text(999)

    def test_weather_correlation_insufficient(self):
        from app.api.weather import get_weather_correlation
        r = get_weather_correlation("NONEXISTENT")
        assert r["status"] == "error"

    def test_weather_forecast_invalid_days(self):
        r = client.get("/weather/forecast?days=20", headers=admin_headers())
        assert r.status_code == 400

    def test_weather_current_endpoint(self):
        r = client.get("/weather/current", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert "status" in data

    def test_weather_forecast_endpoint(self):
        r = client.get("/weather/forecast?days=3", headers=admin_headers())
        assert r.status_code == 200


# =====================================================================
# 13. Scheduled Reports
# =====================================================================
class TestScheduler:
    def test_schedule_status(self):
        from app.scheduler import get_schedule_status
        status = get_schedule_status()
        assert "schedules" in status
        assert "daily" in status["schedules"]
        assert "weekly" in status["schedules"]
        assert "monthly" in status["schedules"]

    def test_schedule_status_endpoint(self):
        r = client.get("/reports/schedule", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert "schedules" in data

    def test_trigger_report_invalid_type(self):
        r = client.post("/reports/schedule/trigger?report_type=invalid", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data.get("status") == "error"

    def test_scheduler_requires_admin(self):
        r = client.get("/reports/schedule", headers=student_headers())
        assert r.status_code == 403


# =====================================================================
# 14. Predictive Maintenance
# =====================================================================
class TestMaintenance:
    def test_maintenance_schedule_endpoint(self):
        r = client.get("/maintenance", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert "buildings" in data
        assert "summary" in data
        assert len(data["buildings"]) == 8

    def test_building_maintenance_endpoint(self):
        r = client.get("/maintenance/TT", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["building_id"] == "TT"
        assert "systems" in data
        assert len(data["systems"]) == 3
        assert data["systems"][0]["system"] == "HVAC"

    def test_building_maintenance_invalid(self):
        r = client.get("/maintenance/FAKE", headers=admin_headers())
        assert r.status_code == 404

    def test_maintenance_assessment_unit(self):
        from app.api.maintenance import get_building_maintenance
        result = get_building_maintenance("TT")
        assert result["building_id"] == "TT"
        assert result["overall_risk"] in ("critical", "warning", "moderate", "low")
        assert len(result["anomaly_trend"]) == 4


# =====================================================================
# 15. Data Export
# =====================================================================
class TestExport:
    def test_export_readings_csv(self):
        r = client.get("/export/readings?building_id=TT&limit=10", headers=admin_headers())
        assert r.status_code == 200
        assert r.headers["content-type"] == "text/csv; charset=utf-8"

    def test_export_readings_excel(self):
        r = client.get("/export/readings?building_id=TT&limit=10&fmt=excel", headers=admin_headers())
        assert r.status_code == 200
        assert "spreadsheetml" in r.headers["content-type"]

    def test_export_readings_invalid_building(self):
        r = client.get("/export/readings?building_id=FAKE", headers=admin_headers())
        assert r.status_code == 404

    def test_export_anomalies_csv(self):
        r = client.get("/export/anomalies?limit=5", headers=admin_headers())
        assert r.status_code == 200
        assert "csv" in r.headers["content-type"]

    def test_export_summary(self):
        r = client.get("/export/summary?building_id=TT&days=180", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "total_readings" in data

    def test_export_requires_admin(self):
        r = client.get("/export/readings", headers=student_headers())
        assert r.status_code == 403


# =====================================================================
# 16. Building Comparison
# =====================================================================
class TestCompare:
    def test_compare_two_buildings(self):
        r = client.get("/compare?building_a=TT&building_b=SJT&days=7", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "building_a" in data
        assert "building_b" in data
        assert "comparison" in data

    def test_compare_invalid_building(self):
        r = client.get("/compare?building_a=TT&building_b=FAKE", headers=admin_headers())
        assert r.status_code == 404

    def test_efficiency_ranking(self):
        r = client.get("/compare/ranking?days=7", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert len(data["ranking"]) == 8
        assert data["ranking"][0]["efficiency_rank"] == 1

    def test_compare_multi(self):
        r = client.get("/compare/multi?buildings=TT,SJT,SMV&days=7", headers=admin_headers())
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["buildings_compared"] == 3
        assert "efficiency_matrix" in data

    def test_compare_student_access(self):
        r = client.get("/compare?building_a=TT&building_b=SJT", headers=student_headers())
        assert r.status_code == 200

    def test_efficiency_ranking_student(self):
        r = client.get("/compare/ranking", headers=student_headers())
        assert r.status_code == 200

    def test_compare_unit(self):
        from app.api.compare import compare_buildings
        result = compare_buildings("TT", "SJT", days=7)
        assert result["status"] == "ok"
        assert "comparison" in result
        assert "normalized_metrics" in result
