# Campus Digital Twin

AI-powered backend for a campus digital twin of **VIT Vellore**. The system forecasts electricity and water usage, detects anomalies, simulates sustainability what-if scenarios, streams live readings, tracks cost and carbon, generates PDF reports, and exposes everything through a FastAPI API.

## Project Scope

- Campus: VIT Vellore
- Buildings: `TT`, `SMV`, `SJT`, `PRP`, `MB`, `GDN`, `CDMM`, `CBMR`
- Data: synthetic historical data + Kafka replay for live simulation
- Backend only: frontend/dashboard can consume the API and WebSocket endpoints

## Features

- 24-hour forecasting with LSTM models
- Real-time anomaly detection with XGBoost
- 8 what-if sustainability scenarios
- Kafka + WebSocket live ingestion pipeline
- Cost and carbon tracking
- Weekly PDF sustainability reports
- RL-based operational recommendations
- GNN-based campus relationship analytics
- Student-facing endpoints and gamification
- JWT authentication with admin/student roles
- Redis/in-memory caching
- Health checks and Prometheus-style metrics
- Incremental retraining hooks
- Weather integration
- Predictive maintenance
- CSV/Excel export
- Building comparison analytics

## Architecture

```mermaid
flowchart LR
    A[CSV Generator] --> B[SQLite Database]
    B --> C[LSTM Training]
    B --> D[XGBoost Training]
    B --> E[RL Training]
    B --> F[GNN Training]

    C --> G[Forecast API]
    D --> H[Anomaly API]
    E --> I[Recommendation API]
    F --> J[GNN API]

    K[Kafka Producer] --> L[Kafka Topic]
    L --> M[Kafka Consumer]
    M --> B
    M --> H
    M --> N[WebSocket Broadcast]

    O[Weather API] --> G
    B --> P[Cost / Carbon / Reports]
    B --> Q[Maintenance / Comparison / Export]

    G --> R[FastAPI Backend]
    H --> R
    I --> R
    J --> R
    N --> R
    P --> R
    Q --> R
```

## Repository Structure

```text
api.py                  # FastAPI entry point
app/
  api/                  # Feature modules: weather, maintenance, export, compare, student
  data/                 # Database + report generation
  live/                 # Kafka + WebSocket
  ml/                   # LSTM, anomaly, RL, GNN, what-if, cost/carbon
  training/             # Training scripts
  auth.py
  cache.py
  config.py
  monitoring.py
  notifications.py
  retrain.py
  scheduler.py
scripts/
  generate_data.py
  load_to_db.py
tests/
models/
data/
```

## Environment Configuration

Copy `.env.example` to `.env` and update values if needed.

```bash
copy .env.example .env
```

Important variables:

- `JWT_SECRET`
- `ADMIN_PASSWORD`
- `STUDENT_PASSWORD`
- `ENABLE_NOTIFICATIONS`
- `SMTP_SERVER`
- `ALERT_EMAIL_FROM`
- `ALERT_EMAIL_PASSWORD`
- `ALERT_EMAIL_TO`
- `KAFKA_BOOTSTRAP_SERVERS`
- `REDIS_URL`

Defaults are provided for local development, but secrets should be changed for deployment/demo recording.

## Local Setup

### 1. Create environment

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate/load data

```bash
python scripts/generate_data.py
python scripts/load_to_db.py
```

### 3. Train models

```bash
python app/training/train_all_buildings.py
python app/training/train_anomaly_detector.py
python app/training/train_rl_agent.py
python app/training/train_gnn.py
```

### 4. Run API

```bash
uvicorn api:app --reload
```

Open:

- Swagger docs: `http://127.0.0.1:8000/docs`
- Root health: `http://127.0.0.1:8000/`

## Docker Run

```bash
docker-compose up -d
```

Services:

- API: `http://127.0.0.1:8000`
- Kafka: `localhost:9092`
- Redis: `localhost:6379`

This setup uses **Kafka KRaft mode** and does **not** use Zookeeper.

## API Summary

Total endpoints: **48**

### Core

- `GET /buildings`
- `GET /forecast/{building_id}`
- `GET /whatif/{building_id}`
- `GET /heatmap`
- `GET /leaderboard`

### Live

- `WS /ws/live`
- `GET /live/latest`
- `GET /live/anomalies`
- `GET /kafka/status`

### Analytics

- `GET /cost/{building_id}`
- `GET /carbon/{building_id}`
- `GET /carbon/live`
- `GET /recommendations/{building_id}`
- `GET /gnn/cascade`
- `GET /gnn/load_optimization`
- `GET /gnn/anomaly_propagation`

### Admin / Ops

- `POST /auth/login`
- `GET /health`
- `GET /metrics`
- `GET /cache/stats`
- `GET /admin/retrain/status`
- `POST /admin/retrain`

### Reports / Weather / Maintenance / Export / Compare

- `GET /reports/weekly`
- `GET /reports/schedule`
- `POST /reports/schedule/trigger`
- `GET /weather/current`
- `GET /weather/forecast`
- `GET /weather/correlation/{building_id}`
- `GET /maintenance`
- `GET /maintenance/{building_id}`
- `GET /export/readings`
- `GET /export/anomalies`
- `GET /export/summary`
- `GET /compare`
- `GET /compare/ranking`
- `GET /compare/multi`

### Student

- `GET /student/buildings`
- `GET /student/tips`
- `GET /student/leaderboard`
- `GET /student/impact`
- `GET /student/challenge`

## Demo Script

Use this order in your project demo:

1. `GET /buildings` — show 8 campus buildings and model readiness
2. `GET /forecast/TT` — show 24-hour prediction
3. `GET /whatif/TT?scenario=solar_panels&num_panels=200` — show actionable savings
4. `GET /heatmap` — show building efficiency colors
5. `GET /cost/TT?period=weekly` and `GET /carbon/TT?period=weekly`
6. `GET /weather/current` — show weather-linked analytics
7. `GET /maintenance/TT` — show predictive maintenance insight
8. `GET /compare?building_a=TT&building_b=SJT` — compare buildings
9. `GET /reports/weekly` — generate PDF report
10. `WS /ws/live` or `GET /live/anomalies` — show live intelligence

## Test / Verification Commands

```bash
python -m pytest tests/test_all.py -q -k "not test_retrain_trigger_force and not test_export_readings_excel"
python -m flake8 app/ api.py tests/test_all.py --count --select=E9,F63,F7,F82 --show-source --statistics
```

Current local verification:

- `81 passed`
- `2 deselected` (slow/optional tests)

## Project Status

Submission status: **Backend complete**

Implemented:

- data pipeline
- trained ML models
- live ingestion
- security/auth
- analytics and reports
- export and comparison
- monitoring and CI

Remaining optional work:

- frontend/dashboard polish
- cloud deployment
- DB-backed user management
- production secret management

## Notes

- Synthetic data is used for development/demo.
- Kafka replay simulates live campus sensor ingestion.
- Default admin credentials are configurable through environment variables.
- Large model files are kept in `models/` and are required for full inference/test coverage.
