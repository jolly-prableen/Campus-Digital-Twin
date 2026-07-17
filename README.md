# AI-Powered Digital Twin — VIT Vellore Campus

A live digital twin of VIT Vellore's campus that predicts electricity/water usage per building,
simulates "what-if" sustainability decisions before any money is spent, detects anomalies in
real time, and tracks cost and carbon impact — for 8 campus buildings: **TT, SMV, SJT, PRP, MB,
GDN, CDMM, CBMR**.

Built as a workshop project. For a full line-by-line explanation of every design decision and
the logic behind it, see [`PROJECT_EXPLAINED.md`](PROJECT_EXPLAINED.md).

---

## What it does

- **Predicts** next-24h electricity & water usage per building (LSTM, PyTorch)
- **Simulates** what-if scenarios — LED retrofits, solar panel installs, classes going online —
  and reports real projected savings in kWh, ₹, and kg CO2
- **Detects anomalies** in real time (XGBoost) — e.g. a building drawing 3x normal power at
  midnight
- **Streams live sensor data** via Kafka, broadcasting readings and alerts over WebSocket
- **Tracks cost and carbon** per building, compared against historical baselines
- Exposes everything through a **FastAPI** backend, ready for any frontend to consume

---

## Architecture

```
generate_data.py          ──▶  data/sensor_readings.csv
       │
       ▼
load_to_db.py              ──▶  data/campus_twin.db  (SQLite)
       │
       ├──▶ train_all_buildings.py  ──▶  models/lstm_<building>_<meter>.pt   (16 files)
       │         (via lstm_common.py)
       │
       └──▶ train_anomaly_detector.py ──▶ models/anomaly_detector.json + anomaly_encoders.pkl

whatif.py           (what-if simulation, built on the trained LSTMs)
cost_carbon.py       (cost + carbon tracking, built on whatif.py)
live_anomaly.py      (real-time scoring, mirrors train_anomaly_detector.py exactly)

kafka_producer.py  ──▶  Kafka topic "sensor_readings"  ──▶  kafka_consumer.py
                                                                    │
                                                                    ├──▶ SQLite (live inserts)
                                                                    ├──▶ live_anomaly.py
                                                                    └──▶ websocket_manager.py
                                                                              │
api.py  (FastAPI) ────────────────────────────────────────────────  /ws/live clients
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Forecasting | LSTM (PyTorch) |
| Anomaly detection | XGBoost |
| Database | SQLite |
| Streaming | Kafka (via Docker Compose) |
| Backend API | FastAPI + WebSockets |
| Language | Python 3.12 |

---

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Generate data and build the database
```bash
python3 generate_data.py
python3 load_to_db.py
```

### 2. Train the models
```bash
python3 train_all_buildings.py        # 16 LSTM models (~20-40 min on CPU)
python3 train_anomaly_detector.py     # XGBoost anomaly detector (~1 min)
```
> `train_all_buildings.py` is resumable — if interrupted, just re-run it; it skips buildings
> that already have a saved model.

### 3. Run the API
```bash
uvicorn api:app --reload
```
Open **http://127.0.0.1:8000/docs** for interactive API testing.

### 4. (Optional) Enable live sensor streaming
```bash
docker-compose up -d                       # starts Kafka + Zookeeper
python3 kafka_producer.py --speed fast     # replays historical data as a live stream
```
Connect a WebSocket client to `ws://127.0.0.1:8000/ws/live` to see readings/alerts stream in.

No Docker available? Test the ML pipeline without Kafka:
```bash
python3 kafka_producer.py --fallback direct --interval 0.1
```

---

## API Reference

| Endpoint | Description |
|---|---|
| `GET /buildings` | Which buildings have trained models ready |
| `GET /forecast/{building_id}?meter=electricity_kwh\|water_lpm` | Next-24h forecast |
| `GET /whatif/{building_id}?scenario=led_swap\|solar_panels\|classes_online` | Run a what-if scenario |
| `GET /heatmap` | Green/yellow/red efficiency status per building |
| `GET /cost/{building_id}?period=daily\|weekly\|monthly` | Cost breakdown vs. historical average |
| `GET /carbon/{building_id}?period=daily\|weekly\|monthly` | CO2 tracker vs. historical average |
| `GET /live/latest?building_id=TT&limit=50` | Most recent live readings |
| `GET /live/anomalies?limit=20` | Recently flagged live anomalies |
| `GET /kafka/status` | Is the Kafka consumer connected? |
| `WS /ws/live` | Live readings + anomaly alerts stream |

---

## Project Structure

```
├── generate_data.py           # Synthetic sensor data generator
├── load_to_db.py               # CSV → SQLite loader + live insert helpers
├── lstm_common.py               # Shared LSTM model/dataset/training code
├── train_lstm.py                # Train one building (CLI: --building, --meter, --epochs)
├── train_all_buildings.py       # Train all 16 models (resumable)
├── train_anomaly_detector.py    # Train the XGBoost anomaly detector
├── whatif.py                    # What-if simulation engine
├── cost_carbon.py                # Cost breakdown + carbon tracker
├── live_anomaly.py               # Real-time anomaly scoring
├── websocket_manager.py          # WebSocket broadcast manager
├── kafka_producer.py             # Replays CSV as a live Kafka stream
├── kafka_consumer.py             # Consumes stream → DB + anomaly check + broadcast
├── api.py                        # FastAPI backend (all endpoints)
├── docker-compose.yml             # Kafka + Zookeeper
├── requirements.txt
├── data/                          # sensor_readings.csv + campus_twin.db
├── models/                        # 16 LSTM .pt files + anomaly_detector.json
└── PROJECT_EXPLAINED.md            # Full technical deep-dive & judge Q&A prep
```

---

## Model Performance

- **LSTM forecasting**: sample 24h forecast MAE typically 2-3 kWh on buildings drawing 3-17 kWh
- **Anomaly detection**: 92% precision, 92% recall, ROC-AUC 0.9997 on a held-out test set

See `PROJECT_EXPLAINED.md` for the full methodology, assumptions, and reasoning behind every
design decision.
