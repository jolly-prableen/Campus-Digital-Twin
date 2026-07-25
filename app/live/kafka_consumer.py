"""
Campus Digital Twin — Kafka Consumer
=========================================
Consumes messages from the "sensor_readings" Kafka topic. For each
reading:
  1. Inserts it into the SQLite readings table
  2. Scores it with the live anomaly detector
  3. Broadcasts the reading (and any anomaly alert) to connected
     WebSocket clients

Designed to be started as a background thread from api.py's startup
event — see start_consumer_thread() below.
"""

import json
import threading
import time
import asyncio
import logging

import pandas as pd

import app.data.db as db
from app.ml.live_anomaly import LiveAnomalyDetector
from app.live.websocket_manager import manager
from app.notifications import send_anomaly_email

logger = logging.getLogger("kafka_consumer")

KAFKA_TOPIC = "sensor_readings"
KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"

# Simple shared status dict, read by GET /kafka/status in api.py
status = {
    "running": False,
    "connected": False,
    "messages_processed": 0,
    "anomalies_detected": 0,
    "last_message_at": None,
    "error": None,
}


def _process_message(message_value, detector, main_event_loop):
    """Handles one decoded Kafka message: insert to DB, score, broadcast."""
    reading = dict(message_value)
    reading["timestamp"] = pd.to_datetime(reading["timestamp"])

    # 1. Persist to the database
    db.insert_single_reading(reading)

    # 2. Score with the live anomaly detector (exact same features as training)
    result = detector.score(reading)

    # 3. Broadcast the raw reading to any connected dashboard clients
    _broadcast_threadsafe(main_event_loop, {
        "type": "reading",
        "data": result,
    })

    # 4. If flagged, persist + broadcast a separate alert message
    if result["is_anomaly"]:
        db.log_detected_anomaly(
            result["building_id"], result["meter_type"],
            result["timestamp"], result["value"], result["confidence"],
        )
        _broadcast_threadsafe(main_event_loop, {
            "type": "anomaly_alert",
            "data": result,
        })
        send_anomaly_email(result)
        status["anomalies_detected"] += 1
        logger.warning(f"ANOMALY  {result['building_id']}/{result['meter_type']}  "
                        f"value={result['value']:.2f}  confidence={result['confidence']:.3f}")

    status["messages_processed"] += 1
    status["last_message_at"] = str(reading["timestamp"])

    # Check if retraining is needed
    try:
        from app.retrain import increment_counter, check_and_retrain
        increment_counter()
        check_and_retrain()
    except Exception as e:
        logger.debug(f"Retrain check failed (non-critical): {e}")


def _broadcast_threadsafe(main_event_loop, message):
    """The Kafka consumer runs in its own background thread, but
    ConnectionManager.broadcast() is an async coroutine that must run on
    FastAPI's main event loop. This schedules it there safely from a
    different thread."""
    if main_event_loop is None:
        return
    try:
        asyncio.run_coroutine_threadsafe(manager.broadcast(message), main_event_loop)
    except Exception as e:
        logger.error(f"Failed to broadcast: {e}")


def consume_loop(main_event_loop=None, stop_event=None):
    """Main consumer loop. Runs until stop_event is set (or forever if
    stop_event is None). Connects to Kafka with retries, since the API
    may start up before the Kafka broker is ready."""
    from kafka import KafkaConsumer

    detector = LiveAnomalyDetector()
    status["running"] = True

    consumer = None
    retry_delay = 3
    # Note: KafkaConsumer's own constructor performs internal connection
    # retries with backoff before returning or raising, so this outer loop
    # mostly matters for the case where connection genuinely fails fast.
    # Either way, this thread is a daemon thread, so it's safe to leave
    # retrying — it won't block API shutdown.
    while consumer is None:
        if stop_event is not None and stop_event.is_set():
            status["running"] = False
            return
        try:
            consumer = KafkaConsumer(
                KAFKA_TOPIC,
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_deserializer=lambda v: json.loads(v.decode("utf-8")),
                auto_offset_reset="latest",
                enable_auto_commit=True,
                consumer_timeout_ms=1000,  # lets the loop check stop_event periodically
            )
            status["connected"] = True
            status["error"] = None
            logger.info(f"Connected to Kafka at {KAFKA_BOOTSTRAP_SERVERS}, topic '{KAFKA_TOPIC}'")
        except Exception as e:
            status["connected"] = False
            status["error"] = f"{type(e).__name__}: {e}"
            logger.warning(f"Kafka not available yet ({e}), retrying in {retry_delay}s...")
            time.sleep(retry_delay)

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            for message in consumer:
                if stop_event is not None and stop_event.is_set():
                    break
                try:
                    _process_message(message.value, detector, main_event_loop)
                except Exception as e:
                    logger.error(f"Error processing message: {e}")
    finally:
        consumer.close()
        status["running"] = False
        status["connected"] = False


def start_consumer_thread(main_event_loop=None):
    """Starts the consumer loop in a daemon background thread. Call this
    once from api.py's startup event, passing asyncio.get_event_loop()
    so broadcasts can reach WebSocket clients correctly."""
    stop_event = threading.Event()
    thread = threading.Thread(
        target=consume_loop,
        kwargs={"main_event_loop": main_event_loop, "stop_event": stop_event},
        daemon=True,
        name="kafka-consumer-thread",
    )
    thread.start()
    logger.info("Kafka consumer thread started.")
    return thread, stop_event


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Starting Kafka consumer in standalone mode (no WebSocket broadcast, "
          "just DB inserts + console anomaly logging). Ctrl+C to stop.")
    consume_loop(main_event_loop=None)
