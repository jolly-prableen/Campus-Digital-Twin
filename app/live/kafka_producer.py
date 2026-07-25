"""
Campus Digital Twin — Kafka Producer (Sensor Replay)
=========================================================
Reads sensor_readings.csv row by row and sends each reading as a JSON
message to the Kafka topic "sensor_readings" — simulating a live sensor
feed from the historical data.

Usage:
  python3 kafka_producer.py                          # default: fast, 1 row/sec
  python3 kafka_producer.py --speed fast              # 1 row/sec
  python3 kafka_producer.py --speed fast --interval 0.5   # custom interval (seconds)
  python3 kafka_producer.py --speed realtime          # preserves real 15-min gaps
  python3 kafka_producer.py --loop                    # restart from the top after CSV ends
  python3 kafka_producer.py --fallback direct         # no Kafka broker? insert straight to SQLite

Note on --speed realtime: this preserves the ACTUAL 15-minute gaps between
readings, which means one full lap of 6 months of data takes 6 months of
real time. This mode exists to demonstrate correctness, not for demos —
use --speed fast (or a small --interval) for testing and presentations.
"""

import argparse
import json
import time
import sys
from datetime import datetime

import pandas as pd

CSV_PATH = "data/sensor_readings.csv"
KAFKA_TOPIC = "sensor_readings"
KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"


def make_kafka_producer():
    """Attempts to connect to Kafka. Returns None (triggering fallback mode)
    if no broker is reachable. Catches broadly rather than a specific
    exception class, since different kafka-python versions/forks raise
    different error types for 'no broker available' (e.g. classic
    kafka-python raises NoBrokersAvailable; newer forks raise
    KafkaConnectionError or similar)."""
    from kafka import KafkaProducer

    try:
        producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
            request_timeout_ms=5000,
        )
        return producer
    except Exception as e:
        print(f"(Kafka connection failed: {type(e).__name__}: {e})")
        return None


def row_to_message(row):
    return {
        "timestamp": row["timestamp"],
        "building_id": row["building_id"],
        "meter_type": row["meter_type"],
        "value": float(row["value"]),
        "temperature_c": float(row["temperature_c"]),
        "is_anomaly": int(row.get("is_anomaly", 0)),
    }


def run_kafka_mode(df, args, producer):
    print(f"Streaming {len(df):,} readings to Kafka topic '{KAFKA_TOPIC}' "
          f"({KAFKA_BOOTSTRAP_SERVERS})...")

    sent = 0
    while True:
        prev_timestamp = None
        for _, row in df.iterrows():
            message = row_to_message(row)
            producer.send(KAFKA_TOPIC, value=message)
            sent += 1

            if sent % 500 == 0:
                print(f"  Sent {sent:,} messages...")

            sleep_seconds = compute_sleep(args, row, prev_timestamp)
            prev_timestamp = row["timestamp"]
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        producer.flush()
        print(f"Reached end of CSV. Total sent this pass: {sent:,}")

        if not args.loop:
            break
        print("Looping: restarting from the beginning of the CSV...\n")
        sent = 0

    producer.flush()
    producer.close()


def run_direct_fallback_mode(df, args):
    """No Kafka broker available — insert straight into SQLite instead,
    optionally still running live anomaly detection for a full end-to-end
    test without needing Docker/Kafka running."""
    import app.data.db as db

    try:
        from app.ml.live_anomaly import LiveAnomalyDetector
        detector = LiveAnomalyDetector()
        print("Fallback direct mode: anomaly detection ENABLED (model found).")
    except FileNotFoundError:
        detector = None
        print("Fallback direct mode: anomaly detection DISABLED (no trained model found).")

    print(f"Inserting {len(df):,} readings directly into SQLite (bypassing Kafka)...")

    sent = 0
    while True:
        prev_timestamp = None
        for _, row in df.iterrows():
            message = row_to_message(row)
            # Parse timestamp back to datetime for insert + anomaly scoring
            message["timestamp"] = pd.to_datetime(message["timestamp"])

            db.insert_single_reading(message)

            if detector is not None:
                result = detector.score(message)
                if result["is_anomaly"]:
                    db.log_detected_anomaly(
                        result["building_id"], result["meter_type"],
                        result["timestamp"], result["value"], result["confidence"],
                    )
                    print(f"  ANOMALY  {result['building_id']:6s} {result['meter_type']:16s} "
                          f"value={result['value']:.2f}  confidence={result['confidence']:.3f}")

            sent += 1
            if sent % 500 == 0:
                print(f"  Inserted {sent:,} readings...")

            sleep_seconds = compute_sleep(args, row, prev_timestamp)
            prev_timestamp = row["timestamp"]
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        print(f"Reached end of CSV. Total inserted this pass: {sent:,}")
        if not args.loop:
            break
        print("Looping: restarting from the beginning of the CSV...\n")
        sent = 0


def compute_sleep(args, row, prev_timestamp):
    if args.interval is not None:
        return args.interval

    if args.speed == "realtime":
        if prev_timestamp is None:
            return 0
        current_ts = pd.to_datetime(row["timestamp"])
        prev_ts = pd.to_datetime(prev_timestamp)
        delta_seconds = (current_ts - prev_ts).total_seconds()
        return max(0, delta_seconds)

    # "fast" default: 1 row/sec
    return 1.0


def main():
    parser = argparse.ArgumentParser(description="Replay sensor_readings.csv as a live stream.")
    parser.add_argument("--speed", choices=["fast", "realtime"], default="fast",
                         help="fast = 1 row/sec (default). realtime = preserve real 15-min gaps.")
    parser.add_argument("--interval", type=float, default=None,
                         help="Custom seconds between messages, overrides --speed.")
    parser.add_argument("--loop", action="store_true",
                         help="Restart from the top of the CSV after reaching the end.")
    parser.add_argument("--fallback", choices=["direct"], default=None,
                         help="If Kafka is unavailable, use 'direct' to insert straight to SQLite instead.")
    args = parser.parse_args()

    print(f"Loading {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"Loaded {len(df):,} rows. speed={args.speed} interval={args.interval} loop={args.loop}")

    producer = make_kafka_producer()

    if producer is not None:
        run_kafka_mode(df, args, producer)
    else:
        print(f"\nCould not connect to Kafka at {KAFKA_BOOTSTRAP_SERVERS}.")
        if args.fallback == "direct":
            print("--fallback direct specified: continuing without Kafka.\n")
            run_direct_fallback_mode(df, args)
        else:
            print("Start Kafka with 'docker-compose up -d', or rerun with --fallback direct "
                  "to test without it.")
            sys.exit(1)


if __name__ == "__main__":
    main()
