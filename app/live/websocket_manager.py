"""
Campus Digital Twin — WebSocket Connection Manager
=======================================================
Tracks connected frontend clients and broadcasts live readings / anomaly
alerts to all of them as JSON. Used by api.py's /ws/live endpoint and by
kafka_consumer.py (which pushes messages into it as data streams in).
"""

import json
import logging
from fastapi import WebSocket

logger = logging.getLogger("websocket_manager")


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"Client connected. Total clients: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info(f"Client disconnected. Total clients: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        """Sends a JSON message to every connected client. Silently drops
        clients that have disconnected without a clean close, instead of
        letting one dead connection break the whole broadcast."""
        payload = json.dumps(message, default=str)
        dead_connections = []

        for connection in self.active_connections:
            try:
                await connection.send_text(payload)
            except Exception:
                dead_connections.append(connection)

        for dead in dead_connections:
            self.disconnect(dead)

    def connection_count(self):
        return len(self.active_connections)


# One shared instance used across the app (api.py and kafka_consumer.py
# both import this same object, so a broadcast from the consumer thread
# reaches every client connected to the API's websocket endpoint).
manager = ConnectionManager()
