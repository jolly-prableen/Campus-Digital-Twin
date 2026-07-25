# Campus Digital Twin — Dockerfile
# Multi-stage build for FastAPI backend
#
# Build:  docker build -t campus-twin-api .
# Run:    docker run -p 8000:8000 campus-twin-api

FROM python:3.11-slim AS base

WORKDIR /app

# System deps for torch, xgboost, reportlab
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code — new package structure
COPY api.py .
COPY app/ ./app/
COPY models/ ./models/
COPY data/campus_twin.db ./data/campus_twin.db

EXPOSE 8000

ENV KMP_DUPLICATE_LIB_OK=TRUE
ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
