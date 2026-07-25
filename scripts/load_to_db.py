#!/usr/bin/env python3
"""
Campus Digital Twin — Load data into SQLite (wrapper)
======================================================
Thin wrapper that imports and runs from the new app package location.

Usage:
    python scripts/load_to_db.py
"""
import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data.db import load_csv_to_sqlite, example_query

if __name__ == "__main__":
    load_csv_to_sqlite()
    example_query()
