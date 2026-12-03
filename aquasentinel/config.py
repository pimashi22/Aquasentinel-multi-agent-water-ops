"""Shared paths and conservative runtime limits."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "reports"

# Runtime data is deliberately outside the training data folders.  It can be
# deleted without affecting model reproducibility and can be redirected in tests.
RUNTIME_DIR = Path(os.getenv("AQUASENTINEL_RUNTIME_DIR", PROJECT_ROOT / "runtime"))
MEMORY_DB = Path(os.getenv("AQUASENTINEL_MEMORY_DB", RUNTIME_DIR / "memory.sqlite3"))

MAX_QUERY_CHARS = 1_000
MAX_THREAD_CHARS = 64
MAX_SENSOR_ID_CHARS = 40
KNOWN_ZONES = ("Central", "East", "North", "South", "West")
