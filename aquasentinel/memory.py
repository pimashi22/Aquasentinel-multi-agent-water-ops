"""Durable SQLite memory for conversations, incidents and live readings."""

from __future__ import annotations

import json
import hashlib
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import MEMORY_DB
from .security import redact_personal_data


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    """Small, auditable persistent memory; no household-level profiling."""

    def __init__(self, path: str | Path = MEMORY_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._initialise()

    def _initialise(self) -> None:
        with self._lock, self._connection:
            self._connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    agent TEXT,
                    content TEXT NOT NULL,
                    data_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_turns_thread
                    ON turns(thread_id, id DESC);

                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    thread_id TEXT,
                    source TEXT NOT NULL,
                    zone TEXT,
                    sensor_id TEXT,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    evidence_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_incidents_created
                    ON incidents(created_at DESC);

                CREATE TABLE IF NOT EXISTS sensor_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sensor_id TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    observed_at TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(sensor_id, observed_at, metric)
                );

                CREATE TABLE IF NOT EXISTS anomaly_events (
                    event_id TEXT PRIMARY KEY,
                    scan_type TEXT NOT NULL,
                    observed_date TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    human_review_required INTEGER NOT NULL DEFAULT 1,
                    first_detected_at TEXT NOT NULL,
                    last_detected_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_anomalies_date
                    ON anomaly_events(observed_date DESC);
                CREATE INDEX IF NOT EXISTS idx_anomalies_zone
                    ON anomaly_events(zone, observed_date DESC);
                """
            )

    def remember_turn(
        self,
        *,
        thread_id: str,
        request_id: str,
        role: str,
        content: str,
        agent: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        safe_content = redact_personal_data(content)
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO turns
                   (thread_id, request_id, role, agent, content, data_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (thread_id, request_id, role, agent, safe_content,
                 json.dumps(data, default=str) if data is not None else None, _now()),
            )

    def recent_turns(self, thread_id: str, limit: int = 8) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 50))
        with self._lock:
            rows = self._connection.execute(
                """SELECT role, agent, content, data_json, created_at
                   FROM turns WHERE thread_id=? ORDER BY id DESC LIMIT ?""",
                (thread_id, limit),
            ).fetchall()
        result = [dict(row) for row in reversed(rows)]
        for row in result:
            row["data"] = json.loads(row.pop("data_json")) if row["data_json"] else None
        return result

    def create_incident(
        self,
        *,
        source: str,
        category: str,
        severity: str,
        summary: str,
        thread_id: str | None = None,
        zone: str | None = None,
        sensor_id: str | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        row = {
            "incident_id": incident_id,
            "thread_id": thread_id,
            "source": source,
            "zone": zone,
            "sensor_id": sensor_id,
            "category": category,
            "severity": severity,
            "status": "open",
            "summary": redact_personal_data(summary),
            "evidence": evidence or {},
            "created_at": _now(),
        }
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO incidents
                   (incident_id, thread_id, source, zone, sensor_id, category,
                    severity, status, summary, evidence_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (incident_id, thread_id, source, zone, sensor_id, category,
                 severity, "open", row["summary"], json.dumps(row["evidence"], default=str),
                 row["created_at"]),
            )
        return row

    def list_incidents(
        self, *, zone: str | None = None, status: str | None = "open", limit: int = 50
    ) -> list[dict[str, Any]]:
        clauses, params = [], []
        if zone:
            clauses.append("zone=?")
            params.append(zone)
        if status:
            clauses.append("status=?")
            params.append(status)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(max(1, min(int(limit), 200)))
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM incidents" + where + " ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        result = [dict(row) for row in rows]
        for row in result:
            row["evidence"] = json.loads(row.pop("evidence_json") or "{}")
        return result

    def find_open_incident(
        self, *, source: str, zone: str | None, category: str, summary: str
    ) -> dict[str, Any] | None:
        """Find an equivalent open incident so repeated scans remain idempotent."""
        with self._lock:
            row = self._connection.execute(
                """SELECT * FROM incidents
                   WHERE source=? AND zone IS ? AND category=? AND summary=? AND status='open'
                   ORDER BY created_at DESC LIMIT 1""",
                (source, zone, category, summary),
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["evidence"] = json.loads(result.pop("evidence_json") or "{}")
        return result

    def save_sensor_reading(
        self, *, sensor_id: str, zone: str, observed_at: str,
        metric: str, value: float, unit: str
    ) -> dict[str, Any]:
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO sensor_readings
                   (sensor_id, zone, observed_at, metric, value, unit, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(sensor_id, observed_at, metric) DO UPDATE SET
                   value=excluded.value, unit=excluded.unit, created_at=excluded.created_at""",
                (sensor_id, zone, observed_at, metric, float(value), unit, _now()),
            )
        return {"sensor_id": sensor_id, "zone": zone, "observed_at": observed_at,
                "metric": metric, "value": float(value), "unit": unit}

    def latest_sensor_readings(self, *, zone: str | None = None) -> list[dict[str, Any]]:
        """Return the newest real ingested reading for each zone/metric pair."""
        params: list[Any] = []
        where = ""
        if zone:
            where = "WHERE zone=?"
            params.append(zone)
        with self._lock:
            rows = self._connection.execute(
                f"""SELECT sensor_id, zone, observed_at, metric, value, unit
                    FROM sensor_readings {where}
                    ORDER BY observed_at DESC, id DESC""",
                params,
            ).fetchall()
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            item = dict(row)
            latest.setdefault((item["zone"], item["metric"]), item)
        return list(latest.values())

    def sensor_readings(
        self, *, metric: str | None = None, zone: str | None = None, limit: int = 10_000
    ) -> list[dict[str, Any]]:
        """Read validated device observations for operational aggregation."""
        clauses: list[str] = []
        params: list[Any] = []
        if metric:
            clauses.append("metric=?")
            params.append(metric)
        if zone:
            clauses.append("zone=?")
            params.append(zone)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(max(1, min(int(limit), 50_000)))
        with self._lock:
            rows = self._connection.execute(
                "SELECT sensor_id, zone, observed_at, metric, value, unit "
                f"FROM sensor_readings{where} ORDER BY observed_at DESC, id DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def save_anomaly_event(
        self, *, scan_type: str, anomaly: dict[str, Any], source: str
    ) -> dict[str, Any]:
        """Persist a detected anomaly idempotently for the dashboard explorer."""
        reasons = anomaly.get("reasons")
        reason = "; ".join(reasons) if isinstance(reasons, list) else str(
            anomaly.get("reason") or "Anomaly threshold exceeded."
        )
        if "reservoir" in reason.casefold():
            category = "low_reservoir"
        elif "consumption" in reason.casefold():
            category = "abnormal_consumption"
        else:
            category = "heavy_rainfall"
        identity = "|".join((
            scan_type,
            str(anomaly.get("date") or ""),
            str(anomaly.get("zone") or ""),
            category,
            reason,
        ))
        event_id = "ANO-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12].upper()
        now = _now()
        metrics = {
            key: anomaly.get(key) for key in (
                "rainfall_mm", "rainfall_threshold_mm", "threshold_mm",
                "reservoir_pct_full", "consumption_liters", "rainfall_gauge",
            ) if anomaly.get(key) is not None
        }
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO anomaly_events
                   (event_id, scan_type, observed_date, zone, category, severity,
                    reason, metrics_json, source, human_review_required,
                    first_detected_at, last_detected_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                   ON CONFLICT(event_id) DO UPDATE SET
                       severity=excluded.severity,
                       metrics_json=excluded.metrics_json,
                       last_detected_at=excluded.last_detected_at""",
                (
                    event_id, scan_type, str(anomaly.get("date") or "unknown"),
                    str(anomaly.get("zone") or "Unknown"), category,
                    str(anomaly.get("severity") or "medium"), reason,
                    json.dumps(metrics, default=str), source, now, now,
                ),
            )
        return {
            "event_id": event_id,
            "scan_type": scan_type,
            "observed_date": anomaly.get("date"),
            "zone": anomaly.get("zone"),
            "category": category,
            "severity": anomaly.get("severity", "medium"),
            "reason": reason,
            "metrics": metrics,
            "source": source,
            "human_review_required": True,
            "last_detected_at": now,
        }

    def list_anomaly_events(
        self, *, zone: str | None = None, limit: int = 10_000
    ) -> list[dict[str, Any]]:
        where = " WHERE zone=?" if zone else ""
        params: list[Any] = [zone] if zone else []
        params.append(max(1, min(int(limit), 50_000)))
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM anomaly_events" + where
                + " ORDER BY observed_date DESC, zone ASC LIMIT ?",
                params,
            ).fetchall()
        result = [dict(row) for row in rows]
        for row in result:
            row["metrics"] = json.loads(row.pop("metrics_json") or "{}")
            row["human_review_required"] = bool(row["human_review_required"])
        return result

    def close(self) -> None:
        with self._lock:
            self._connection.close()
