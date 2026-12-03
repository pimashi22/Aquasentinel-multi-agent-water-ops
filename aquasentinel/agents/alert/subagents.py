"""Specialised workers coordinated by the Alert Agent.

These workers deliberately remain deterministic and auditable.  The parent AlertAgent
owns the public API while delegating classification and incident lifecycle operations.
"""

from __future__ import annotations

from typing import Any

from ...memory import MemoryStore


class AlertClassificationSubagent:
    """Classify complaint/anomaly evidence into an alert category and severity."""

    name = "alert.classification"
    CRITICAL_TERMS = ("contamination", "chemical", "sewage", "ill", "hospital", "burst")
    HIGH_TERMS = ("no water", "flood", "major leak", "broken pipe", "brown water")

    def classify_complaint(self, text: str) -> dict[str, str]:
        lowered = text.casefold()
        if any(term in lowered for term in self.CRITICAL_TERMS):
            severity = "critical"
        elif any(term in lowered for term in self.HIGH_TERMS):
            severity = "high"
        else:
            severity = "medium"

        if any(term in lowered for term in ("contamination", "dirty", "brown", "smell", "chemical")):
            category = "water_quality"
        elif any(term in lowered for term in ("no water", "low pressure", "supply")):
            category = "supply_interruption"
        elif any(term in lowered for term in ("meter", "sensor", "reading")):
            category = "sensor_fault"
        else:
            category = "suspected_leak"
        return {
            "category": category,
            "severity": severity,
            "classification_method": "transparent_keyword_rules",
        }

    def classify_analysis(self, result: dict[str, Any]) -> dict[str, Any]:
        should_alert = result.get("task") == "detect_anomaly" and result.get("is_anomaly")
        if not should_alert and result.get("task") == "forecast":
            should_alert = abs(float(result.get("pct_vs_normal", 0))) >= 20
        severity = result.get("severity", "medium")
        if severity == "none":
            severity = "medium"
        return {
            "should_alert": bool(should_alert),
            "category": result.get("detected_as", "demand_spike"),
            "severity": severity,
            "classification_method": "analysis_evidence_policy",
        }

    def classify_live_anomaly(self, anomaly: dict[str, Any]) -> dict[str, str]:
        reasons = "; ".join(anomaly.get("reasons", [])) or "threshold exceeded"
        if "reservoir storage" in reasons:
            category = "low_reservoir"
        elif "metered consumption" in reasons:
            category = "abnormal_consumption"
        else:
            category = "heavy_rainfall"
        return {
            "category": category,
            "severity": anomaly.get("severity", "medium"),
            "reasons": reasons,
            "classification_method": "transparent_live_threshold_policy",
        }

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "subagent": self.name,
            "capabilities": [
                "complaint_category_classification",
                "severity_assignment",
                "analysis_alert_policy",
            ],
            "method": "deterministic_auditable_rules",
        }


class IncidentLifecycleSubagent:
    """Persist, deduplicate and retrieve incidents through durable memory."""

    name = "alert.incident_lifecycle"

    def __init__(self, memory: MemoryStore):
        self.memory = memory

    def create(self, **incident: Any) -> dict[str, Any]:
        return self.memory.create_incident(**incident)

    def create_once(
        self,
        *,
        source: str,
        zone: str | None,
        category: str,
        summary: str,
        **incident: Any,
    ) -> tuple[dict[str, Any], bool]:
        existing = self.memory.find_open_incident(
            source=source, zone=zone, category=category, summary=summary
        )
        if existing:
            return existing, False
        created = self.memory.create_incident(
            source=source,
            zone=zone,
            category=category,
            summary=summary,
            **incident,
        )
        return created, True

    def list_open(self, *, zone: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return self.memory.list_incidents(zone=zone, limit=limit)

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "subagent": self.name,
            "capabilities": ["incident_persistence", "duplicate_prevention", "incident_queue"],
            "storage": "SQLite",
        }
