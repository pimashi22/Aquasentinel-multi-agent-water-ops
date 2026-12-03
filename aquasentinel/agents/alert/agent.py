"""Alert Agent: converts evidence or public complaints into prioritised incidents."""

from __future__ import annotations

from typing import Any

from ...memory import MemoryStore
from ...security import clean_sensor_id, clean_text, clean_zone
from .subagents import AlertClassificationSubagent, IncidentLifecycleSubagent


class AlertAgent:
    name = "alert_agent"

    def __init__(self, memory: MemoryStore):
        self.memory = memory
        self.classifier = AlertClassificationSubagent()
        self.incidents = IncidentLifecycleSubagent(memory)

    def complaint(
        self, text: str, *, thread_id: str | None = None,
        zone: str | None = None, sensor_id: str | None = None,
    ) -> dict[str, Any]:
        text = clean_text(text, field="complaint")
        zone = clean_zone(zone)
        sensor_id = clean_sensor_id(sensor_id)
        classification = self.classifier.classify_complaint(text)
        category = classification["category"]
        severity = classification["severity"]
        incident = self.incidents.create(
            thread_id=thread_id, source="public_complaint", zone=zone,
            sensor_id=sensor_id, category=category, severity=severity,
            summary=text, evidence={"classification_method": classification["classification_method"]},
        )
        return {"success": True, "agent": self.name, "task": "create_alert",
                "incident": incident,
                "explanation": (
                    f"Created {severity} {category.replace('_', ' ')} incident "
                    f"{incident['incident_id']}. Utility staff should verify it before dispatch."
                ),
                "subagents_used": [self.classifier.name, self.incidents.name],
                "human_review_required": True}

    def from_analysis(self, result: dict[str, Any], *, thread_id: str | None = None) -> dict[str, Any] | None:
        classification = self.classifier.classify_analysis(result)
        if not classification["should_alert"]:
            return None
        category = classification["category"]
        severity = classification["severity"]
        incident = self.incidents.create(
            thread_id=thread_id, source="analysis_agent", zone=result.get("zone"),
            category=category, severity=severity, summary=result.get("explanation", category),
            evidence={key: result.get(key) for key in (
                "date", "actual_liters", "expected_liters", "z_score",
                "residual_z", "confidence", "model_version")},
        )
        return {"success": True, "agent": self.name, "incident": incident,
                "subagents_used": [self.classifier.name, self.incidents.name],
                "human_review_required": True}

    def from_live_scan(
        self, anomaly: dict[str, Any], *, thread_id: str | None = None
    ) -> dict[str, Any]:
        """Surface a live-data anomaly once, even when a period is scanned repeatedly."""
        classification = self.classifier.classify_live_anomaly(anomaly)
        reasons = classification["reasons"]
        category = classification["category"]
        summary = (
            f"{category.replace('_', ' ').title()} in {anomaly.get('zone')} on "
            f"{anomaly.get('date')}: {reasons}."
        )
        incident, created = self.incidents.create_once(
            thread_id=thread_id,
            source="live_anomaly_scan",
            zone=anomaly.get("zone"),
            category=category,
            severity=classification["severity"],
            summary=summary,
            evidence={
                "date": anomaly.get("date"),
                "rainfall_mm": anomaly.get("rainfall_mm"),
                "rainfall_threshold_mm": anomaly.get("rainfall_threshold_mm"),
                "reservoir_pct_full": anomaly.get("reservoir_pct_full"),
                "consumption_liters": anomaly.get("consumption_liters"),
                "method": "transparent live operational thresholds",
            },
        )
        return {"success": True, "agent": self.name, "incident": incident,
                "created": created,
                "subagents_used": [self.classifier.name, self.incidents.name],
                "human_review_required": True}

    def list_open(self, zone: str | None = None) -> dict[str, Any]:
        zone = clean_zone(zone)
        incidents = self.incidents.list_open(zone=zone)
        return {"success": True, "agent": self.name, "task": "list_alerts",
                "count": len(incidents), "incidents": incidents,
                "subagents_used": [self.incidents.name]}

    def health_check(self) -> dict[str, Any]:
        return {"status": "ready", "agent": self.name,
                "capabilities": [
                    "classify_complaint", "create_alert", "surface_live_anomaly", "list_alerts"
                ],
                "subagents": {
                    self.classifier.name: self.classifier.health_check(),
                    self.incidents.name: self.incidents.health_check(),
                },
                "human_review_required": True}
