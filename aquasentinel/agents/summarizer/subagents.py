"""Specialised workers coordinated by the Summarizer Agent."""

from __future__ import annotations

from typing import Any

from ..collector import CollectorAgent
from ...memory import MemoryStore
from ...retrieval import KnowledgeRetriever


class EvidenceGroundingSubagent:
    """Collect report evidence from operational, incident and IR sources."""

    name = "summarizer.evidence_grounding"

    def __init__(
        self,
        collector: CollectorAgent,
        memory: MemoryStore,
        retriever: KnowledgeRetriever,
    ):
        self.collector = collector
        self.memory = memory
        self.retriever = retriever

    def gather(self, *, days: int, zone: str | None, query: str) -> dict[str, Any]:
        usage = self.collector.usage_summary(days=days, zone=zone)
        live_snapshot = self.collector.latest_readings(zone)
        incidents = self.memory.list_incidents(zone=zone, limit=20)
        return {
            "usage": usage,
            "live_snapshot": live_snapshot,
            "open_incidents": incidents,
            "sources": self.retriever.search(query, limit=3),
            "grounding_sources": [
                "collector_agent.usage_summary",
                "collector_agent.latest_readings",
                "memory.open_incidents",
                "knowledge_retriever.search",
            ],
            "delegated_subagents": list(dict.fromkeys(
                usage.get("subagents_used", [])
                + live_snapshot.get("subagents_used", [])
            )),
        }

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "subagent": self.name,
            "capabilities": [
                "operational_evidence_collection",
                "incident_retrieval",
                "knowledge_retrieval",
                "source_provenance",
            ],
        }


class OperationsReportSubagent:
    """Compose a concise report using only supplied grounded evidence."""

    name = "summarizer.operations_report"

    def compose(self, *, days: int, zone: str | None, evidence: dict[str, Any]) -> str:
        usage = evidence["usage"]
        live_snapshot = evidence["live_snapshot"]
        incidents = evidence["open_incidents"]
        critical = [item for item in incidents if item["severity"] in {"critical", "high"}]
        lines = [f"{days}-day water operations report ending {usage['end_date']}."]

        if usage["total_liters"] is not None:
            lines.append(
                f"Real meters recorded {usage['total_liters']:,.0f} litres"
                + (f" in {zone}." if zone else " across all zones.")
            )
            highest = max(usage["zones"], key=lambda item: item["average_daily_liters"])
            lines.append(
                f"{highest['zone']} had the highest average daily use at "
                f"{highest['average_daily_liters']:,.0f} litres."
            )
        else:
            lines.append(
                "No real consumption-meter observations were ingested for this period, "
                "so no consumption total is reported."
            )

        if live_snapshot.get("success") and live_snapshot.get("readings"):
            storage = [
                item["reservoir_pct_full"]
                for item in live_snapshot["readings"]
                if item.get("reservoir_pct_full") is not None
            ]
            if storage:
                lines.append(
                    "Official reservoir storage is currently "
                    f"{sum(storage) / len(storage):.1f}% on average "
                    f"for {zone or 'the selected zones'}."
                )

        lines.append(
            f"There are {len(incidents)} open incidents; "
            f"{len(critical)} are high or critical priority."
        )
        if critical:
            lines.append("Priority item: " + critical[0]["summary"])
        else:
            lines.append("No high-priority incident is currently stored in agent memory.")
        return " ".join(lines)

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "subagent": self.name,
            "capabilities": [
                "usage_summary_interpretation",
                "priority_incident_summary",
                "grounded_report_composition",
            ],
            "fabrication_policy": "compose_only_from_supplied_evidence",
        }
