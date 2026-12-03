"""Summarizer Agent: grounded operational reports without fabricated facts."""

from __future__ import annotations

from typing import Any

from ..collector import CollectorAgent
from ...memory import MemoryStore
from ...retrieval import KnowledgeRetriever
from ...security import clean_zone
from .subagents import EvidenceGroundingSubagent, OperationsReportSubagent


class SummarizerAgent:
    name = "summarizer_agent"

    def __init__(self, collector: CollectorAgent, memory: MemoryStore, retriever: KnowledgeRetriever):
        self.collector = collector
        self.memory = memory
        self.retriever = retriever
        self.grounder = EvidenceGroundingSubagent(collector, memory, retriever)
        self.composer = OperationsReportSubagent()

    def report(self, *, days: int = 7, zone: str | None = None,
               query: str = "water operations report") -> dict[str, Any]:
        zone = clean_zone(zone)
        evidence = self.grounder.gather(days=days, zone=zone, query=query)
        usage = evidence["usage"]
        live_snapshot = evidence["live_snapshot"]
        incidents = evidence["open_incidents"]
        sources = evidence["sources"]
        summary = self.composer.compose(days=days, zone=zone, evidence=evidence)
        return {
            "success": True,
            "agent": self.name,
            "task": "report",
            "period_days": days,
            "zone": zone,
            "summary": summary,
            "usage": usage,
            "live_snapshot": live_snapshot,
            "open_incidents": incidents,
            "sources": sources,
            "subagents_used": list(dict.fromkeys(
                evidence.get("delegated_subagents", [])
                + [self.grounder.name, self.composer.name]
            )),
            "grounding_sources": evidence["grounding_sources"],
            "grounding_note": (
                "Current reservoir/rainfall figures come from public Sri Lanka Irrigation "
                "Department feeds. Consumption is included only when a real meter reading "
                "has been ingested. Incidents come from local agent memory."
            ),
        }

    def health_check(self) -> dict[str, Any]:
        return {"status": "ready", "agent": self.name,
                "capabilities": ["daily_report", "weekly_report", "grounded_retrieval"],
                "subagents": {
                    self.grounder.name: self.grounder.health_check(),
                    self.composer.name: self.composer.health_check(),
                }}
