"""Bounded helper agents supervised by the main Router Agent."""

from __future__ import annotations

from typing import Any

from ...llm import LLMService, RouteDecision
from ...nlp import classify_intent, extract_entities


class IntentClassifierSubagent:
    name = "router.intent_classifier"

    @staticmethod
    def run(query: str) -> tuple[str, str]:
        return classify_intent(query)

    def health_check(self) -> dict[str, Any]:
        return {"status": "ready", "capabilities": ["intent_classification"]}


class EntityExtractorSubagent:
    name = "router.entity_extractor"

    @staticmethod
    def run(query: str) -> dict[str, Any]:
        return extract_entities(query)

    def health_check(self) -> dict[str, Any]:
        return {"status": "ready", "capabilities": ["entity_extraction", "date_ranges"]}


class LLMRouteAdvisorSubagent:
    """Optional semantic advisor; deterministic routing remains the fallback."""

    name = "router.llm_route_advisor"

    def __init__(self, llm: LLMService):
        self.llm = llm

    def run(
        self, query: str, memory_context: list[dict[str, Any]]
    ) -> RouteDecision | None:
        return self.llm.route(query, memory_context)

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ready" if self.llm.enabled else "fallback",
            "capabilities": ["semantic_route_advice"],
            "optional": True,
        }


class MemoryContextSubagent:
    name = "router.memory_context"

    @staticmethod
    def describe(turns: list[dict[str, Any]]) -> str:
        if not turns:
            return "There are no earlier turns stored for this thread."
        compact = " ".join(
            f"{item['role']}: {item['content']}" for item in turns[-6:]
        )
        return f"I remember these recent turns in this thread: {compact}"

    def health_check(self) -> dict[str, Any]:
        return {"status": "ready", "capabilities": ["thread_context_recall"]}


ROUTER_SUBAGENTS = (
    IntentClassifierSubagent.name,
    EntityExtractorSubagent.name,
    LLMRouteAdvisorSubagent.name,
    MemoryContextSubagent.name,
)
