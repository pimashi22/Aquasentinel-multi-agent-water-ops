"""Router Agent and LangGraph orchestration for the five-agent system."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from ..alert import AlertAgent
from ..analysis import AnalysisAgentAdapter
from ..collector import CollectorAgent
from ..summarizer import SummarizerAgent
from ...config import MEMORY_DB
from ...llm import LLMService
from ...memory import MemoryStore
from ...retrieval import KnowledgeRetriever
from ...security import ValidationError, clean_text, clean_thread_id, clean_zone
from .subagents import (
    ROUTER_SUBAGENTS,
    EntityExtractorSubagent,
    IntentClassifierSubagent,
    LLMRouteAdvisorSubagent,
    MemoryContextSubagent,
)


class GraphState(TypedDict, total=False):
    query: str
    thread_id: str
    request_id: str
    memory_context: list[dict[str, Any]]
    route: str
    intent: str
    entities: dict[str, Any]
    answer: str
    data: dict[str, Any]
    trace: list[str]
    agents_used: list[str]
    subagents_used: list[str]


class AquaSentinelSystem:
    """Central Router with persistent memory and independently callable agents."""

    name = "router_agent"
    routes = ("collector", "analysis", "alert", "summarizer", "memory", "system")

    @staticmethod
    def _canonical_intent(route: str, intent: str, query: str) -> str:
        """Convert variable LLM wording into the finite intents used by agent code."""
        normalized = intent.casefold().replace("-", "_").replace(" ", "_")
        combined = f"{normalized} {query.casefold()}"
        if route == "analysis":
            if normalized == "historical_anomaly_scan" or "historical anomal" in combined or (
                "last " in combined and (" year" in combined or " yrs" in combined)
            ):
                return "historical_anomaly_scan"
            if normalized == "daily_anomaly_scan" or any(
                phrase in combined
                for phrase in ("this month", "current month", "first_", "daily_anomal", "today")
            ):
                return "daily_anomaly_scan"
            return "detect_anomaly" if any(
                term in combined for term in ("anomal", "abnormal", "unusual", "detect")
            ) else "forecast"
        return {
            "collector": "latest_readings",
            "alert": "complaint",
            "summarizer": "report" if normalized != "answer" else "answer",
            "memory": "recall",
            "system": "health_check",
        }.get(route, normalized)

    def __init__(self, memory_path: str | Path = MEMORY_DB):
        self.memory = MemoryStore(memory_path)
        self.collector = CollectorAgent(self.memory)
        self.analysis = AnalysisAgentAdapter()
        self.alert = AlertAgent(self.memory)
        self.retriever = KnowledgeRetriever(self.memory)
        self.summarizer = SummarizerAgent(self.collector, self.memory, self.retriever)
        self.llm = LLMService()
        self.intent_classifier = IntentClassifierSubagent()
        self.entity_extractor = EntityExtractorSubagent()
        self.llm_route_advisor = LLMRouteAdvisorSubagent(self.llm)
        self.memory_context_agent = MemoryContextSubagent()
        self.tools = self._build_tools()
        self.graph = self._build_graph()

    def _build_tools(self) -> dict[str, Any]:
        """Expose reusable LangChain tools for future tool-calling models/MCP."""
        collector = self.collector
        retriever = self.retriever
        alert = self.alert

        @tool
        def latest_water_readings(zone: str = "") -> str:
            """Get the latest consumption, rainfall and reservoir readings."""
            return json.dumps(collector.latest_readings(zone or None), default=str)

        @tool
        def search_water_knowledge(query: str) -> str:
            """Retrieve model evidence, historical metadata and incident records."""
            return json.dumps(retriever.search(query), default=str)

        @tool
        def list_water_alerts(zone: str = "") -> str:
            """List open, human-reviewable water incidents."""
            return json.dumps(alert.list_open(zone or None), default=str)

        return {item.name: item for item in (
            latest_water_readings, search_water_knowledge, list_water_alerts
        )}

    def _build_graph(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("router", self._router_node)
        workflow.add_node("collector", self._collector_node)
        workflow.add_node("analysis", self._analysis_node)
        workflow.add_node("alert", self._alert_node)
        workflow.add_node("summarizer", self._summarizer_node)
        workflow.add_node("memory", self._memory_node)
        workflow.add_node("system", self._system_node)
        workflow.add_edge(START, "router")
        workflow.add_conditional_edges(
            "router", lambda state: state["route"],
            {route: route for route in self.routes},
        )
        for route in self.routes:
            workflow.add_edge(route, END)
        return workflow.compile(checkpointer=InMemorySaver())

    def _router_node(self, state: GraphState) -> dict[str, Any]:
        rule_route, rule_intent = self.intent_classifier.run(state["query"])
        rule_entities = self.entity_extractor.run(state["query"])
        entities = dict(rule_entities)
        route, intent, method = rule_route, rule_intent, "transparent NLP rules"
        subagents = [self.intent_classifier.name, self.entity_extractor.name]
        decision = self.llm_route_advisor.run(
            state["query"], state.get("memory_context", [])
        )
        if decision:
            route, intent, method = decision.route, decision.intent, "LangChain structured LLM"
            subagents.append(self.llm_route_advisor.name)
            llm_entities = decision.model_dump(exclude={"route", "intent"}, exclude_none=True)
            entities.update(llm_entities)
            # Deterministic calendar parsing is authoritative for explicit phrases
            # such as "the first 13 days of this month".
            for key in ("start_date", "end_date"):
                if rule_entities.get(key):
                    entities[key] = rule_entities[key]
            if rule_entities.get("start_date"):
                entities["period_days"] = rule_entities["period_days"]
                entities["period_years"] = rule_entities.get("period_years")
        intent = self._canonical_intent(route, intent, state["query"])
        return {"route": route, "intent": intent, "entities": entities,
                "trace": [f"Router classified '{intent}' -> {route} using {method}."],
                "agents_used": ["router_agent"], "subagents_used": subagents}

    def _collector_node(self, state: GraphState) -> dict[str, Any]:
        result = self.collector.latest_readings(state["entities"].get("zone"))
        return {"data": result, "answer": result["explanation"],
                "trace": state["trace"] + [
                    "Collector Agent requested official public feeds and merged ingested meters."
                ],
                "agents_used": state["agents_used"] + ["collector_agent"],
                "subagents_used": state.get("subagents_used", [])
                + result.get("subagents_used", [])}

    def _analysis_node(self, state: GraphState) -> dict[str, Any]:
        entities, intent = state["entities"], state["intent"]
        zone, requested_date = entities.get("zone"), entities.get("date")
        if intent == "historical_anomaly_scan":
            archive_end = date.today() - timedelta(days=5)
            years = int(entities.get("period_years") or 5)
            try:
                archive_start = archive_end.replace(year=archive_end.year - years)
            except ValueError:
                archive_start = archive_end.replace(year=archive_end.year - years, day=28)
            start_date = entities.get("start_date") or (archive_start + timedelta(days=1)).isoformat()
            end_date = entities.get("end_date") or archive_end.isoformat()
            collected = self.collector.historical_rainfall_observations(
                start_date=start_date, end_date=end_date, zone=zone
            )
            result = self.analysis.scan_historical_rainfall(collected)
            saved_anomalies = [
                self.memory.save_anomaly_event(
                    scan_type="historical_rainfall",
                    anomaly=item,
                    source="open_meteo_historical_reanalysis",
                )
                for item in result.get("anomalies", [])
            ]
            answer = result.get("explanation") or result.get("error", "Scan failed.")
            if result.get("anomalies"):
                strongest = sorted(
                    result["anomalies"], key=lambda item: item["rainfall_mm"], reverse=True
                )[0]
                answer += (
                    f" The highest detected day was {strongest['date']} in "
                    f"{strongest['zone']} at {strongest['rainfall_mm']:.1f} mm."
                )
            return {
                "data": {
                    "success": result.get("success", False),
                    "analysis": result,
                    "saved_anomalies": saved_anomalies,
                },
                "answer": answer,
                "trace": state["trace"] + [
                    "Collector Agent fetched five-year rainfall reanalysis for Sri Lankan zone coordinates.",
                    "Analysis Agent applied zone-and-month robust historical baselines.",
                ],
                "agents_used": state["agents_used"] + ["collector_agent", "analysis_agent"],
                "subagents_used": state.get("subagents_used", [])
                + collected.get("subagents_used", []) + result.get("subagents_used", []),
            }
        if intent == "daily_anomaly_scan":
            today = date.today()
            start_date = entities.get("start_date") or today.isoformat()
            end_date = entities.get("end_date") or today.isoformat()
            scan = self.run_daily_anomaly_scan(
                start_date=start_date,
                end_date=end_date,
                zone=zone,
                thread_id=state["thread_id"],
            )
            collected = scan["collected"]
            result = scan["analysis"]
            saved_anomalies = scan["saved_anomalies"]
            answer = result.get("explanation") or result.get("error", "Scan failed.")
            generated_alerts = scan["generated_alerts"]
            if result.get("anomalies"):
                details = [
                    f"{item['date']} {item['zone']}: {', '.join(item['reasons'])}"
                    for item in result["anomalies"][:10]
                ]
                answer += " Detected: " + " | ".join(details)
                answer += f" Alert Agent surfaced {len(generated_alerts)} incident(s) for review."
            agents_used = state["agents_used"] + ["collector_agent", "analysis_agent"]
            trace = state["trace"] + [
                "Collector Agent fetched the official daily observation series.",
                "Analysis Agent evaluated each available day using disclosed live-data rules.",
            ]
            if generated_alerts:
                agents_used.append("alert_agent")
                trace.append("Alert Agent surfaced detected anomalies for human review.")
            return {
                "data": {
                    "success": result.get("success", False),
                    "analysis": result,
                    "generated_alerts": generated_alerts,
                    "saved_anomalies": saved_anomalies,
                },
                "answer": answer,
                "trace": trace,
                "agents_used": agents_used,
                "subagents_used": state.get("subagents_used", [])
                + collected.get("subagents_used", []) + result.get("subagents_used", [])
                + [item for alert in generated_alerts
                   for item in alert.get("subagents_used", [])],
            }
        if not requested_date:
            base = datetime.strptime(self.collector.latest_date, "%Y-%m-%d")
            requested_date = (base + timedelta(days=1)).date().isoformat() \
                if intent == "forecast" else base.date().isoformat()
        if intent == "detect_anomaly" and not zone:
            result = {"success": False, "agent": "analysis_agent",
                      "error_type": "missing_entity",
                      "error": "Please name a zone for anomaly detection."}
        elif intent == "detect_anomaly":
            result = self.analysis.handle({"task": "detect_anomaly", "zone": zone,
                                           "date": requested_date})
        elif zone:
            result = self.analysis.handle({"task": "forecast", "zone": zone,
                                           "date": requested_date})
        else:
            result = self.analysis.handle({"task": "forecast_batch", "date": requested_date})

        generated_alert = None
        if result.get("success"):
            generated_alert = self.alert.from_analysis(result, thread_id=state["thread_id"])
        answer = result.get("explanation") or result.get("error", "Analysis completed.")
        data = {"success": bool(result.get("success")), "analysis": result,
                "generated_alert": generated_alert}
        trace = state["trace"] + ["Analysis Agent invoked the saved forecasting/anomaly model."]
        if generated_alert:
            trace.append("Alert Agent persisted the detected incident for human review.")
            answer += f" Alert {generated_alert['incident']['incident_id']} was opened."
        agents_used = state["agents_used"] + ["analysis_agent"]
        if generated_alert:
            agents_used.append("alert_agent")
        return {"data": data, "answer": answer, "trace": trace,
                "agents_used": agents_used,
                "subagents_used": state.get("subagents_used", [])
                + result.get("subagents_used", [])
                + (generated_alert or {}).get("subagents_used", [])}

    def run_daily_anomaly_scan(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        zone: str | None = None,
        thread_id: str = "automatic-anomaly-scan",
    ) -> dict[str, Any]:
        """Run the complete live scan, persistence, and incident workflow."""
        today = date.today().isoformat()
        collected = self.collector.daily_observations(
            start_date=start_date or today,
            end_date=end_date or today,
            zone=zone,
        )
        result = self.analysis.scan_live_period(collected)
        saved_anomalies = [
            self.memory.save_anomaly_event(
                scan_type="live_daily",
                anomaly=item,
                source="sri_lanka_irrigation_department",
            )
            for item in result.get("anomalies", [])
        ]
        generated_alerts = [
            self.alert.from_live_scan(item, thread_id=thread_id)
            for item in result.get("anomalies", [])
        ]
        return {
            "success": bool(result.get("success")),
            "collected": collected,
            "analysis": result,
            "saved_anomalies": saved_anomalies,
            "generated_alerts": generated_alerts,
        }

    def _alert_node(self, state: GraphState) -> dict[str, Any]:
        entities = state["entities"]
        result = self.alert.complaint(
            state["query"], thread_id=state["thread_id"], zone=entities.get("zone"),
            sensor_id=entities.get("sensor_id"),
        )
        return {"data": result, "answer": result["explanation"],
                "trace": state["trace"] + ["Alert Agent classified and stored the complaint."],
                "agents_used": state["agents_used"] + ["alert_agent"],
                "subagents_used": state.get("subagents_used", [])
                + result.get("subagents_used", [])}

    def _summarizer_node(self, state: GraphState) -> dict[str, Any]:
        entities = state["entities"]
        result = self.summarizer.report(
            days=entities.get("period_days", 7), zone=entities.get("zone"), query=state["query"]
        )
        llm_summary = self.llm.summarize(json.dumps(result, default=str))
        if llm_summary:
            result["deterministic_summary"] = result["summary"]
            result["summary"] = llm_summary
            result["llm_generated"] = True
        else:
            result["llm_generated"] = False
        return {"data": result, "answer": result["summary"],
                "trace": state["trace"] + [
                    "Collector Agent supplied official observations and real meter aggregates.",
                    "Summarizer Agent retrieved local evidence and generated a grounded report."
                ],
                "agents_used": state["agents_used"] + [
                    "collector_agent", "summarizer_agent"
                ],
                "subagents_used": state.get("subagents_used", [])
                + result.get("subagents_used", [])}

    def _memory_node(self, state: GraphState) -> dict[str, Any]:
        turns = state.get("memory_context", [])
        answer = self.memory_context_agent.describe(turns)
        return {"data": {"turns": turns}, "answer": answer,
                "trace": state["trace"] + ["Router read durable, thread-scoped SQLite memory."],
                "agents_used": state["agents_used"],
                "subagents_used": state.get("subagents_used", [])
                + [self.memory_context_agent.name]}

    def _system_node(self, state: GraphState) -> dict[str, Any]:
        result = self.health_check(include_model=True)
        return {"data": result,
                "answer": "The five-agent AquaSentinel AI system is ready. "
                          + ("The LLM path is enabled." if self.llm.enabled
                             else "Set GROQ_API_KEY to enable the assignment's LLM path."),
                "trace": state["trace"] + ["Router collected component health checks."],
                "agents_used": [
                    "router_agent", "collector_agent", "analysis_agent",
                    "alert_agent", "summarizer_agent",
                ],
                "subagents_used": list(ROUTER_SUBAGENTS)}

    def invoke(self, message: str, *, thread_id: str = "demo") -> dict[str, Any]:
        query = clean_text(message)
        thread_id = clean_thread_id(thread_id)
        request_id = uuid.uuid4().hex
        context = self.memory.recent_turns(thread_id, limit=8)
        self.memory.remember_turn(thread_id=thread_id, request_id=request_id,
                                  role="user", content=query)
        try:
            final = self.graph.invoke(
                {"query": query, "thread_id": thread_id, "request_id": request_id,
                 "memory_context": context, "trace": []},
                config={"configurable": {"thread_id": thread_id}},
            )
            response = {
                "success": bool(final.get("data", {}).get("success", True)),
                "request_id": request_id,
                "thread_id": thread_id,
                "routed_to": final.get("route"),
                "intent": final.get("intent"),
                "answer": final.get("answer", ""),
                "data": final.get("data", {}),
                "trace": final.get("trace", []),
                "agents_used": final.get("agents_used", ["router_agent"]),
                "subagents_used": list(dict.fromkeys(final.get("subagents_used", []))),
                "memory_turns_used": len(context),
            }
        except (ValidationError, ValueError) as error:
            response = {"success": False, "request_id": request_id, "thread_id": thread_id,
                        "routed_to": "router", "error_type": "bad_request",
                        "answer": str(error), "data": {}, "trace": [],
                        "agents_used": ["router_agent"], "subagents_used": []}
        except Exception as error:
            response = {"success": False, "request_id": request_id, "thread_id": thread_id,
                        "routed_to": "router", "error_type": "internal",
                        "answer": f"The request could not be completed ({type(error).__name__}).",
                        "data": {}, "trace": [], "agents_used": ["router_agent"],
                        "subagents_used": []}
        self.memory.remember_turn(
            thread_id=thread_id, request_id=request_id, role="assistant",
            agent=response.get("routed_to"), content=response["answer"], data=response.get("data"),
        )
        return response

    def dispatch(self, agent: str, task: str, payload: dict[str, Any] | None = None,
                 *, thread_id: str = "api") -> dict[str, Any]:
        """Structured API-to-agent communication boundary used by integrations."""
        payload = dict(payload or {})
        thread_id = clean_thread_id(thread_id)
        if agent == "collector":
            if task == "ingest":
                return self.collector.ingest(payload)
            if task == "latest_readings":
                return self.collector.latest_readings(payload.get("zone"))
            if task == "usage_summary":
                return self.collector.usage_summary(**payload)
        elif agent == "analysis":
            if task == "historical_anomaly_scan":
                archive_end = date.today() - timedelta(days=5)
                years = max(1, min(int(payload.get("period_years", 5)), 10))
                archive_start = archive_end.replace(year=archive_end.year - years)
                collected = self.collector.historical_rainfall_observations(
                    start_date=payload.get(
                        "start_date", (archive_start + timedelta(days=1)).isoformat()
                    ),
                    end_date=payload.get("end_date", archive_end.isoformat()),
                    zone=payload.get("zone"),
                )
                return self.analysis.scan_historical_rainfall(collected)
            if task == "daily_anomaly_scan":
                today = date.today().isoformat()
                return self.run_daily_anomaly_scan(
                    start_date=payload.get("start_date", today),
                    end_date=payload.get("end_date", today),
                    zone=payload.get("zone"),
                    thread_id=thread_id,
                )
            payload["task"] = task
            return self.analysis.handle(payload)
        elif agent == "alert":
            if task == "create_alert":
                return self.alert.complaint(payload.pop("message", ""), thread_id=thread_id, **payload)
            if task == "list_alerts":
                return self.alert.list_open(payload.get("zone"))
        elif agent == "summarizer" and task == "report":
            return self.summarizer.report(**payload)
        elif agent == "router" and task == "chat":
            return self.invoke(payload.get("message", ""), thread_id=thread_id)
        raise ValidationError(f"Unsupported agent/task combination: {agent}/{task}.")

    def health_check(self, *, include_model: bool = False) -> dict[str, Any]:
        agents = {
            "router_agent": {
                "status": "ready",
                "protocol": "LangGraph + REST/JSON",
                "subagents": {
                    self.intent_classifier.name: self.intent_classifier.health_check(),
                    self.entity_extractor.name: self.entity_extractor.health_check(),
                    self.llm_route_advisor.name: self.llm_route_advisor.health_check(),
                    self.memory_context_agent.name: self.memory_context_agent.health_check(),
                },
            },
            "collector_agent": self.collector.health_check(),
            "alert_agent": self.alert.health_check(),
            "summarizer_agent": self.summarizer.health_check(),
            "analysis_agent": self.analysis.health_check(load_model=include_model),
        }
        return {"success": True, "status": "ready", "agents": agents,
                "llm": self.llm.health_check(), "memory": "SQLite + LangGraph checkpoints",
                "langchain_tools": sorted(self.tools)}
