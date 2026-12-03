from __future__ import annotations

import asyncio
from datetime import date, datetime, time
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest
from aquasentinel.agents.alert import AlertAgent
from aquasentinel.agents.analysis import AnalysisAgentAdapter
from aquasentinel.agents.collector import CollectorAgent
from aquasentinel.agents.collector.sources import _number
from aquasentinel.agents.router import AquaSentinelSystem
from aquasentinel.memory import MemoryStore
from aquasentinel.nlp import classify_intent, extract_entities
from aquasentinel.scheduler import DailyAnomalyScheduler, SchedulerSettings
from aquasentinel.security import redact_personal_data


@pytest.fixture(autouse=True)
def use_offline_data_for_unit_tests(monkeypatch):
    """Unit tests must never depend on external network availability."""
    monkeypatch.setenv("AQUASENTINEL_DATA_MODE", "historical")


def test_nlp_routes_and_extracts_entities():
    assert classify_intent("Forecast demand for Central on 2024-01-01") == (
        "analysis", "forecast"
    )
    entities = extract_entities("Leak near Sensor S7 in East on 2023-12-14")
    assert entities["zone"] == "East"
    assert entities["sensor_id"] == "S7"
    assert entities["date"] == "2023-12-14"
    route = classify_intent("Show anomalies from the first 13 days of this month")
    period = extract_entities("Show anomalies from the first 13 days of this month")
    assert route == ("analysis", "daily_anomaly_scan")
    assert period["start_date"] == date.today().replace(day=1).isoformat()
    assert period["end_date"] == date.today().replace(day=min(13, date.today().day)).isoformat()
    historical = extract_entities("Show rainfall anomalies in Sri Lanka for the last 5 years")
    assert classify_intent("Show anomalies for the last 5 yrs") == (
        "analysis", "historical_anomaly_scan"
    )
    assert historical["period_years"] == 5
    assert historical["start_date"] is not None
    assert historical["end_date"] is not None
    assert classify_intent("Report a major pipe leak near Sensor S7 in East") == (
        "alert", "complaint"
    )


def test_live_feed_numeric_parser_preserves_zero_rainfall():
    assert _number(0) == 0.0
    assert _number("0") == 0.0


def test_memory_is_thread_scoped_and_redacts_contact_data(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.remember_turn(thread_id="one", request_id="r1", role="user",
                        content="Call me on +94 77 123 4567")
    store.remember_turn(thread_id="two", request_id="r2", role="user", content="hello")
    turns = store.recent_turns("one")
    assert len(turns) == 1
    assert "+94" not in turns[0]["content"]
    assert "redacted" in turns[0]["content"]
    assert redact_personal_data("Observed on 2026-09-13") == "Observed on 2026-09-13"


def test_collector_reads_latest_zone_snapshot(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    collector = CollectorAgent(store)
    result = collector.latest_readings("Central")
    assert result["success"] is True
    assert result["count"] == 1
    assert result["readings"][0]["zone"] == "Central"
    assert result["data_freshness"] == "historical_demo_data"


def test_live_collector_uses_public_source_and_overlays_real_meter(tmp_path: Path):
    class FakeOfficialSource:
        name = "official_test_source"

        @staticmethod
        def metadata():
            return {"publisher": "Official test publisher", "api_key_required": False}

        @staticmethod
        def latest_readings(zone=None):
            rows = [{
                "sensor_id": "SL-ID-WES-LIVE",
                "zone": "West",
                "consumption_liters": None,
                "reservoir_pct_full": 61.2,
                "reservoir_count": 4,
                "reservoir_districts": ["Kurunegala", "Puttalam"],
                "rainfall_mm": 2.5,
                "rainfall_gauge": "Test Gauge",
                "rainfall_observed_at": "2026-09-13T12:00:00+00:00",
                "reservoir_observed_date": "2026-09-13",
            }]
            return [row for row in rows if not zone or row["zone"] == zone]

    store = MemoryStore(tmp_path / "live.sqlite3")
    store.save_sensor_reading(
        sensor_id="METER-W-7", zone="West", observed_at="2026-09-13T12:05:00+00:00",
        metric="consumption", value=4321.0, unit="liters",
    )
    collector = CollectorAgent(
        store, live_source=FakeOfficialSource(), data_mode="live"
    )
    result = collector.latest_readings("West")
    assert result["success"] is True
    assert result["data_freshness"] == "live_official_public_data"
    assert result["sources"]["api_key_required"] is False
    assert result["readings"][0]["reservoir_pct_full"] == 61.2
    assert result["readings"][0]["consumption_liters"] == 4321.0
    assert result["readings"][0]["consumption_sensor_id"] == "METER-W-7"


def test_live_daily_scan_flags_anomalies_and_labels_missing_data():
    collected = {
        "success": True,
        "start_date": "2026-09-01",
        "end_date": "2026-09-02",
        "zone": "West",
        "sources": {"publisher": "Official test publisher"},
        "observations": [
            {"date": "2026-09-01", "zone": "West", "data_status": "observed",
             "rainfall_mm": 75.0, "reservoir_pct_full": None,
             "consumption_liters": None, "rainfall_gauge": "Gauge A"},
            {"date": "2026-09-02", "zone": "West", "data_status": "unavailable",
             "rainfall_mm": None, "reservoir_pct_full": None,
             "consumption_liters": None, "rainfall_gauge": "Gauge A"},
        ],
    }
    result = AnalysisAgentAdapter().scan_live_period(collected)
    assert result["anomaly_count"] == 1
    assert result["anomalies"][0]["date"] == "2026-09-01"
    assert result["unavailable_zone_days"] == 1
    assert result["daily_results"][1]["evaluated"] is False


def test_historical_scan_uses_seasonal_baseline_and_returns_annual_summary():
    observations = []
    for year in range(2021, 2026):
        for day, rainfall in (("01-01", 2.0), ("01-02", 4.0), ("01-03", 3.0)):
            observations.append({
                "zone": "West", "date": f"{year}-{day}",
                "rainfall_mm": rainfall, "data_status": "reanalysis",
            })
    observations.append({
        "zone": "West", "date": "2025-01-04",
        "rainfall_mm": 90.0, "data_status": "reanalysis",
    })
    result = AnalysisAgentAdapter().scan_historical_rainfall({
        "success": True,
        "start_date": "2021-01-01",
        "end_date": "2025-01-04",
        "data_kind": "test reanalysis",
        "observations": observations,
    })
    assert result["anomaly_count"] == 1
    assert result["anomalies"][0]["date"] == "2025-01-04"
    assert len(result["annual_summary"]) == 5
    assert result["scope"] == "historical_rainfall_only"


def test_alert_is_persistent_and_requires_review(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    alert = AlertAgent(store)
    result = alert.complaint("Brown water and chemical smell", zone="North")
    assert result["incident"]["severity"] == "critical"
    assert result["incident"]["category"] == "water_quality"
    assert result["human_review_required"] is True
    assert store.list_incidents(zone="North")[0]["incident_id"].startswith("INC-")


def test_live_scan_alerts_are_idempotent(tmp_path: Path):
    store = MemoryStore(tmp_path / "scan-alert.sqlite3")
    alert = AlertAgent(store)
    anomaly = {
        "date": "2026-09-13", "zone": "West", "severity": "high",
        "rainfall_mm": 75.0, "rainfall_threshold_mm": 50.0,
        "reservoir_pct_full": 60.0, "consumption_liters": None,
        "reasons": ["daily rainfall 75.0 mm exceeded the disclosed 50.0 mm threshold"],
    }
    first = alert.from_live_scan(anomaly, thread_id="scan")
    second = alert.from_live_scan(anomaly, thread_id="scan")
    assert first["created"] is True
    assert second["created"] is False
    assert first["incident"]["incident_id"] == second["incident"]["incident_id"]
    assert len(store.list_incidents(zone="West")) == 1


def test_automatic_scan_schedule_uses_sri_lanka_wall_clock():
    timezone = ZoneInfo("Asia/Colombo")
    settings = SchedulerSettings(
        enabled=True,
        timezone=timezone,
        times=(time(6), time(14), time(22)),
    )
    scheduler = DailyAnomalyScheduler(lambda _scheduled_for: {}, settings)

    assert scheduler.next_run(datetime(2026, 9, 15, 7, tzinfo=timezone)) == datetime(
        2026, 9, 15, 14, tzinfo=timezone
    )
    assert scheduler.next_run(datetime(2026, 9, 15, 23, tzinfo=timezone)) == datetime(
        2026, 9, 16, 6, tzinfo=timezone
    )


def test_automatic_scan_runs_complete_incident_workflow(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    system = AquaSentinelSystem(tmp_path / "automatic-scan.sqlite3")
    anomaly = {
        "date": "2026-09-15",
        "zone": "West",
        "severity": "high",
        "rainfall_mm": 75.0,
        "rainfall_threshold_mm": 50.0,
        "reservoir_pct_full": 60.0,
        "consumption_liters": None,
        "reasons": ["daily rainfall exceeded the threshold"],
    }
    monkeypatch.setattr(
        system.collector,
        "daily_observations",
        lambda **_kwargs: {"success": True, "observations": []},
    )
    monkeypatch.setattr(
        system.analysis,
        "scan_live_period",
        lambda _collected: {
            "success": True,
            "task": "daily_anomaly_scan",
            "anomalies": [anomaly],
            "anomaly_count": 1,
        },
    )
    scheduled_for = datetime(2026, 9, 15, 6, tzinfo=ZoneInfo("Asia/Colombo"))
    settings = SchedulerSettings(
        enabled=True,
        timezone=ZoneInfo("Asia/Colombo"),
        times=(time(6), time(14), time(22)),
    )
    scheduler = DailyAnomalyScheduler(
        lambda moment: system.run_daily_anomaly_scan(
            start_date=moment.date().isoformat(),
            end_date=moment.date().isoformat(),
        ),
        settings,
    )

    result = asyncio.run(scheduler.run_once(scheduled_for))

    assert result is not None
    assert result["success"] is True
    assert len(result["generated_alerts"]) == 1
    assert len(system.memory.list_incidents(zone="West")) == 1
    assert scheduler.status()["last_anomaly_count"] == 1
    assert scheduler.status()["last_incident_count"] == 1


def test_detected_anomalies_are_persisted_idempotently(tmp_path: Path):
    store = MemoryStore(tmp_path / "anomalies.sqlite3")
    anomaly = {
        "date": "2025-11-28", "zone": "West", "severity": "critical",
        "rainfall_mm": 217.5, "threshold_mm": 50.0,
        "reason": "Daily rainfall 217.5 mm exceeded the threshold.",
    }
    first = store.save_anomaly_event(
        scan_type="historical_rainfall", anomaly=anomaly,
        source="open_meteo_historical_reanalysis",
    )
    second = store.save_anomaly_event(
        scan_type="historical_rainfall", anomaly=anomaly,
        source="open_meteo_historical_reanalysis",
    )
    rows = store.list_anomaly_events(zone="West")
    assert first["event_id"] == second["event_id"]
    assert len(rows) == 1
    assert rows[0]["metrics"]["rainfall_mm"] == 217.5


def test_router_uses_agents_and_remembers_turns(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    system = AquaSentinelSystem(tmp_path / "system.sqlite3")
    first = system.invoke("Show the latest reservoir level in West", thread_id="test")
    assert first["routed_to"] == "collector"
    assert first["agents_used"] == ["router_agent", "collector_agent"]
    assert {"router.intent_classifier", "router.entity_extractor",
            "collector.feed_retrieval", "collector.sensor_validation",
            "collector.data_quality"}.issubset(first["subagents_used"])
    assert first["data"]["count"] == 1
    second = system.invoke("What did I ask before?", thread_id="test")
    assert second["routed_to"] == "memory"
    assert "router.memory_context" in second["subagents_used"]
    assert "reservoir level" in second["answer"]


def test_public_complaint_routes_to_alert(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    system = AquaSentinelSystem(tmp_path / "system.sqlite3")
    result = system.invoke("Complaint: burst pipe near sensor S7 in East", thread_id="citizen")
    assert result["routed_to"] == "alert"
    assert result["agents_used"] == ["router_agent", "alert_agent"]
    assert {"alert.classification", "alert.incident_lifecycle"}.issubset(
        result["subagents_used"]
    )
    assert result["data"]["incident"]["zone"] == "East"


def test_llm_intent_wording_is_canonicalized_before_analysis(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    system = AquaSentinelSystem(tmp_path / "canonical.sqlite3")

    class LLMDecision(SimpleNamespace):
        def model_dump(self, **_kwargs):
            return {"zone": "Central", "date": "2023-10-23", "period_days": 1}

    monkeypatch.setattr(
        system.llm,
        "route",
        lambda *_args, **_kwargs: LLMDecision(route="analysis", intent="detect anomaly"),
    )
    result = system.invoke(
        "Detect anomaly in Central on 2023-10-23", thread_id="canonical-test"
    )
    assert result["intent"] == "detect_anomaly"
    assert result["data"]["analysis"]["task"] == "detect_anomaly"
    assert result["data"]["analysis"]["is_anomaly"] is True
    assert result["agents_used"] == ["router_agent", "analysis_agent", "alert_agent"]
    assert {"analysis.saved_model_inference", "analysis.explainability_metadata",
            "alert.classification", "alert.incident_lifecycle"}.issubset(
        result["subagents_used"]
    )


def test_all_main_agents_expose_supervised_subagent_health(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    system = AquaSentinelSystem(tmp_path / "subagent-health.sqlite3")
    health = system.health_check(include_model=False)
    assert len(health["agents"]) == 5
    assert sum(len(agent["subagents"]) for agent in health["agents"].values()) == 15

    report = system.invoke("Create a weekly water usage report for North")
    assert report["routed_to"] == "summarizer"
    assert {"summarizer.evidence_grounding", "summarizer.operations_report"}.issubset(
        report["subagents_used"]
    )


def test_mcp_server_exposes_system_tools_and_resources(tmp_path: Path, monkeypatch):
    from mcp import Client
    from aquasentinel.mcp_server import build_server

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    system = AquaSentinelSystem(tmp_path / "mcp.sqlite3")
    system.memory.create_incident(
        source="test",
        category="heavy_rainfall",
        severity="high",
        summary="Test MCP incident",
        zone="West",
    )
    server = build_server(lambda: system)

    async def exercise_mcp():
        async with Client(server) as client:
            tools = await client.list_tools()
            names = {tool.name for tool in tools.tools}
            assert {
                "latest_water_readings",
                "run_today_anomaly_scan",
                "detect_consumption_anomaly",
                "list_anomalies",
                "list_open_incidents",
                "submit_water_complaint",
                "search_water_knowledge",
                "generate_operations_report",
                "get_agent_health",
            }.issubset(names)

            result = await client.call_tool("list_open_incidents", {"zone": "West"})
            assert result.structured_content["count"] == 1
            assert result.structured_content["incidents"][0]["status"] == "open"

            resources = await client.list_resources()
            uris = {str(resource.uri) for resource in resources.resources}
            assert "aquasentinel://incidents/open" in uris
            assert "aquasentinel://anomalies/recent" in uris

            prompts = await client.list_prompts()
            assert "review_water_operations" in {
                prompt.name for prompt in prompts.prompts
            }

    asyncio.run(exercise_mcp())


def test_rest_api_auth_chat_and_public_boundary(tmp_path: Path, monkeypatch):
    from aquasentinel import api as api_module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("AQUASENTINEL_API_KEY", "test-secret")
    system = AquaSentinelSystem(tmp_path / "api.sqlite3")
    system.memory.save_anomaly_event(
        scan_type="live_daily",
        anomaly={
            "date": "2026-09-14", "zone": "West", "severity": "high",
            "rainfall_mm": 61.0, "reason": "Test threshold exceeded.",
        },
        source="test_source",
    )
    monkeypatch.setattr(api_module, "get_system", lambda: system)

    async def exercise_api():
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert len(health.json()["agents"]) == 5

            preflight = await client.options(
                "/v1/chat",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert preflight.headers["access-control-allow-origin"] == (
                "http://localhost:5173"
            )

            denied = await client.post("/v1/chat", json={"message": "weekly report"})
            assert denied.status_code == 401

            allowed = await client.post(
                "/v1/chat",
                headers={"X-API-Key": "test-secret"},
                json={"message": "weekly report for South", "thread_id": "api-test"},
            )
            assert allowed.status_code == 200
            assert allowed.json()["routed_to"] == "summarizer"

            complaint = await client.post(
                "/v1/public/complaints",
                json={"message": "There is dirty water near sensor S9", "zone": "East"},
            )
            assert complaint.status_code == 200
            assert complaint.json()["incident"]["category"] == "water_quality"

            anomalies = await client.get(
                "/v1/anomalies?zone=West&severity=high",
                headers={"X-API-Key": "test-secret"},
            )
            assert anomalies.status_code == 200
            assert anomalies.json()["count"] == 1
            assert anomalies.json()["anomalies"][0]["metrics"]["rainfall_mm"] == 61.0

            public_usage = await client.post(
                "/v1/public/chat", json={"message": "weekly usage for West"}
            )
            assert public_usage.status_code == 200
            assert public_usage.json()["routed_to"] == "summarizer"

            public_forecast = await client.post(
                "/v1/public/chat", json={"message": "forecast demand for West"}
            )
            assert public_forecast.status_code == 403

    asyncio.run(exercise_api())
