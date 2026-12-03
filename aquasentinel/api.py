"""FastAPI REST/JSON communication layer for the Router and individual agents."""

from __future__ import annotations

import os
import secrets
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from .agents.router import AquaSentinelSystem
from .nlp import classify_intent, extract_entities
from .scheduler import DailyAnomalyScheduler, SchedulerSettings
from .security import ValidationError, clean_thread_id, clean_zone


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=1_000)
    thread_id: str = Field(default="demo", min_length=1, max_length=64)


class AgentTaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent: Literal["collector", "analysis", "alert", "summarizer", "router"]
    task: str = Field(min_length=1, max_length=40)
    payload: dict[str, Any] = Field(default_factory=dict)
    thread_id: str = Field(default="api", min_length=1, max_length=64)


class ComplaintRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=5, max_length=1_000)
    zone: Literal["Central", "East", "North", "South", "West"] | None = None
    sensor_id: str | None = Field(default=None, max_length=40)
    thread_id: str = Field(default="public", min_length=1, max_length=64)


class PublicChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=2, max_length=1_000)


@lru_cache(maxsize=1)
def get_system() -> AquaSentinelSystem:
    return AquaSentinelSystem()


async def require_staff_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("AQUASENTINEL_API_KEY")
    if expected and (not x_api_key or not secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Missing or invalid X-API-Key.")


def _scheduled_scan(scheduled_for: datetime) -> dict[str, Any]:
    observed_date = scheduled_for.date().isoformat()
    thread_id = f"auto-scan-{observed_date}-{scheduled_for:%H%M}"
    return get_system().run_daily_anomaly_scan(
        start_date=observed_date,
        end_date=observed_date,
        thread_id=thread_id,
    )


@asynccontextmanager
async def lifespan(application: FastAPI):
    scheduler = DailyAnomalyScheduler(
        _scheduled_scan, SchedulerSettings.from_environment()
    )
    application.state.anomaly_scheduler = scheduler
    await scheduler.start()
    try:
        yield
    finally:
        await scheduler.stop()


app = FastAPI(
    title="AquaSentinel AI API",
    version="1.0.0",
    description="REST/JSON communication boundary for five LangGraph-coordinated agents.",
    lifespan=lifespan,
)


def _cors_origins() -> list[str]:
    configured = os.getenv("AQUASENTINEL_CORS_ORIGINS", "")
    if configured.strip():
        return [origin.strip() for origin in configured.split(",") if origin.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    result = get_system().health_check()
    scheduler = getattr(app.state, "anomaly_scheduler", None)
    result["automatic_anomaly_scans"] = scheduler.status() if scheduler else {
        "enabled": False,
        "running": False,
    }
    return result


@app.post("/v1/chat", dependencies=[Depends(require_staff_key)])
async def chat(request: ChatRequest) -> dict[str, Any]:
    try:
        return get_system().invoke(request.message, thread_id=request.thread_id)
    except ValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/v1/agents/dispatch", dependencies=[Depends(require_staff_key)])
async def dispatch(request: AgentTaskRequest) -> dict[str, Any]:
    try:
        return get_system().dispatch(
            request.agent, request.task, request.payload, thread_id=request.thread_id
        )
    except ValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/v1/incidents", dependencies=[Depends(require_staff_key)])
async def incidents(zone: str | None = None, limit: int = 50) -> dict[str, Any]:
    try:
        zone = clean_zone(zone)
        rows = get_system().memory.list_incidents(zone=zone, limit=limit)
        return {"success": True, "count": len(rows), "incidents": rows}
    except ValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/v1/anomalies", dependencies=[Depends(require_staff_key)])
async def anomalies(
    zone: str | None = None,
    severity: Literal["low", "medium", "high", "critical"] | None = None,
    scan_type: str | None = Query(default=None, max_length=60),
    limit: int = Query(default=10_000, ge=1, le=50_000),
) -> dict[str, Any]:
    """Return persisted anomaly events for the React and Streamlit dashboards."""
    try:
        zone = clean_zone(zone)
        rows = get_system().memory.list_anomaly_events(zone=zone, limit=limit)
        if severity:
            rows = [row for row in rows if row["severity"] == severity]
        if scan_type:
            rows = [row for row in rows if row["scan_type"] == scan_type]
        return {"success": True, "count": len(rows), "anomalies": rows}
    except ValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/v1/memory/{thread_id}", dependencies=[Depends(require_staff_key)])
async def memory(thread_id: str, limit: int = 20) -> dict[str, Any]:
    try:
        thread_id = clean_thread_id(thread_id)
        rows = get_system().memory.recent_turns(thread_id, limit=limit)
        return {"success": True, "thread_id": thread_id, "turns": rows}
    except ValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/v1/public/complaints")
async def public_complaint(request: ComplaintRequest) -> dict[str, Any]:
    """Public boundary is deliberately limited to complaint creation."""
    try:
        return get_system().alert.complaint(
            request.message, thread_id=request.thread_id,
            zone=request.zone, sensor_id=request.sensor_id,
        )
    except ValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/v1/public/chat")
async def public_chat(request: PublicChatRequest) -> dict[str, Any]:
    """Privacy-limited citizen assistant: zone aggregates and complaints only."""
    try:
        route, intent = classify_intent(request.message)
        entities = extract_entities(request.message)
        system = get_system()
        if route == "alert":
            result = system.alert.complaint(
                request.message, thread_id="public-chat", zone=entities.get("zone"),
                sensor_id=entities.get("sensor_id"),
            )
            return {"success": True, "routed_to": "alert", "answer": result["explanation"]}
        if route == "collector":
            result = system.collector.latest_readings(entities.get("zone"))
            return {"success": True, "routed_to": "collector",
                    "answer": result["explanation"], "data": result["readings"]}
        if route == "summarizer":
            usage = system.collector.usage_summary(
                days=entities.get("period_days", 7), zone=entities.get("zone")
            )
            answer = (
                f"Recorded {usage['total_liters']:,.0f} litres over "
                f"{usage['period_days']} day(s) ending {usage['end_date']}."
                if usage["total_liters"] is not None
                else "No real consumption-meter readings are available for that period."
            )
            return {"success": True, "routed_to": "summarizer", "answer": answer,
                    "data": usage}
        raise HTTPException(
            status_code=403,
            detail="Public chat supports zone usage/readings and issue reporting only.",
        )
    except ValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
