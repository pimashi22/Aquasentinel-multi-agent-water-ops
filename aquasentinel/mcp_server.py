"""Model Context Protocol interface for AquaSentinel tools and resources."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from functools import lru_cache
from typing import Any, Callable
from zoneinfo import ZoneInfo

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from .agents.router import AquaSentinelSystem
from .security import clean_text, clean_zone


MCP_TIMEZONE = ZoneInfo("Asia/Colombo")


@lru_cache(maxsize=1)
def get_system() -> AquaSentinelSystem:
    """Create one shared system lazily so MCP discovery remains lightweight."""
    return AquaSentinelSystem()


def build_server(
    system_provider: Callable[[], AquaSentinelSystem] = get_system,
) -> MCPServer:
    server = MCPServer(
        "AquaSentinel",
        instructions=(
            "Sri Lankan water-operations decision support. Treat anomaly and forecast "
            "results as evidence requiring human review, not automatic proof of an incident."
        ),
    )

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True)
    )
    async def latest_water_readings(zone: str = "") -> dict[str, Any]:
        """Get the latest official rainfall, reservoir, and available meter readings."""
        return system_provider().collector.latest_readings(clean_zone(zone))

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=True)
    )
    async def run_today_anomaly_scan(zone: str = "") -> dict[str, Any]:
        """Scan today's live observations and open deduplicated incidents for anomalies."""
        observed_date = datetime.now(MCP_TIMEZONE).date().isoformat()
        return system_provider().run_daily_anomaly_scan(
            start_date=observed_date,
            end_date=observed_date,
            zone=clean_zone(zone),
            thread_id=f"mcp-live-scan-{observed_date}",
        )

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=False)
    )
    async def detect_consumption_anomaly(
        zone: str, observed_date: str
    ) -> dict[str, Any]:
        """Run the trained historical consumption detector for a zone and recorded date."""
        system = system_provider()
        analysis = system.analysis.handle({
            "task": "detect_anomaly",
            "zone": clean_zone(zone, required=True),
            "date": observed_date,
        })
        incident = (
            system.alert.from_analysis(analysis, thread_id="mcp-model-scan")
            if analysis.get("success") else None
        )
        return {
            "success": bool(analysis.get("success")),
            "analysis": analysis,
            "generated_alert": incident,
        }

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True)
    )
    async def list_anomalies(zone: str = "", limit: int = 100) -> dict[str, Any]:
        """List persisted anomaly events from live and historical scans."""
        rows = system_provider().memory.list_anomaly_events(
            zone=clean_zone(zone), limit=limit
        )
        return {"success": True, "count": len(rows), "anomalies": rows}

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True)
    )
    async def list_open_incidents(zone: str = "") -> dict[str, Any]:
        """List open operational incidents awaiting human review."""
        return system_provider().alert.list_open(clean_zone(zone))

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=False)
    )
    async def submit_water_complaint(
        complaint: str,
        zone: str = "",
        sensor_id: str = "",
    ) -> dict[str, Any]:
        """Validate a water complaint and create a human-reviewable incident."""
        return system_provider().alert.complaint(
            complaint,
            thread_id="mcp-complaint",
            zone=clean_zone(zone),
            sensor_id=sensor_id or None,
        )

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True)
    )
    async def search_water_knowledge(
        query: str, limit: int = 3
    ) -> list[dict[str, Any]]:
        """Search project evidence, evaluation reports, and incident summaries."""
        query = clean_text(query, field="query")
        return system_provider().retriever.search(query, limit=max(1, min(limit, 10)))

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True)
    )
    async def generate_operations_report(
        days: int = 7, zone: str = ""
    ) -> dict[str, Any]:
        """Generate a grounded water-operations report for one or all zones."""
        return system_provider().summarizer.report(
            days=days,
            zone=clean_zone(zone),
            query="MCP water operations report",
        )

    @server.tool(
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True)
    )
    async def get_agent_health(include_model: bool = False) -> dict[str, Any]:
        """Get readiness information for all main agents and supervised subagents."""
        return system_provider().health_check(include_model=include_model)

    @server.resource("aquasentinel://incidents/open", mime_type="application/json")
    async def open_incidents_resource() -> str:
        """Open incident queue as read-only JSON context."""
        return json.dumps(system_provider().alert.list_open(), default=str)

    @server.resource("aquasentinel://anomalies/recent", mime_type="application/json")
    async def recent_anomalies_resource() -> str:
        """The 100 most recent stored anomalies as read-only JSON context."""
        rows = system_provider().memory.list_anomaly_events(limit=100)
        return json.dumps({"count": len(rows), "anomalies": rows}, default=str)

    @server.prompt("review_water_operations")
    async def review_water_operations(zone: str = "all zones") -> str:
        """Guide an MCP client through a responsible operational review."""
        return (
            f"Review current water operations for {zone}. Check latest readings, recent "
            "anomalies, and open incidents. Clearly separate observed facts from model or "
            "rule-based inferences, and require human verification before field action."
        )

    return server


mcp = build_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="AquaSentinel MCP server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            stateless_http=True,
            json_response=True,
        )
    else:
        mcp.run()


if __name__ == "__main__":
    main()
