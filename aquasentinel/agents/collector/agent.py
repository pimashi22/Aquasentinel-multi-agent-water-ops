"""Collector Agent: reads official public feeds and accepts live meter readings."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

from ...config import DATA_DIR, KNOWN_ZONES
from ...memory import MemoryStore
from ...security import ValidationError
from .sources import LiveDataError, SriLankaIrrigationSource
from .subagents import (
    DataQualitySubagent,
    FeedRetrievalSubagent,
    SensorValidationSubagent,
)


class CollectorAgent:
    name = "collector_agent"

    def __init__(
        self,
        memory: MemoryStore,
        data_dir: str | Path = DATA_DIR,
        *,
        live_source: SriLankaIrrigationSource | None = None,
        data_mode: str | None = None,
    ):
        self.memory = memory
        self.data_dir = Path(data_dir)
        self.data_mode = (data_mode or os.getenv("AQUASENTINEL_DATA_MODE", "live")).casefold()
        if self.data_mode not in {"live", "historical"}:
            raise ValueError("AQUASENTINEL_DATA_MODE must be 'live' or 'historical'.")
        self.live_source = live_source or SriLankaIrrigationSource()
        self.feed_subagent = FeedRetrievalSubagent(self.data_dir, self.live_source)
        self.validation_subagent = SensorValidationSubagent()
        self.data_quality_subagent = DataQualitySubagent()
        self._rows = self._load_historical_feeds()

    @staticmethod
    def sensor_id(zone: str) -> str:
        return f"WM-{zone[:3].upper()}-001"

    def _load_historical_feeds(self) -> list[dict[str, Any]]:
        feeds = self.feed_subagent.historical_feeds()
        return self.data_quality_subagent.merge_historical_feeds(feeds, self.sensor_id)

    def _delegation(self, *subagents: Any) -> dict[str, Any]:
        """Expose auditable internal delegation without changing the public API."""
        used = [
            {"name": item.name, "role": item.role, "status": "completed"}
            for item in subagents
        ]
        return {
            "subagents_used": [item["name"] for item in used],
            "subagent_details": used,
            "subagent_flow": [self.name, *(item.name for item in subagents)],
        }

    @property
    def latest_date(self) -> str | None:
        return max((row["date"] for row in self._rows), default=None)

    def _historical_latest_readings(self, zone: str | None = None) -> dict[str, Any]:
        zone = self.validation_subagent.zone(zone)
        latest = self.latest_date
        rows = [row for row in self._rows if row["date"] == latest]
        if zone:
            rows = [row for row in rows if row["zone"] == zone]
        return {
            "success": True,
            "agent": self.name,
            "task": "latest_readings",
            "as_of": latest,
            "readings": rows,
            "count": len(rows),
            "explanation": (
                f"Retrieved {len(rows)} latest validated sensor snapshot(s)"
                + (f" for {zone}" if zone else " across all zones")
                + f" from {latest}."
            ),
            "data_freshness": "historical_demo_data",
            "sources": {"type": "bundled synthetic CSVs", "api_key_required": False},
            "data_quality": self.data_quality_subagent.quality_summary(rows),
            **self._delegation(
                self.validation_subagent,
                self.feed_subagent,
                self.data_quality_subagent,
            ),
        }

    def _add_ingested_sensor_data(self, rows: list[dict[str, Any]]) -> None:
        """Overlay values received from real meters through the ingest endpoint."""
        self.data_quality_subagent.overlay_ingested_sensor_data(rows, self.memory)

    @staticmethod
    def _live_explanation(rows: list[dict[str, Any]], zone: str | None) -> str:
        scope = zone or "all five zones"
        details = []
        for row in rows:
            reservoir = row.get("reservoir_pct_full")
            rain = row.get("rainfall_mm")
            details.append(
                f"{row['zone']}: reservoir {reservoir:.1f}% across "
                f"{row.get('reservoir_count', 0)} reservoirs; latest rainfall "
                f"{rain:.1f} mm at {row.get('rainfall_gauge', 'unknown gauge')}"
                if reservoir is not None and rain is not None
                else f"{row['zone']}: some live values are unavailable"
            )
        missing_consumption = any(row.get("consumption_liters") is None for row in rows)
        message = f"Retrieved live official water observations for {scope}. " + " | ".join(details)
        if missing_consumption:
            message += ". Consumption is not fabricated; connect a real meter through sensor ingest to populate it"
        return message + "."

    def latest_readings(self, zone: str | None = None) -> dict[str, Any]:
        zone = self.validation_subagent.zone(zone)
        if self.data_mode == "historical":
            return self._historical_latest_readings(zone)
        try:
            rows = self.feed_subagent.latest(zone)
            self._add_ingested_sensor_data(rows)
        except LiveDataError as error:
            return {
                "success": False,
                "agent": self.name,
                "task": "latest_readings",
                "error_type": "live_source_unavailable",
                "error": str(error),
                "readings": [],
                "count": 0,
                "explanation": (
                    f"Live official data could not be retrieved ({error}). "
                    "No synthetic reading was substituted."
                ),
                "data_freshness": "unavailable",
                "sources": self.live_source.metadata(),
                **self._delegation(self.validation_subagent, self.feed_subagent),
            }
        return {
            "success": True,
            "agent": self.name,
            "task": "latest_readings",
            "as_of": max(
                (row.get("rainfall_observed_at") or row.get("reservoir_observed_date") or ""
                 for row in rows),
                default=None,
            ),
            "readings": rows,
            "count": len(rows),
            "explanation": self._live_explanation(rows, zone),
            "data_freshness": "live_official_public_data",
            "sources": self.live_source.metadata(),
            "data_quality": self.data_quality_subagent.quality_summary(rows),
            "zone_mapping": {
                "method": "operating zone to Sri Lankan reservoir districts; nearest rain gauge",
                "districts": {
                    row["zone"]: row.get("reservoir_districts", []) for row in rows
                },
            },
            **self._delegation(
                self.validation_subagent,
                self.feed_subagent,
                self.data_quality_subagent,
            ),
        }

    def usage_summary(
        self, *, days: int = 7, zone: str | None = None, end_date: str | None = None
    ) -> dict[str, Any]:
        zone = self.validation_subagent.zone(zone)
        end = end_date or (
            datetime.now().date().isoformat() if self.data_mode == "live" else self.latest_date
        )
        try:
            end_dt = datetime.strptime(end, "%Y-%m-%d").date()
        except (TypeError, ValueError) as error:
            raise ValidationError("end_date must use YYYY-MM-DD.") from error
        days = max(1, min(int(days), 90))
        source_rows: list[dict[str, Any]]
        if self.data_mode == "live":
            source_rows = [
                {"zone": row["zone"], "date": row["observed_at"][:10],
                 "consumption_liters": row["value"]}
                for row in self.memory.sensor_readings(metric="consumption", zone=zone)
            ]
        else:
            source_rows = self._rows
        zones = self.data_quality_subagent.aggregate_usage(
            source_rows, end=end_dt, days=days, zone=zone
        )
        total = round(sum(item["total_liters"] for item in zones), 1) if zones else None
        return {
            "period_days": days,
            "end_date": end,
            "zones": zones,
            "total_liters": total,
            "data_freshness": (
                "live_ingested_meter_data" if zones and self.data_mode == "live"
                else "no_live_meter_data" if self.data_mode == "live"
                else "historical_demo_data"
            ),
            "reading_count": sum(item["days"] for item in zones),
            **self._delegation(self.validation_subagent, self.data_quality_subagent),
        }

    def daily_observations(
        self, *, start_date: str, end_date: str, zone: str | None = None
    ) -> dict[str, Any]:
        """Collect a real daily series for live anomaly scanning."""
        zone = self.validation_subagent.zone(zone)
        start, end = self.validation_subagent.period(start_date, end_date)
        if self.data_mode != "live":
            raise ValidationError(
                "Daily operational anomaly scans require AQUASENTINEL_DATA_MODE=live."
            )
        try:
            rows = self.feed_subagent.daily(start, end, zone)
            snapshots = self.feed_subagent.latest(zone)
        except LiveDataError as error:
            return {
                "success": False,
                "agent": self.name,
                "task": "daily_observations",
                "error_type": "live_source_unavailable",
                "error": str(error),
                "observations": [],
                "explanation": f"Could not retrieve official daily observations: {error}",
                "sources": self.live_source.metadata(),
                **self._delegation(self.validation_subagent, self.feed_subagent),
            }

        # Persist and merge through the quality subagent so the Collector remains
        # orchestration-focused and upstream gaps are handled consistently.
        self.data_quality_subagent.persist_official_observations(
            rows, snapshots, self.memory
        )
        rows = self.data_quality_subagent.merge_daily_observations(
            rows,
            snapshots,
            self.memory,
            start_date=start_date,
            end_date=end_date,
            zone=zone,
        )
        available_days = sum(1 for row in rows if row["data_status"] != "unavailable")
        return {
            "success": True,
            "agent": self.name,
            "task": "daily_observations",
            "start_date": start_date,
            "end_date": end_date,
            "zone": zone,
            "observations": rows,
            "available_zone_days": available_days,
            "requested_zone_days": len(rows),
            "sources": self.live_source.metadata(),
            "data_quality": self.data_quality_subagent.quality_summary(rows),
            "explanation": (
                f"Collected {available_days} observed zone-day(s) from official feeds "
                f"for {start_date} through {end_date}."
            ),
            **self._delegation(
                self.validation_subagent,
                self.feed_subagent,
                self.data_quality_subagent,
            ),
        }

    def historical_rainfall_observations(
        self, *, start_date: str, end_date: str, zone: str | None = None
    ) -> dict[str, Any]:
        """Collect a multi-year Sri Lankan rainfall reanalysis series."""
        zone = self.validation_subagent.zone(zone)
        start, end = self.validation_subagent.period(start_date, end_date)
        if self.data_mode != "live":
            raise ValidationError(
                "Historical real-data scans require AQUASENTINEL_DATA_MODE=live."
            )
        try:
            rows = self.feed_subagent.historical_rainfall(start, end, zone)
        except LiveDataError as error:
            return {
                "success": False,
                "agent": self.name,
                "task": "historical_rainfall_observations",
                "error_type": "historical_source_unavailable",
                "error": str(error),
                "observations": [],
                "sources": self.live_source.metadata(),
                **self._delegation(self.validation_subagent, self.feed_subagent),
            }
        available = sum(1 for row in rows if row["data_status"] == "reanalysis")
        return {
            "success": True,
            "agent": self.name,
            "task": "historical_rainfall_observations",
            "start_date": start_date,
            "end_date": end_date,
            "zone": zone,
            "observations": rows,
            "available_zone_days": available,
            "requested_zone_days": len(rows),
            "data_kind": "ERA5-family weather reanalysis, not a rain-gauge observation",
            "sources": self.live_source.metadata(),
            "data_quality": self.data_quality_subagent.quality_summary(rows),
            "explanation": (
                f"Collected {available} historical rainfall zone-day(s) for "
                f"{start_date} through {end_date}."
            ),
            **self._delegation(
                self.validation_subagent,
                self.feed_subagent,
                self.data_quality_subagent,
            ),
        }

    def ingest(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist a sensor reading (used by the REST/MCP boundary)."""
        reading = self.validation_subagent.ingest_payload(payload)
        saved = self.data_quality_subagent.persist_validated_reading(
            reading, self.memory
        )
        return {"success": True, "agent": self.name, "task": "ingest", "reading": saved,
                "explanation": (
                    f"Accepted {reading['metric']} reading from {reading['sensor_id']} "
                    f"in {reading['zone']}."
                ),
                **self._delegation(
                    self.validation_subagent, self.data_quality_subagent
                )}

    def health_check(self) -> dict[str, Any]:
        return {"status": "ready", "agent": self.name, "records": len(self._rows),
                "data_mode": self.data_mode,
                "live_source": self.live_source.name,
                "historical_latest_date": self.latest_date, "zones": list(KNOWN_ZONES),
                "capabilities": [
                    "latest_readings", "daily_observations",
                    "historical_rainfall_observations", "usage_summary", "ingest"
                ],
                "subagents": {
                    self.feed_subagent.name: self.feed_subagent.health_check(),
                    self.validation_subagent.name: self.validation_subagent.health_check(),
                    self.data_quality_subagent.name: self.data_quality_subagent.health_check(),
                }}
