"""Bounded subagents coordinated by :class:`CollectorAgent`.

These components are deliberately deterministic.  They do not make routing
decisions themselves; the Collector Agent delegates data acquisition,
validation, and data-quality work to them and remains the public boundary.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from ...memory import MemoryStore
from ...security import ValidationError, clean_sensor_id, clean_zone
from .sources import SriLankaIrrigationSource


class FeedRetrievalSubagent:
    """Retrieve bundled history and real public Sri Lankan observations."""

    name = "collector.feed_retrieval"
    role = "live and historical feed retrieval"

    def __init__(self, data_dir: Path, live_source: SriLankaIrrigationSource):
        self.data_dir = data_dir
        self.live_source = live_source

    @staticmethod
    def _read(path: Path) -> list[dict[str, str]]:
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def historical_feeds(self) -> dict[str, list[dict[str, str]]]:
        raw = self.data_dir / "raw"
        return {
            "consumption": self._read(raw / "water_consumption_with_anomalies.csv"),
            "rainfall": self._read(raw / "rainfall.csv"),
            "reservoir": self._read(raw / "reservoir_levels.csv"),
        }

    def latest(self, zone: str | None) -> list[dict[str, Any]]:
        return self.live_source.latest_readings(zone)

    def daily(self, start: date, end: date, zone: str | None) -> list[dict[str, Any]]:
        return self.live_source.daily_rainfall(start, end, zone)

    def historical_rainfall(
        self, start: date, end: date, zone: str | None
    ) -> list[dict[str, Any]]:
        return self.live_source.historical_rainfall(start, end, zone)

    def health_check(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "status": "ready",
            "live_source": self.live_source.name,
            "capabilities": [
                "bundled_historical_feeds",
                "latest_official_observations",
                "daily_official_rainfall",
                "historical_rainfall_reanalysis",
            ],
        }


class SensorValidationSubagent:
    """Normalize and validate zones, periods, and incoming meter readings."""

    name = "collector.sensor_validation"
    role = "input and sensor-reading validation"

    _METRICS: dict[str, tuple[str, float, float]] = {
        "consumption": ("liters", 0, 1_000_000),
        "flow": ("liters_per_minute", 0, 100_000),
        "rainfall": ("mm", 0, 2_000),
        "reservoir_level": ("percent", 0, 100),
        "water_quality_ph": ("pH", 0, 14),
    }

    def zone(self, value: str | None, *, required: bool = False) -> str | None:
        return clean_zone(value, required=required)

    @staticmethod
    def period(start_date: str, end_date: str) -> tuple[date, date]:
        try:
            return (
                datetime.strptime(start_date, "%Y-%m-%d").date(),
                datetime.strptime(end_date, "%Y-%m-%d").date(),
            )
        except (TypeError, ValueError) as error:
            raise ValidationError(
                "start_date and end_date must use YYYY-MM-DD."
            ) from error

    def ingest_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        sensor_id = clean_sensor_id(payload.get("sensor_id"))
        if not sensor_id:
            raise ValidationError("sensor_id is required.")
        zone = self.zone(payload.get("zone"), required=True)
        observed_at = str(payload.get("observed_at", ""))
        try:
            datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValidationError(
                "observed_at must be an ISO-8601 date or timestamp."
            ) from error
        metric = str(payload.get("metric", "")).strip().casefold()
        if metric not in self._METRICS:
            raise ValidationError(
                f"metric must be one of: {', '.join(sorted(self._METRICS))}."
            )
        try:
            value = float(payload.get("value"))
        except (TypeError, ValueError) as error:
            raise ValidationError("value must be numeric.") from error
        unit, low, high = self._METRICS[metric]
        if not low <= value <= high:
            raise ValidationError(
                f"value for {metric} must be between {low:g} and {high:g}."
            )
        return {
            "sensor_id": sensor_id,
            "zone": zone,
            "observed_at": observed_at,
            "metric": metric,
            "value": value,
            "unit": unit,
        }

    def health_check(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "status": "ready",
            "supported_metrics": sorted(self._METRICS),
        }


class DataQualitySubagent:
    """Merge feeds, overlay trusted meter data, and report completeness."""

    name = "collector.data_quality"
    role = "data quality, deduplication, merging, and persistence"

    @staticmethod
    def merge_historical_feeds(
        feeds: dict[str, list[dict[str, str]]],
        sensor_id: Callable[[str], str],
    ) -> list[dict[str, Any]]:
        rainfall = {
            (row["region"], row["date"]): row for row in feeds["rainfall"]
        }
        reservoir = {
            (row["region"], row["date"]): row for row in feeds["reservoir"]
        }
        rows: list[dict[str, Any]] = []
        for source in feeds["consumption"]:
            zone, observed = source["region"], source["date"]
            rain = rainfall.get((zone, observed), {})
            level = reservoir.get((zone, observed), {})
            rows.append({
                "sensor_id": sensor_id(zone),
                "zone": zone,
                "date": observed,
                "consumption_liters": float(source["consumption_liters"]),
                "rainfall_mm": float(rain["rainfall_mm"]) if rain else None,
                "reservoir_pct_full": (
                    float(level["reservoir_pct_full"]) if level else None
                ),
                "source": "synthetic_csv",
            })
        return rows

    @staticmethod
    def overlay_ingested_sensor_data(
        rows: list[dict[str, Any]], memory: MemoryStore
    ) -> None:
        by_zone = {row["zone"]: row for row in rows}
        for reading in memory.latest_sensor_readings():
            row = by_zone.get(reading["zone"])
            if not row:
                continue
            metric = reading["metric"]
            row.setdefault("ingested_sensor_metrics", {})[metric] = {
                "value": reading["value"],
                "unit": reading["unit"],
                "sensor_id": reading["sensor_id"],
                "observed_at": reading["observed_at"],
            }
            if metric == "consumption":
                row["consumption_liters"] = reading["value"]
                row["consumption_observed_at"] = reading["observed_at"]
                row["consumption_sensor_id"] = reading["sensor_id"]

    @staticmethod
    def quality_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        fields = ("rainfall_mm", "reservoir_pct_full", "consumption_liters")
        missing = {
            field: sum(row.get(field) is None for row in rows) for field in fields
        }
        return {
            "records_evaluated": len(rows),
            "missing_values": missing,
            "complete_records": sum(
                all(row.get(field) is not None for field in fields) for row in rows
            ),
            "fabricated_missing_values": False,
        }

    @staticmethod
    def persist_official_observations(
        rows: list[dict[str, Any]],
        snapshots: list[dict[str, Any]],
        memory: MemoryStore,
    ) -> None:
        for row in rows:
            if row.get("data_status") == "observed" and row.get("rainfall_mm") is not None:
                memory.save_sensor_reading(
                    sensor_id=f"SL-RF-{row['zone'].upper()}",
                    zone=row["zone"],
                    observed_at=f"{row['date']}T23:59:59+05:30",
                    metric="rainfall",
                    value=float(row["rainfall_mm"]),
                    unit="mm",
                )
        for snapshot in snapshots:
            observed_date = snapshot.get("reservoir_observed_date")
            storage = snapshot.get("reservoir_pct_full")
            if observed_date and storage is not None:
                memory.save_sensor_reading(
                    sensor_id=f"SL-RES-{snapshot['zone'].upper()}",
                    zone=snapshot["zone"],
                    observed_at=f"{observed_date}T23:59:59+05:30",
                    metric="reservoir_level",
                    value=float(storage),
                    unit="percent",
                )

    @staticmethod
    def merge_daily_observations(
        rows: list[dict[str, Any]],
        snapshots: list[dict[str, Any]],
        memory: MemoryStore,
        *,
        start_date: str,
        end_date: str,
        zone: str | None,
    ) -> list[dict[str, Any]]:
        snapshot_by_zone = {item["zone"]: item for item in snapshots}
        stored_rainfall = {
            (item["zone"], item["observed_at"][:10]): item
            for item in memory.sensor_readings(metric="rainfall", zone=zone)
            if item["sensor_id"].startswith("SL-RF-")
            and start_date <= item["observed_at"][:10] <= end_date
        }
        stored_reservoir = {
            (item["zone"], item["observed_at"][:10]): item
            for item in memory.sensor_readings(metric="reservoir_level", zone=zone)
            if item["sensor_id"].startswith("SL-RES-")
            and start_date <= item["observed_at"][:10] <= end_date
        }
        meter_totals: dict[tuple[str, str], float] = defaultdict(float)
        meter_counts: dict[tuple[str, str], int] = defaultdict(int)
        for reading in memory.sensor_readings(metric="consumption", zone=zone):
            day = reading["observed_at"][:10]
            if start_date <= day <= end_date:
                key = (reading["zone"], day)
                meter_totals[key] += float(reading["value"])
                meter_counts[key] += 1
        for row in rows:
            key = (row["zone"], row["date"])
            if row.get("data_status") == "unavailable" and key in stored_rainfall:
                row["rainfall_mm"] = stored_rainfall[key]["value"]
                row["data_status"] = "cached_official_observation"
                row["observation_count"] = 1
            row["consumption_liters"] = (
                round(meter_totals[key], 1) if key in meter_totals else None
            )
            row["consumption_observation_count"] = meter_counts.get(key, 0)
            snapshot = snapshot_by_zone.get(row["zone"], {})
            if row["date"] == snapshot.get("reservoir_observed_date"):
                row["reservoir_pct_full"] = snapshot.get("reservoir_pct_full")
                row["reservoir_count"] = snapshot.get("reservoir_count")
            elif key in stored_reservoir:
                row["reservoir_pct_full"] = stored_reservoir[key]["value"]
                row["reservoir_count"] = None
            else:
                row["reservoir_pct_full"] = None
                row["reservoir_count"] = 0
        return rows

    @staticmethod
    def aggregate_usage(
        source_rows: list[dict[str, Any]],
        *,
        end: date,
        days: int,
        zone: str | None,
    ) -> list[dict[str, Any]]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in source_rows:
            observed = datetime.strptime(row["date"], "%Y-%m-%d").date()
            age = (end - observed).days
            if 0 <= age < days and (not zone or row["zone"] == zone):
                grouped[row["zone"]].append(row["consumption_liters"])
        return [
            {
                "zone": item,
                "days": len(values),
                "total_liters": round(sum(values), 1),
                "average_daily_liters": round(mean(values), 1),
            }
            for item, values in sorted(grouped.items())
        ]

    @staticmethod
    def persist_validated_reading(
        reading: dict[str, Any], memory: MemoryStore
    ) -> dict[str, Any]:
        return memory.save_sensor_reading(**reading)

    def health_check(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "status": "ready",
            "capabilities": [
                "feed_merging",
                "meter_overlay",
                "completeness_assessment",
                "observation_persistence",
                "usage_aggregation",
            ],
        }
