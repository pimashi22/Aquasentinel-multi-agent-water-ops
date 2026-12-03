"""Public, read-only live data adapters used by the Collector Agent.

The Sri Lanka Irrigation Department publishes its reservoir dashboard through a
CSV-backed ArcGIS web map and its hydrometric rainfall observations through a
public ArcGIS FeatureServer.  Neither endpoint requires an API key.
"""

from __future__ import annotations

import csv
import io
import math
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx


RESERVOIR_CSV_URL = (
    "https://docs.google.com/spreadsheets/d/e/"
    "2PACX-1vTcSGhi9RESl7CMCl1TQnrKe07Gx5Q696YiSB9jneIHqIP9lifpqSErgI3D5k9KtQXSdW5JpycIIr5e/"
    "pub?output=csv"
)
RAINFALL_QUERY_URL = (
    "https://services3.arcgis.com/J7ZFXmR8rSmQ3FGf/arcgis/rest/services/"
    "gauges_2_view/FeatureServer/0/query"
)
HISTORICAL_WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
PUBLISHER_URL = (
    "https://irrigation.gov.lk/web/index.php?Itemid=201&id=84&lang=en&"
    "option=com_content&view=article"
)

# The existing ML model uses five abstract operating zones.  These mappings make
# their geographic meaning explicit for the live Sri Lankan feeds.
ZONE_DISTRICTS: dict[str, tuple[str, ...]] = {
    "Central": ("Kandy", "Badulla"),
    "East": ("Ampara", "Batticaloa", "Trincomalee"),
    "North": ("Anuradhapura", "Mannar", "Polonnaruwa"),
    "South": ("Galle", "Hambantota", "Monaragala"),
    "West": ("Kurunegala", "Puttalam"),
}

# Representative coordinates used only to choose the nearest live rain gauge.
ZONE_COORDINATES: dict[str, tuple[float, float]] = {
    "Central": (7.2906, 80.6337),   # Kandy
    "East": (7.7170, 81.7000),      # Batticaloa
    "North": (8.7514, 80.4971),     # Vavuniya
    "South": (6.0329, 80.2168),     # Galle
    "West": (6.9271, 79.8612),      # Colombo
}


class LiveDataError(RuntimeError):
    """Raised when an external public feed cannot provide usable data."""


def _number(value: object) -> float | None:
    text = ("" if value is None else str(value)).strip().replace(",", "").replace("%", "")
    if not text or text in {"-", "–", "—"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _published_date(rows: list[list[str]]) -> str | None:
    months = (
        "January|February|March|April|May|June|July|August|September|"
        "October|November|December"
    )
    pattern = re.compile(rf"(\d{{1,2}})-({months})-(\d{{4}})", re.I)
    for row in rows[:8]:
        match = pattern.search(" ".join(row))
        if match:
            parsed = datetime.strptime(match.group(0), "%d-%B-%Y")
            return parsed.date().isoformat()
    return None


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    value = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.atan2(math.sqrt(value), math.sqrt(1 - value))


class SriLankaIrrigationSource:
    """Fetch and combine official reservoir and hydrometric rainfall readings."""

    name = "sri_lanka_irrigation_department"

    def __init__(self, *, timeout_seconds: float = 12.0, cache_seconds: int = 300):
        self.timeout_seconds = timeout_seconds
        self.cache_seconds = cache_seconds
        self._cached_at = 0.0
        self._cached_rows: list[dict[str, Any]] = []

    def _request_text(self, url: str) -> str:
        try:
            with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                response = client.get(url, headers={"User-Agent": "AquaSentinel-Academic/1.0"})
                response.raise_for_status()
                return response.text
        except httpx.HTTPError as error:
            raise LiveDataError(f"Official reservoir feed unavailable: {type(error).__name__}") from error

    def _request_rainfall(
        self, overrides: dict[str, str] | None = None
    ) -> list[dict[str, Any]]:
        params = {
            "where": "1=1",
            "outFields": "gauge,basin,rain_fall,CreationDate",
            "orderByFields": "CreationDate DESC",
            "resultRecordCount": "500",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "json",
        }
        params.update(overrides or {})
        try:
            with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                response = client.get(
                    RAINFALL_QUERY_URL,
                    params=params,
                    headers={"User-Agent": "AquaSentinel-Academic/1.0"},
                )
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise LiveDataError(f"Official rainfall feed unavailable: {type(error).__name__}") from error
        if payload.get("error"):
            raise LiveDataError("Official rainfall service returned an ArcGIS error.")
        return payload.get("features", [])

    def _reservoirs_by_zone(self, text: str) -> tuple[str | None, dict[str, dict[str, Any]]]:
        rows = list(csv.reader(io.StringIO(text)))
        header_index = next(
            (index for index, row in enumerate(rows)
             if len(row) > 1 and row[0].strip() == "NO" and row[1].strip() == "RESERVOIR"),
            None,
        )
        if header_index is None:
            raise LiveDataError("Official reservoir feed has an unexpected format.")
        header = [item.strip() for item in rows[header_index]]
        width = len(header)
        records: list[dict[str, str]] = []
        for row in rows[header_index + 1:]:
            row = row + [""] * max(0, width - len(row))
            if row and row[0].strip().isdigit() and row[1].strip():
                records.append(dict(zip(header, row)))

        grouped: dict[str, dict[str, Any]] = {}
        for zone, districts in ZONE_DISTRICTS.items():
            selected = [
                row for row in records
                if row.get("District", "").strip().casefold()
                in {district.casefold() for district in districts}
            ]
            effective = sum(
                value for row in selected
                if (value := _number(row.get("EFFECTIVE STORAGE (Acft)"))) is not None
            )
            usable_capacity = sum(
                max(0.0, (gross or 0.0) - (dead or 0.0))
                for row in selected
                if (gross := _number(row.get("GROSS CAPACITY (Acft)"))) is not None
                for dead in [_number(row.get("DEAD STORAGE (Acft)"))]
            )
            percentages = [
                value for row in selected
                if (value := _number(row.get("EFFECTIVE STORAGE %"))) is not None
            ]
            weighted = (100 * effective / usable_capacity) if usable_capacity else None
            grouped[zone] = {
                "reservoir_pct_full": round(weighted, 1) if weighted is not None else (
                    round(sum(percentages) / len(percentages), 1) if percentages else None
                ),
                "reservoir_count": len(selected),
                "spilling_reservoirs": sum(
                    1 for row in selected if row.get("spilling", "").strip().casefold() == "yes"
                ),
                "reservoir_districts": list(districts),
            }
        return _published_date(rows), grouped

    def _rainfall_by_zone(self, features: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        # The service contains repeated measurements. Its descending ordering means
        # the first item for each gauge is that gauge's newest observation.
        latest_gauges: list[dict[str, Any]] = []
        seen: set[str] = set()
        for feature in features:
            attributes = feature.get("attributes") or {}
            geometry = feature.get("geometry") or {}
            gauge = str(attributes.get("gauge") or "").strip()
            if (
                not gauge or gauge in seen
                or _number(attributes.get("rain_fall")) is None
                or geometry.get("x") is None or geometry.get("y") is None
            ):
                continue
            seen.add(gauge)
            latest_gauges.append(feature)
        if not latest_gauges:
            raise LiveDataError("Official rainfall feed returned no geolocated observations.")

        result: dict[str, dict[str, Any]] = {}
        for zone, (latitude, longitude) in ZONE_COORDINATES.items():
            nearest = min(
                latest_gauges,
                key=lambda item: _distance_km(
                    latitude, longitude,
                    float(item["geometry"]["y"]), float(item["geometry"]["x"]),
                ),
            )
            attributes = nearest["attributes"]
            observed = attributes.get("CreationDate")
            observed_at = None
            if isinstance(observed, (int, float)):
                observed_at = datetime.fromtimestamp(observed / 1000, timezone.utc).isoformat(
                    timespec="seconds"
                )
            result[zone] = {
                "rainfall_mm": _number(attributes.get("rain_fall")),
                "rainfall_gauge": attributes.get("gauge"),
                "rainfall_basin": attributes.get("basin"),
                "rainfall_observed_at": observed_at,
                "rainfall_gauge_distance_km": round(
                    _distance_km(
                        latitude, longitude,
                        float(nearest["geometry"]["y"]), float(nearest["geometry"]["x"]),
                    ),
                    1,
                ),
            }
        return result

    def latest_readings(self, zone: str | None = None) -> list[dict[str, Any]]:
        now = time.monotonic()
        if not self._cached_rows or now - self._cached_at >= self.cache_seconds:
            published_date, reservoir = self._reservoirs_by_zone(
                self._request_text(RESERVOIR_CSV_URL)
            )
            rainfall = self._rainfall_by_zone(self._request_rainfall())
            fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._cached_rows = [
                {
                    "sensor_id": f"SL-ID-{item[:3].upper()}-LIVE",
                    "zone": item,
                    "consumption_liters": None,
                    **reservoir[item],
                    **rainfall[item],
                    "reservoir_observed_date": published_date,
                    "source": self.name,
                    "source_status": "live_official_public_data",
                    "fetched_at": fetched_at,
                }
                for item in ZONE_DISTRICTS
            ]
            self._cached_at = now
        return [row.copy() for row in self._cached_rows if not zone or row["zone"] == zone]

    def daily_rainfall(
        self, start_date: date, end_date: date, zone: str | None = None
    ) -> list[dict[str, Any]]:
        """Return official station rainfall totals for each requested calendar day."""
        if end_date < start_date or (end_date - start_date).days > 31:
            raise LiveDataError("Live anomaly periods must contain between 1 and 32 days.")

        # Resolve each project zone to its nearest currently active official gauge.
        current = self._rainfall_by_zone(self._request_rainfall())
        chosen = {item: current[item] for item in current if not zone or item == zone}
        if not chosen:
            return []
        escaped = sorted({
            item["rainfall_gauge"].replace("'", "''") for item in chosen.values()
        })
        gauge_sql = ",".join(f"'{item}'" for item in escaped)
        exclusive_end = end_date + timedelta(days=1)
        where = (
            f"gauge IN ({gauge_sql}) AND "
            f"CreationDate >= DATE '{start_date.isoformat()} 00:00:00' AND "
            f"CreationDate < DATE '{exclusive_end.isoformat()} 00:00:00'"
        )
        features = self._request_rainfall({
            "where": where,
            "outFields": "gauge,basin,rain_fall,CreationDate",
            "orderByFields": "CreationDate ASC",
            "resultRecordCount": "2000",
            "returnGeometry": "false",
        })
        gauge_to_zones: dict[str, list[str]] = {}
        for zone_name, item in chosen.items():
            gauge_to_zones.setdefault(item["rainfall_gauge"], []).append(zone_name)
        totals: dict[tuple[str, str], dict[str, Any]] = {}
        colombo = ZoneInfo("Asia/Colombo")
        for feature in features:
            attributes = feature.get("attributes") or {}
            gauge = attributes.get("gauge")
            zone_names = gauge_to_zones.get(gauge, [])
            observed = attributes.get("CreationDate")
            rainfall = _number(attributes.get("rain_fall"))
            if not zone_names or not isinstance(observed, (int, float)) or rainfall is None:
                continue
            observed_at = datetime.fromtimestamp(observed / 1000, timezone.utc).astimezone(colombo)
            day = observed_at.date().isoformat()
            for zone_name in zone_names:
                key = (zone_name, day)
                item = totals.setdefault(key, {
                    "zone": zone_name,
                    "date": day,
                    "rainfall_mm": 0.0,
                    "observation_count": 0,
                    "rainfall_gauge": gauge,
                    "rainfall_basin": attributes.get("basin"),
                    "source": self.name,
                })
                item["rainfall_mm"] += rainfall
                item["observation_count"] += 1

        rows: list[dict[str, Any]] = []
        cursor = start_date
        while cursor <= end_date:
            day = cursor.isoformat()
            for zone_name, gauge in chosen.items():
                item = totals.get((zone_name, day))
                if item:
                    item["rainfall_mm"] = round(item["rainfall_mm"], 1)
                    item["data_status"] = "observed"
                    rows.append(item)
                else:
                    rows.append({
                        "zone": zone_name,
                        "date": day,
                        "rainfall_mm": None,
                        "observation_count": 0,
                        "rainfall_gauge": gauge["rainfall_gauge"],
                        "rainfall_basin": gauge["rainfall_basin"],
                        "source": self.name,
                        "data_status": "unavailable",
                    })
            cursor += timedelta(days=1)
        return rows

    def historical_rainfall(
        self, start_date: date, end_date: date, zone: str | None = None
    ) -> list[dict[str, Any]]:
        """Fetch daily ERA5-family reanalysis rainfall for Sri Lankan zone points."""
        if end_date < start_date or (end_date - start_date).days > 366 * 10:
            raise LiveDataError("Historical rainfall periods must be between 1 day and 10 years.")
        selected = {
            name: coordinates for name, coordinates in ZONE_COORDINATES.items()
            if not zone or name == zone
        }
        params = {
            "latitude": ",".join(str(value[0]) for value in selected.values()),
            "longitude": ",".join(str(value[1]) for value in selected.values()),
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": "precipitation_sum",
            "timezone": "Asia/Colombo",
        }
        try:
            with httpx.Client(timeout=max(30.0, self.timeout_seconds), follow_redirects=True) as client:
                response = client.get(
                    HISTORICAL_WEATHER_URL,
                    params=params,
                    headers={"User-Agent": "AquaSentinel-Academic/1.0"},
                )
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise LiveDataError(
                f"Historical rainfall reanalysis unavailable: {type(error).__name__}"
            ) from error
        if isinstance(payload, dict) and payload.get("error"):
            raise LiveDataError(str(payload.get("reason") or "Historical service error."))
        responses = payload if isinstance(payload, list) else [payload]
        if len(responses) != len(selected):
            raise LiveDataError("Historical rainfall service returned an incomplete zone response.")

        rows: list[dict[str, Any]] = []
        for (zone_name, coordinates), item in zip(selected.items(), responses):
            daily = item.get("daily") or {}
            times = daily.get("time") or []
            values = daily.get("precipitation_sum") or []
            for observed_date, value in zip(times, values):
                rows.append({
                    "zone": zone_name,
                    "date": observed_date,
                    "rainfall_mm": _number(value),
                    "data_status": "reanalysis" if value is not None else "unavailable",
                    "latitude": coordinates[0],
                    "longitude": coordinates[1],
                    "source": "open_meteo_historical_reanalysis",
                })
        return rows

    @staticmethod
    def metadata() -> dict[str, Any]:
        return {
            "publisher": "Irrigation Department, Sri Lanka",
            "reservoir_feed": RESERVOIR_CSV_URL,
            "rainfall_feed": RAINFALL_QUERY_URL,
            "historical_rainfall_feed": HISTORICAL_WEATHER_URL,
            "publisher_page": PUBLISHER_URL,
            "api_key_required": False,
        }
