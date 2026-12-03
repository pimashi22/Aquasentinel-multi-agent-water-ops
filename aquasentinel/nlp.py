"""Transparent intent classification and entity extraction for the Router."""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from .config import KNOWN_ZONES


DATE_PATTERN = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
SENSOR_PATTERN = re.compile(r"\b(?:sensor|meter)\s*(?:id\s*)?[:#-]?\s*([A-Za-z0-9_.:-]+)", re.I)


def extract_entities(text: str) -> dict[str, Any]:
    lowered = text.casefold()
    zone = next((item for item in KNOWN_ZONES if re.search(rf"\b{item.casefold()}\b", lowered)), None)
    date_match = DATE_PATTERN.search(text)
    requested_date = date_match.group(1) if date_match else None
    if not requested_date and "today" in lowered:
        requested_date = date.today().isoformat()
    elif not requested_date and "tomorrow" in lowered:
        requested_date = (date.today() + timedelta(days=1)).isoformat()
    sensor_match = SENSOR_PATTERN.search(text)
    period_days = 7 if any(word in lowered for word in ("week", "weekly")) else 1
    if any(word in lowered for word in ("month", "monthly")):
        period_days = 30
    start_date = None
    end_date = None
    period_years = None
    last_years = re.search(r"\blast\s+(\d{1,2})\s+(?:years?|yrs?)\b", lowered)
    if last_years:
        period_years = max(1, min(int(last_years.group(1)), 10))
        archive_end = date.today() - timedelta(days=5)
        try:
            archive_start = archive_end.replace(year=archive_end.year - period_years)
        except ValueError:  # February 29 crossing into a non-leap year
            archive_start = archive_end.replace(
                year=archive_end.year - period_years, day=28
            )
        start_date = (archive_start + timedelta(days=1)).isoformat()
        end_date = archive_end.isoformat()
    first_days = re.search(r"\bfirst\s+(\d{1,2})\s+days?\b", lowered)
    if "this month" in lowered or "current month" in lowered:
        today = date.today()
        start = today.replace(day=1)
        final_day = int(first_days.group(1)) if first_days else today.day
        final_day = max(1, min(final_day, today.day))
        end = today.replace(day=final_day)
        start_date, end_date = start.isoformat(), end.isoformat()
        period_days = final_day
    return {
        "zone": zone,
        "date": requested_date,
        "sensor_id": sensor_match.group(1) if sensor_match else None,
        "period_days": period_days,
        "start_date": start_date,
        "end_date": end_date,
        "period_years": period_years,
    }


def classify_intent(text: str) -> tuple[str, str]:
    """Return (route, intent). Rules are inspectable and deterministic for safety."""
    q = text.casefold()
    if any(phrase in q for phrase in ("what did i", "previous question", "conversation history",
                                       "do you remember", "memory")):
        return "memory", "recall"
    if any(word in q for word in ("anomaly", "anomalies", "abnormal", "unusual")) and re.search(
        r"\blast\s+\d{1,2}\s+(?:years?|yrs?)\b", q
    ):
        return "analysis", "historical_anomaly_scan"
    if any(word in q for word in ("anomaly", "anomalies", "abnormal", "unusual")) and any(
        phrase in q for phrase in ("this month", "current month", "first ", "daily", "today")
    ):
        return "analysis", "daily_anomaly_scan"
    # Incident language has priority over the verb "report". A citizen saying
    # "report a leak" is filing a complaint, not asking for an operations report.
    if any(word in q for word in ("complaint", "contamination", "dirty water", "no water",
                                   "broken pipe", "pipe burst", "emergency")):
        return "alert", "complaint"
    if "leak" in q and not any(word in q for word in ("detect", "anomaly", "check", "prediction")):
        return "alert", "complaint"
    if any(word in q for word in ("summary", "summarize", "summarise", "report", "weekly", "daily")):
        return "summarizer", "report"
    if any(word in q for word in ("anomaly", "abnormal", "unusual", "detect")):
        return "analysis", "detect_anomaly"
    if any(word in q for word in ("forecast", "predict", "demand", "shortage", "drought", "spike")):
        return "analysis", "forecast"
    if any(word in q for word in ("sensor", "rain", "reservoir", "flow", "reading", "level", "meter")):
        return "collector", "latest_readings"
    if any(word in q for word in ("health", "status", "ready", "capabilities")):
        return "system", "health_check"
    return "summarizer", "answer"
