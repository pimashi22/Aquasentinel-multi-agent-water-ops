"""In-process scheduler for unattended live anomaly scans."""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import threading
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


LOGGER = logging.getLogger(__name__)
DEFAULT_SCAN_TIMES = "06:00,14:00,22:00"
DEFAULT_TIMEZONE = "Asia/Colombo"


def _enabled(value: str | None) -> bool:
    return (value or "true").strip().casefold() not in {"0", "false", "no", "off"}


def _parse_times(value: str) -> tuple[time, ...]:
    parsed: set[time] = set()
    for raw in value.split(","):
        item = raw.strip()
        try:
            parsed.add(datetime.strptime(item, "%H:%M").time())
        except ValueError as error:
            raise ValueError(
                "AQUASENTINEL_AUTO_SCAN_TIMES must contain comma-separated HH:MM values."
            ) from error
    if not parsed:
        raise ValueError("At least one automatic anomaly scan time is required.")
    return tuple(sorted(parsed))


@dataclass(frozen=True)
class SchedulerSettings:
    enabled: bool
    timezone: ZoneInfo
    times: tuple[time, ...]

    @classmethod
    def from_environment(cls) -> "SchedulerSettings":
        timezone_name = os.getenv("AQUASENTINEL_AUTO_SCAN_TIMEZONE", DEFAULT_TIMEZONE)
        try:
            timezone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as error:
            raise ValueError(
                f"Unknown AQUASENTINEL_AUTO_SCAN_TIMEZONE: {timezone_name}"
            ) from error
        return cls(
            enabled=_enabled(os.getenv("AQUASENTINEL_AUTO_SCAN_ENABLED")),
            timezone=timezone,
            times=_parse_times(os.getenv("AQUASENTINEL_AUTO_SCAN_TIMES", DEFAULT_SCAN_TIMES)),
        )


class DailyAnomalyScheduler:
    """Run a synchronous anomaly workflow at configured local wall-clock times."""

    def __init__(
        self,
        callback: Callable[[datetime], dict[str, Any]],
        settings: SchedulerSettings,
        *,
        now: Callable[[], datetime] | None = None,
    ):
        self.callback = callback
        self.settings = settings
        self._now = now or (lambda: datetime.now(self.settings.timezone))
        self._task: asyncio.Task[None] | None = None
        self.next_run_at: datetime | None = None
        self.last_started_at: datetime | None = None
        self.last_finished_at: datetime | None = None
        self.last_success: bool | None = None
        self.last_error: str | None = None
        self.last_anomaly_count: int | None = None
        self.last_incident_count: int | None = None

    def next_run(self, after: datetime | None = None) -> datetime:
        current = (after or self._now()).astimezone(self.settings.timezone)
        for day_offset in (0, 1):
            day = current.date() + timedelta(days=day_offset)
            for scheduled_time in self.settings.times:
                candidate = datetime.combine(day, scheduled_time, self.settings.timezone)
                if candidate > current:
                    return candidate
        raise RuntimeError("Could not calculate the next automatic scan time.")

    async def start(self) -> None:
        if not self.settings.enabled or self._task is not None:
            return
        self._task = asyncio.create_task(
            self._run_forever(), name="aquasentinel-daily-anomaly-scheduler"
        )

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
        self.next_run_at = None

    async def run_once(self, scheduled_for: datetime | None = None) -> dict[str, Any] | None:
        started = scheduled_for or self._now()
        self.last_started_at = started
        self.last_error = None
        try:
            result = await self._call_without_blocking(started)
            analysis = result.get("analysis", {})
            self.last_success = bool(result.get("success"))
            self.last_anomaly_count = int(analysis.get("anomaly_count", 0))
            self.last_incident_count = len(result.get("generated_alerts", []))
            if not self.last_success:
                self.last_error = str(
                    analysis.get("error") or "The scheduled anomaly scan failed."
                )
            return result
        except Exception as error:  # keep future scheduled runs alive
            self.last_success = False
            self.last_error = f"{type(error).__name__}: {error}"
            LOGGER.exception("Automatic AquaSentinel anomaly scan failed")
            return None
        finally:
            self.last_finished_at = self._now()

    async def _call_without_blocking(self, scheduled_for: datetime) -> dict[str, Any]:
        """Run blocking feed requests without holding up FastAPI's event loop."""
        outcome: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

        def invoke() -> None:
            try:
                result = self.callback(scheduled_for)
            except Exception as error:
                outcome.put((False, error))
            else:
                outcome.put((True, result))

        worker = threading.Thread(
            target=invoke,
            name="aquasentinel-anomaly-scan",
            daemon=True,
        )
        worker.start()
        while worker.is_alive():
            await asyncio.sleep(0.05)
        succeeded, value = outcome.get_nowait()
        if not succeeded:
            raise value
        return value

    async def _run_forever(self) -> None:
        while True:
            scheduled_for = self.next_run()
            self.next_run_at = scheduled_for
            delay = max(0.0, (scheduled_for - self._now()).total_seconds())
            await asyncio.sleep(delay)
            await self.run_once(scheduled_for)

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.settings.enabled,
            "running": self._task is not None and not self._task.done(),
            "timezone": str(self.settings.timezone),
            "times": [item.strftime("%H:%M") for item in self.settings.times],
            "next_run_at": self.next_run_at.isoformat() if self.next_run_at else None,
            "last_started_at": (
                self.last_started_at.isoformat() if self.last_started_at else None
            ),
            "last_finished_at": (
                self.last_finished_at.isoformat() if self.last_finished_at else None
            ),
            "last_success": self.last_success,
            "last_error": self.last_error,
            "last_anomaly_count": self.last_anomaly_count,
            "last_incident_count": self.last_incident_count,
        }
