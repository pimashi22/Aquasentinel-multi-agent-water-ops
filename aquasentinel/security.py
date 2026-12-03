"""Validation, sanitisation and privacy helpers used at every entry point."""

from __future__ import annotations

import re

from .config import KNOWN_ZONES, MAX_QUERY_CHARS, MAX_SENSOR_ID_CHARS, MAX_THREAD_CHARS


SAFE_THREAD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
SAFE_SENSOR = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)")


class ValidationError(ValueError):
    """Safe error that can be returned to an API caller."""


def clean_text(value: object, *, field: str = "message", limit: int = MAX_QUERY_CHARS) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be text.")
    value = CONTROL_CHARS.sub(" ", value).strip()
    if not value:
        raise ValidationError(f"{field} cannot be empty.")
    if len(value) > limit:
        raise ValidationError(f"{field} is longer than the {limit}-character limit.")
    return value


def clean_thread_id(value: object) -> str:
    value = clean_text(value, field="thread_id", limit=MAX_THREAD_CHARS)
    if not SAFE_THREAD.fullmatch(value):
        raise ValidationError("thread_id may contain only letters, numbers, '.', '_' and '-'.")
    return value


def clean_zone(value: object | None, *, required: bool = False) -> str | None:
    if value is None or value == "":
        if required:
            raise ValidationError("zone is required.")
        return None
    text = clean_text(value, field="zone", limit=32)
    canonical = {zone.casefold(): zone for zone in KNOWN_ZONES}
    if text.casefold() not in canonical:
        raise ValidationError(f"Unknown zone '{text}'. Known zones: {', '.join(KNOWN_ZONES)}.")
    return canonical[text.casefold()]


def clean_sensor_id(value: object | None) -> str | None:
    if value is None or value == "":
        return None
    text = clean_text(value, field="sensor_id", limit=MAX_SENSOR_ID_CHARS)
    if not SAFE_SENSOR.fullmatch(text):
        raise ValidationError("sensor_id contains unsupported characters.")
    return text


def redact_personal_data(text: str) -> str:
    """Keep operational context while avoiding obvious contact-data retention."""
    without_email = EMAIL.sub("[email redacted]", text)

    def redact_phone(match: re.Match[str]) -> str:
        # ISO dates contain eight digits and used to be false positives. Practical
        # Sri Lankan phone numbers contain at least nine digits.
        return "[phone redacted]" if sum(char.isdigit() for char in match.group(0)) >= 9 \
            else match.group(0)

    return PHONE.sub(redact_phone, without_email)
