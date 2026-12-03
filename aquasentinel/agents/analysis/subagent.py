"""Shared contracts for the Analysis Agent's internal specialists."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AnalysisSubagentInfo:
    """Stable, JSON-safe identity exposed through analysis result metadata."""

    name: str
    role: str
    capabilities: tuple[str, ...]

    def health(self, status: str = "ready", **details: Any) -> dict[str, Any]:
        return {
            "status": status,
            "role": self.role,
            "capabilities": list(self.capabilities),
            **details,
        }

