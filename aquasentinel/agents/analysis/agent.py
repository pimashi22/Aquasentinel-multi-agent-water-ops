"""Coordinator for the Analysis Agent's internal specialist subagents."""

from __future__ import annotations

from typing import Any

from .explainability import ExplainabilityMetadataSubagent
from .historical_rainfall import HistoricalRainfallAnomalySubagent
from .live_anomaly import LiveOperationalAnomalySubagent
from .model_inference import SavedModelInferenceSubagent
from .subagent import AnalysisSubagentInfo


class AnalysisAgentAdapter:
    """Preserve the public Analysis Agent API while delegating bounded tasks."""

    name = "analysis_agent"

    def __init__(self) -> None:
        self._model = SavedModelInferenceSubagent()
        self._live = LiveOperationalAnomalySubagent()
        self._historical = HistoricalRainfallAnomalySubagent()
        self._explainability = ExplainabilityMetadataSubagent()

    def _health(self, *, load_model: bool = False) -> dict[str, dict[str, Any]]:
        return {
            self._model.info.name: self._model.health_check(load_model=load_model),
            self._live.info.name: self._live.health_check(),
            self._historical.info.name: self._historical.health_check(),
            self._explainability.info.name: self._explainability.health_check(),
        }

    def _finish(
        self,
        result: dict[str, Any],
        used: AnalysisSubagentInfo,
        *,
        load_model_health: bool = False,
    ) -> dict[str, Any]:
        return self._explainability.enrich(
            result,
            used=[used],
            health=self._health(load_model=load_model_health),
        )

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        result = self._model.handle(request)
        return self._finish(result, self._model.info, load_model_health=True)

    def scan_live_period(self, collected: dict[str, Any]) -> dict[str, Any]:
        """Detect operational anomalies in genuine daily observations."""
        return self._finish(self._live.scan(collected), self._live.info)

    def scan_historical_rainfall(self, collected: dict[str, Any]) -> dict[str, Any]:
        """Find unusually wet days using zone-and-month robust baselines."""
        return self._finish(self._historical.scan(collected), self._historical.info)

    def health_check(self, *, load_model: bool = True) -> dict[str, Any]:
        if load_model:
            return self.handle({"task": "health_check"})
        return {
            "status": "ready",
            "agent": self.name,
            "model_status": "lazy_not_checked",
            "subagents": self._health(load_model=False),
        }
