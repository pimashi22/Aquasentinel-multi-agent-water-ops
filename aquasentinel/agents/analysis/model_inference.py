"""Saved-model inference specialist used by the main Analysis Agent."""

from __future__ import annotations

import os
from typing import Any

from ...config import RUNTIME_DIR
from .subagent import AnalysisSubagentInfo


class SavedModelInferenceSubagent:
    """Lazy gateway to the trained demand model and its anomaly detectors."""

    info = AnalysisSubagentInfo(
        name="analysis.saved_model_inference",
        role="Forecast demand and detect anomalies in the model's training domain.",
        capabilities=("forecast", "detect_anomaly", "forecast_batch", "health_check"),
    )

    def __init__(self) -> None:
        self._agent = None
        self._load_error: str | None = None

    def _load(self):
        if self._agent is None and self._load_error is None:
            try:
                matplotlib_dir = RUNTIME_DIR / "matplotlib"
                matplotlib_dir.mkdir(parents=True, exist_ok=True)
                os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_dir))
                from ml_engine import AnalysisAgent

                self._agent = AnalysisAgent(verbose=False)
            except Exception as error:  # returned safely; no stack trace to clients
                self._load_error = f"{type(error).__name__}: {error}"
        return self._agent

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        agent = self._load()
        if agent is None:
            return {
                "success": False,
                "agent": "analysis_agent",
                "task": request.get("task"),
                "error_type": "model_unavailable",
                "error": f"The trained model could not be loaded: {self._load_error}",
            }
        return agent.handle(request)

    def health_check(self, *, load_model: bool = False) -> dict[str, Any]:
        if load_model:
            agent = self._load()
            if agent is not None:
                model_health = agent.health_check()
                return self.info.health(
                    model_version=model_health.get("model_version"),
                    history_end=model_health.get("history_end"),
                )
        if self._load_error is not None:
            return self.info.health("unavailable", error=self._load_error)
        if self._agent is not None:
            return self.info.health(
                model_version=getattr(self._agent, "VERSION", None),
                history_end=str(self._agent.last_date.date()),
            )
        return self.info.health(
            "lazy_not_loaded",
            note="The model loads on the first saved-model request.",
        )
