"""Explainability and execution-metadata specialist."""

from __future__ import annotations

from typing import Any, Iterable

from .subagent import AnalysisSubagentInfo


class ExplainabilityMetadataSubagent:
    """Describe why a result was produced and which internal specialists ran."""

    info = AnalysisSubagentInfo(
        name="analysis.explainability_metadata",
        role="Attach auditable method, execution, and subagent-health metadata.",
        capabilities=("explain_result", "subagent_trace", "health_metadata"),
    )

    def enrich(
        self,
        result: dict[str, Any],
        *,
        used: Iterable[AnalysisSubagentInfo],
        health: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        enriched = dict(result)
        execution = [
            {
                "name": specialist.name,
                "role": specialist.role,
                "status": "completed" if result.get("success") else "failed",
            }
            for specialist in used
        ]
        execution.append({
            "name": self.info.name,
            "role": self.info.role,
            "status": "completed",
        })
        enriched["analysis_subagents"] = {
            "used": [item["name"] for item in execution],
            "execution": execution,
            "health": health,
        }
        enriched["subagents_used"] = [item["name"] for item in execution]
        enriched["explainability_metadata"] = {
            "explanation_provided": bool(
                result.get("explanation")
                or result.get("xai_reason")
                or result.get("method")
            ),
            "human_review_required": bool(result.get("human_review_required", False)),
            "model_used": any(item.name.endswith(".saved_model_inference") for item in used),
            "methods": self._methods(result),
        }
        return enriched

    def _methods(self, result: dict[str, Any]) -> list[str]:
        methods: list[str] = []
        xai = result.get("xai") or result.get("forecast_xai")
        if isinstance(xai, dict) and xai.get("method"):
            methods.append(str(xai["method"]))
        method = result.get("method")
        if isinstance(method, str):
            methods.append(method)
        elif isinstance(method, dict):
            methods.extend(f"{key}: {value}" for key, value in method.items())
        if result.get("explanation"):
            methods.append("plain-language reason")
        return methods

    def health_check(self) -> dict[str, Any]:
        return self.info.health(methods=["SHAP metadata", "rule reasons", "execution trace"])
