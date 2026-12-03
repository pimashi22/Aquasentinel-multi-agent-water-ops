"""Live operational anomaly-detection specialist."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from .subagent import AnalysisSubagentInfo


class LiveOperationalAnomalySubagent:
    """Apply transparent robust rules to genuine daily observations."""

    info = AnalysisSubagentInfo(
        name="analysis.live_operational_anomaly",
        role="Detect rainfall, reservoir, and meter anomalies in live observations.",
        capabilities=("daily_anomaly_scan",),
    )

    def scan(self, collected: dict[str, Any]) -> dict[str, Any]:
        if not collected.get("success"):
            return {
                "success": False,
                "agent": "analysis_agent",
                "task": "daily_anomaly_scan",
                "error_type": collected.get("error_type", "collector_error"),
                "error": collected.get("error", "Live observations are unavailable."),
            }
        rows = collected.get("observations", [])
        severity_rank = {"none": 0, "medium": 1, "high": 2, "critical": 3}

        def raise_severity(current: str, candidate: str) -> str:
            return candidate if severity_rank[candidate] > severity_rank[current] else current

        rain_by_zone: dict[str, list[float]] = defaultdict(list)
        use_by_zone: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            if row.get("rainfall_mm") is not None:
                rain_by_zone[row["zone"]].append(float(row["rainfall_mm"]))
            if row.get("consumption_liters") is not None:
                use_by_zone[row["zone"]].append(float(row["consumption_liters"]))

        results: list[dict[str, Any]] = []
        for row in rows:
            reasons: list[str] = []
            severity = "none"
            rainfall = row.get("rainfall_mm")
            rain_values = rain_by_zone[row["zone"]]
            rain_baseline = median(rain_values) if rain_values else None
            rain_mad = (
                median([abs(value - rain_baseline) for value in rain_values])
                if rain_baseline is not None else None
            )
            relative_rain_threshold = (
                rain_baseline + max(20.0, 3 * 1.4826 * rain_mad)
                if rain_baseline is not None and rain_mad is not None and len(rain_values) >= 5
                else 50.0
            )
            rain_threshold = max(50.0, relative_rain_threshold)
            if rainfall is not None and float(rainfall) >= rain_threshold:
                reasons.append(
                    f"daily rainfall {float(rainfall):.1f} mm exceeded the disclosed "
                    f"{rain_threshold:.1f} mm threshold"
                )
                severity = raise_severity(severity, "high")

            reservoir = row.get("reservoir_pct_full")
            if reservoir is not None and float(reservoir) < 20:
                reasons.append(f"reservoir storage was below 20% ({float(reservoir):.1f}%)")
                severity = raise_severity(
                    severity, "critical" if float(reservoir) < 10 else "high"
                )

            consumption = row.get("consumption_liters")
            use_values = use_by_zone[row["zone"]]
            consumption_baseline = median(use_values) if len(use_values) >= 5 else None
            if consumption is not None and consumption_baseline and consumption_baseline > 0:
                deviation = abs(float(consumption) - consumption_baseline) / consumption_baseline
                if deviation >= 0.5:
                    reasons.append(
                        f"metered consumption deviated {deviation * 100:.0f}% from the "
                        "period median"
                    )
                    severity = raise_severity(
                        severity, "high" if deviation >= 1 else "medium"
                    )

            results.append({
                "date": row["date"],
                "zone": row["zone"],
                "evaluated": row.get("data_status") in {
                    "observed", "cached_official_observation"
                },
                "data_status": row.get("data_status"),
                "rainfall_mm": rainfall,
                "reservoir_pct_full": reservoir,
                "consumption_liters": consumption,
                "is_anomaly": bool(reasons),
                "severity": severity,
                "reasons": reasons,
                "rainfall_threshold_mm": round(rain_threshold, 1),
                "rainfall_gauge": row.get("rainfall_gauge"),
            })

        anomalies = [row for row in results if row["is_anomaly"]]
        unavailable = sum(1 for row in results if not row["evaluated"])
        return {
            "success": True,
            "agent": "analysis_agent",
            "task": "daily_anomaly_scan",
            "start_date": collected.get("start_date"),
            "end_date": collected.get("end_date"),
            "zone": collected.get("zone"),
            "daily_results": results,
            "anomalies": anomalies,
            "anomaly_count": len(anomalies),
            "unavailable_zone_days": unavailable,
            "method": {
                "rainfall": "period median + robust MAD guard, never below 50 mm/day",
                "reservoir": "below 20% storage; critical below 10%",
                "consumption": "50% deviation from period median when >=5 real meter days exist",
                "model_note": (
                    "Transparent live-data rules are used because model.pkl was not trained "
                    "on current Sri Lankan operational observations."
                ),
            },
            "sources": collected.get("sources", {}),
            "explanation": (
                f"Scanned {len(results)} zone-day(s) and found {len(anomalies)} "
                f"daily anomaly/anomalies. {unavailable} zone-day(s) lacked observations "
                "and were not silently treated as normal."
            ),
            "human_review_required": True,
        }

    def health_check(self) -> dict[str, Any]:
        return self.info.health(
            methods=["median", "MAD", "operational thresholds"],
            model_required=False,
        )
