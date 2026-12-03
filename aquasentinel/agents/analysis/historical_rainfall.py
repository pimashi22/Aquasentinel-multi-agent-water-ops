"""Historical rainfall anomaly-detection specialist."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from .subagent import AnalysisSubagentInfo


class HistoricalRainfallAnomalySubagent:
    """Find unusually wet days against zone-and-month robust baselines."""

    info = AnalysisSubagentInfo(
        name="analysis.historical_rainfall_anomaly",
        role="Detect unusually wet historical days using seasonal robust baselines.",
        capabilities=("historical_anomaly_scan",),
    )

    def scan(self, collected: dict[str, Any]) -> dict[str, Any]:
        if not collected.get("success"):
            return {
                "success": False,
                "agent": "analysis_agent",
                "task": "historical_anomaly_scan",
                "error_type": collected.get("error_type", "collector_error"),
                "error": collected.get("error", "Historical observations are unavailable."),
            }
        rows = [
            row for row in collected.get("observations", [])
            if row.get("rainfall_mm") is not None
        ]
        grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
        for row in rows:
            grouped[(row["zone"], int(row["date"][5:7]))].append(float(row["rainfall_mm"]))

        thresholds: dict[tuple[str, int], float] = {}
        baseline_rows: list[dict[str, Any]] = []
        for (zone, month), values in sorted(grouped.items()):
            centre = median(values)
            mad = median([abs(value - centre) for value in values])
            threshold = max(50.0, centre + max(20.0, 3 * 1.4826 * mad))
            thresholds[(zone, month)] = threshold
            baseline_rows.append({
                "zone": zone,
                "month": month,
                "median_rainfall_mm": round(centre, 1),
                "mad_mm": round(mad, 1),
                "anomaly_threshold_mm": round(threshold, 1),
                "sample_days": len(values),
            })

        anomalies: list[dict[str, Any]] = []
        annual: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            rainfall = float(row["rainfall_mm"])
            year = row["date"][:4]
            key = (row["zone"], year)
            summary = annual.setdefault(key, {
                "year": int(year), "zone": row["zone"], "evaluated_days": 0,
                "anomaly_days": 0, "total_rainfall_mm": 0.0,
                "maximum_daily_rainfall_mm": 0.0,
            })
            summary["evaluated_days"] += 1
            summary["total_rainfall_mm"] += rainfall
            summary["maximum_daily_rainfall_mm"] = max(
                summary["maximum_daily_rainfall_mm"], rainfall
            )
            threshold = thresholds[(row["zone"], int(row["date"][5:7]))]
            if rainfall >= threshold:
                summary["anomaly_days"] += 1
                anomalies.append({
                    "date": row["date"],
                    "year": int(year),
                    "zone": row["zone"],
                    "rainfall_mm": round(rainfall, 1),
                    "threshold_mm": round(threshold, 1),
                    "severity": (
                        "critical" if rainfall >= max(100.0, threshold * 1.5) else "high"
                    ),
                    "reason": (
                        f"Daily rainfall {rainfall:.1f} mm exceeded the seasonal robust "
                        f"threshold of {threshold:.1f} mm."
                    ),
                })
        annual_summary = []
        for item in sorted(annual.values(), key=lambda value: (value["year"], value["zone"])):
            item["total_rainfall_mm"] = round(item["total_rainfall_mm"], 1)
            item["maximum_daily_rainfall_mm"] = round(item["maximum_daily_rainfall_mm"], 1)
            annual_summary.append(item)
        anomalies.sort(key=lambda item: (item["date"], item["zone"]))
        return {
            "success": True,
            "agent": "analysis_agent",
            "task": "historical_anomaly_scan",
            "scope": "historical_rainfall_only",
            "start_date": collected.get("start_date"),
            "end_date": collected.get("end_date"),
            "zone": collected.get("zone"),
            "evaluated_zone_days": len(rows),
            "anomaly_count": len(anomalies),
            "anomalies": anomalies,
            "annual_summary": annual_summary,
            "monthly_baselines": baseline_rows,
            "method": (
                "Per-zone, calendar-month median + robust MAD threshold with a "
                "minimum threshold of 50 mm/day."
            ),
            "data_note": collected.get("data_kind"),
            "limitations": (
                "This scan covers rainfall reanalysis only. Five-year reservoir and "
                "consumption anomalies require their respective historical datasets."
            ),
            "sources": collected.get("sources", {}),
            "explanation": (
                f"Scanned {len(rows):,} historical Sri Lankan rainfall zone-day(s) and "
                f"found {len(anomalies)} unusually wet day(s)."
            ),
            "human_review_required": True,
        }

    def health_check(self) -> dict[str, Any]:
        return self.info.health(
            methods=["calendar-month median", "MAD", "minimum 50 mm/day threshold"],
            model_required=False,
        )
