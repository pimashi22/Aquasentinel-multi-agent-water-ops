"""Create a small, reproducible system evaluation report for the assignment."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aquasentinel import AquaSentinelSystem  # noqa: E402
from aquasentinel.nlp import classify_intent, extract_entities  # noqa: E402
from aquasentinel.security import ValidationError, clean_thread_id, clean_zone  # noqa: E402


ROUTING_CASES = [
    ("show the latest reservoir level in West", "collector"),
    ("forecast Central for 2024-01-01", "analysis"),
    ("check anomaly in Central on 2023-10-23", "analysis"),
    ("complaint: burst pipe near sensor S7 in East", "alert"),
    ("weekly report for North", "summarizer"),
    ("show system health and capabilities", "system"),
]

ENTITY_CASES = [
    ("Sensor S7 failed in East on 2023-11-02", {"sensor_id": "S7", "zone": "East",
                                                  "date": "2023-11-02"}),
    ("weekly usage for South", {"zone": "South", "period_days": 7}),
    ("meter WM-NOR-001 in North", {"sensor_id": "WM-NOR-001", "zone": "North"}),
]


def main() -> None:
    # A fixed fallback evaluation remains repeatable and costs no API tokens. LLM-enabled
    # performance should be measured separately for the final report.
    os.environ.pop("GROQ_API_KEY", None)
    with tempfile.TemporaryDirectory() as directory:
        system = AquaSentinelSystem(Path(directory) / "evaluation.sqlite3")
        route_rows = []
        for query, expected in ROUTING_CASES:
            result = system.invoke(query, thread_id="evaluation")
            route_rows.append({"query": query, "expected": expected,
                               "actual": result["routed_to"],
                               "correct": result["routed_to"] == expected,
                               "request_success": result["success"]})

        entity_rows = []
        for query, expected in ENTITY_CASES:
            actual = extract_entities(query)
            correct = all(actual.get(key) == value for key, value in expected.items())
            entity_rows.append({"query": query, "expected": expected, "actual": actual,
                                "correct": correct})

        security_rows = []
        for name, check in (
            ("invalid thread rejected", lambda: clean_thread_id("bad/thread")),
            ("unknown zone rejected", lambda: clean_zone("Atlantis", required=True)),
        ):
            try:
                check()
                passed = False
            except ValidationError:
                passed = True
            security_rows.append({"check": name, "passed": passed})

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": "deterministic fallback (LLM deliberately disabled for repeatability)",
            "routing": {
                "correct": sum(row["correct"] for row in route_rows),
                "total": len(route_rows),
                "accuracy": round(sum(row["correct"] for row in route_rows) / len(route_rows), 3),
                "cases": route_rows,
            },
            "entity_extraction": {
                "correct": sum(row["correct"] for row in entity_rows),
                "total": len(entity_rows),
                "exact_match": round(sum(row["correct"] for row in entity_rows) / len(entity_rows), 3),
                "cases": entity_rows,
            },
            "security_validation": {
                "passed": sum(row["passed"] for row in security_rows),
                "total": len(security_rows),
                "checks": security_rows,
            },
            "notes": [
                "This is a small engineering smoke evaluation, not a production benchmark.",
                "The anomaly case uses a known injected burst-pipe event.",
                "Run a separately labelled evaluation with the configured LLM before the final report.",
            ],
        }
    output = ROOT / "reports" / "aquasentinel_evaluation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "routing": report["routing"]["accuracy"],
                      "entities": report["entity_extraction"]["exact_match"]}, indent=2))


if __name__ == "__main__":
    main()
