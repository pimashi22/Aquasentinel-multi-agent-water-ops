# Collector Agent

Reads public live reservoir and hydrometric rainfall feeds from the Sri Lanka
Irrigation Department and exposes strictly validated live sensor ingest.

No external data API key is required. Real household/zone consumption is shown only
after a meter posts it through the ingest endpoint; the agent never substitutes a
synthetic value in live mode. The bundled CSVs remain available in explicit
`AQUASENTINEL_DATA_MODE=historical` mode for repeatable offline tests and ML training.
Input/output messages are JSON-compatible dictionaries.

## Internal subagents

The Collector remains the single public agent and delegates bounded work to:

- `collector_feed_retrieval_subagent`: bundled CSV, official live feed, and
  historical reanalysis retrieval.
- `collector_sensor_validation_subagent`: zone, period, sensor ID, metric, unit,
  timestamp, and safe-range validation.
- `collector_data_quality_subagent`: feed merging, missing-value reporting,
  trusted meter overlays, deduplication through memory, and aggregation.

Collector responses expose `subagents_used`, `subagent_flow`, and `data_quality`
where relevant. `health_check()` reports each subagent's readiness and capabilities.
