# Analysis Agent

The public `AnalysisAgentAdapter` coordinates four bounded internal subagents while
keeping the Router-facing API stable:

- `SavedModelInferenceSubagent` lazily loads `ml_engine/model.pkl` for forecasts and
  training-domain consumption anomaly detection.
- `LiveOperationalAnomalySubagent` applies disclosed operational rules to genuine
  daily rainfall, reservoir, and meter observations.
- `HistoricalRainfallAnomalySubagent` uses zone-and-month median/MAD baselines for
  historical rainfall reanalysis.
- `ExplainabilityMetadataSubagent` attaches method, execution trace, and health
  metadata to every Analysis Agent result.

The original modelling folder remains intact so its experiments are reproducible.
