# Summarizer Agent

Combines period usage statistics, open incidents, retrieved project evidence, and the
configured LangChain LLM to create grounded daily/weekly reports.

Internal subagents:

- `EvidenceGroundingSubagent`: collects usage, live readings, incidents, and IR sources.
- `OperationsReportSubagent`: composes reports strictly from the supplied evidence bundle.
