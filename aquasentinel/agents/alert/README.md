# Alert Agent

Classifies complaint urgency, converts detected model anomalies into incidents, stores
evidence in SQLite, and requires human review before field action.

Internal subagents:

- `AlertClassificationSubagent`: auditable category, severity, and escalation policy.
- `IncidentLifecycleSubagent`: incident persistence, duplicate prevention, and queue access.
