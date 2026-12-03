# Router Agent

Orchestrates the other agents with LangGraph, maintains thread-scoped working memory,
returns an observable decision trace, and exposes structured dispatch through the
REST/JSON API.

Internal subagents:

- `IntentClassifierSubagent`: deterministic request classification.
- `EntityExtractorSubagent`: zones, dates, periods, and sensor IDs.
- `LLMRouteAdvisorSubagent`: optional Groq semantic routing through LangChain.
- `MemoryContextSubagent`: thread-scoped conversation recall.
