# AquaSentinel AI Architecture

This document describes the current implementation, component boundaries, evaluation
snapshot, and deployment considerations.

## Five-agent flow

```text
Citizen / utility dashboard / IoT gateway
                    |
              REST/JSON API
                    |
            Router Agent (LangGraph)
       intent classification + entity extraction
          /          |          |          \
 Collector      Analysis      Alert      Summarizer
 live feeds     model/rules   incidents   reports + IR
      \             |            /          /
       \------------+-----------+----------/
               SQLite memory
```

The Router uses a LangGraph state machine and calls agents through typed Python/JSON
messages. The same operations are exposed over HTTP at `/v1/agents/dispatch`, making
the communication protocol observable during technical review and available to MCP
clients.
Both the Streamlit interface and the React/Vite interface consume this same backend;
the React frontend never runs model or agent logic in the browser.

## Agent ownership

| Agent folder | Responsibility | Main evidence |
|---|---|---|
| `aquasentinel/agents/collector/` | Historical/mock IoT feed, live reading validation | CSV readings and validated ingest records |
| `aquasentinel/agents/analysis/` | Adapter to the saved forecast/anomaly implementation | `ml_engine/model.pkl`, SHAP explanations |
| `aquasentinel/agents/alert/` | Complaint urgency and incident creation | Persistent, human-reviewable incident rows |
| `aquasentinel/agents/summarizer/` | Daily/weekly grounded reports | Usage statistics, incident memory, retrieved sources |
| `aquasentinel/agents/router/` | Intent routing and multi-agent coordination | LangGraph trace returned with every request |

Shared security, memory, NLP, LLM, and retrieval utilities stay in `aquasentinel/`
because all five agents use them.

## Main agents and supervised subagents

The five main agents remain the externally addressable architecture. Each main agent
now supervises small, single-purpose subagents; subagents cannot independently bypass
their parent or the Router. Every response includes `subagents_used`, and health output
exposes each specialist's status and capabilities.

| Main agent | Internal subagents |
|---|---|
| Router | Intent Classifier, Entity Extractor, LLM Route Advisor, Memory Context |
| Collector | Feed Retrieval, Sensor Validation, Data Quality |
| Analysis | Saved-Model Inference, Live Operational Anomaly, Historical Rainfall Anomaly, Explainability Metadata |
| Alert | Classification, Incident Lifecycle |
| Summarizer | Evidence Grounding, Operations Report |

Example execution:

```text
Router
  -> Intent Classifier + Entity Extractor (+ optional LLM Route Advisor)
  -> Collector
       -> Sensor Validation -> Feed Retrieval -> Data Quality
  -> Analysis
       -> Historical Rainfall Anomaly -> Explainability Metadata
```

## Capabilities and implementation

- **LLM:** `LLMService` uses a Groq-hosted model through LangChain for structured
  routing and grounded report wording. With no key the system remains testable in a
  labelled deterministic fallback mode. Configure a key to enable the LLM path.
- **NLP:** transparent intent classification plus NER for zones, sensor/meter IDs,
  dates, and reporting periods. The LLM can enrich these structured fields.
- **IR:** a local lexical retriever indexes the README, dataset metadata, preprocessing
  evidence, evaluation reports, and stored incident records. Every result includes a
  source identifier.
- **Security:** Pydantic request schemas, strict allowlists/ranges, request-size limits,
  API-key authentication for staff endpoints, a narrow public complaint endpoint,
  parameterized SQL, and contact-data redaction before memory/LLM use. TLS must be
  terminated by the deployment proxy; never expose development Uvicorn directly.
- **Communication protocol:** REST/JSON externally and typed LangGraph state internally.
- **Memory:** LangGraph uses in-process checkpoints for workflow state; SQLite provides
  durable conversation, incident, and sensor records across application restarts.
- **Responsible AI:** model explanations are retained, generated incidents require
  human verification, sources are returned, the LLM is instructed not to invent facts,
  household identifiers are not used for profiling, and per-zone error evidence is
  available in `reports/forecast_evaluation.json`.

## Evaluation snapshot

These saved metrics come from the synthetic-data reports, not a live utility
evaluation. See `reports/forecast_evaluation.json`,
`reports/anomaly_evaluation.json`, and `reports/aquasentinel_evaluation.json`.

| Forecast metric | Normal test days | All test days |
|---|---:|---:|
| MAE (litres) | 543.0 | 889.6 |
| RMSE (litres) | 745.2 | 2,417.0 |
| R² | 0.925 | 0.564 |
| MAPE (%) | 5.3 | 7.7 |

| Anomaly detector | Precision | Recall | F1 | False-alarm rate |
|---|---:|---:|---:|---:|
| Spike (z-score) | 1.000 | 0.417 | 0.588 | 0.0000 |
| Drift (trailing median) | 0.643 | 0.375 | 0.474 | 0.0147 |
| Forecast residual | 0.632 | 0.500 | 0.558 | 0.0205 |
| Combined (any detector) | 0.645 | 0.833 | 0.727 | 0.0323 |
| High confidence (2+ agree) | 0.909 | 0.417 | 0.571 | 0.0029 |

The deterministic system smoke evaluation reports routing accuracy `1.0` over 6
cases, entity exact match `1.0` over 3 cases, and 2/2 security validation checks.
It is a small engineering check, not a production benchmark.

## Important limitations

- Live reservoir and rainfall readings are fetched from public Sri Lanka Irrigation
  Department feeds without an API key. Consumption is populated only by authenticated
  sensor ingest. The forecasting model and anomaly benchmark use synthetic data for
  five zones across 2023 (seed 42), not real utility consumption data. Live anomaly
  rules have not been evaluated against ground truth.
- AquaSentinel is a decision-support demo, not validated for operational use. Alerts
  require human verification.
- The trained model is validated only up to a 14-day horizon and should normally be
  used one day ahead.
- Anomaly alerts are decision support, not automatic proof of a leak or contamination.
- The local IR corpus contains an authoritative-source index and high-level guidance,
  not the full text of the paid Sri Lankan standard. A production system must license
  and version the applicable national standards before claiming compliance checking.
- API-key authentication is suitable for a local demonstration. Production deployments need
  an identity provider, roles, audit retention policy, rate limiting, TLS, secret
  management, monitoring, backups, and tenant isolation.

## Commercialization concept

Target municipal water boards and private utility operators. A simple SaaS proposal is:

- Pilot: LKR 75,000/month for up to 50 sensors and 5 zones.
- Operations: LKR 225,000/month for up to 500 sensors, alerts, reports, and API access.
- Enterprise: negotiated pricing for multiple utilities, SSO, support, and data residency.
- Citizen reporting app: free, funded by the utility subscription.

These are proposal prices for validating willingness to pay, not market research results.
Deployment can use a managed API/container, PostgreSQL instead of SQLite, encrypted
object storage for documents, and a per-utility isolated tenant.
