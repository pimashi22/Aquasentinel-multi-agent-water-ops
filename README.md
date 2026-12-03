# AquaSentinel AI: Multi-Agent Water Operations System

A decision-support demo that coordinates specialized agents to inspect water data, forecast demand, triage anomalies, and create reviewable incidents.

## Key Features

- Five-agent LangGraph workflow with visible agent and subagent traces.
- Live Sri Lankan rainfall and reservoir feeds, plus validated real-meter ingest.
- Synthetic-data demand forecasting and multi-detector anomaly analysis.
- Human-reviewable, deduplicated incidents and operational summaries.
- FastAPI REST/JSON API, CLI, and Model Context Protocol (MCP) interface.
- React operations dashboard and full-system Streamlit dashboard.
- SHAP forecast explanations, local evidence retrieval, and SQLite memory.

**Tech stack:** Python, FastAPI, LangGraph, scikit-learn, SHAP, React/Vite, Streamlit, SQLite.

## Quick Start

Python 3.10+ and Node.js are required. The commands below assume a fresh checkout. The `.env` file is loaded automatically; create it from `.env.example` if it does not exist, and configure `GROQ_API_KEY` if you want the optional Groq LLM path.

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

# Terminal 1 — backend and API docs
python -m aquasentinel --serve --port 8010
# http://127.0.0.1:8010/docs

# Terminal 2 — React dashboard
Set-Location frontend
npm install
npm run dev
# http://127.0.0.1:5173

# Terminal 3 — alternative full-system UI (from the project root)
python -m streamlit run aquasentinel/dashboard.py

# Terminal 4 — tests (from the project root)
python -m pytest -q
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
if [ ! -f .env ]; then cp .env.example .env; fi

# Terminal 1 — backend and API docs
python -m aquasentinel --serve --port 8010
# http://127.0.0.1:8010/docs

# Terminal 2 — React dashboard
cd frontend
npm install
npm run dev
# http://127.0.0.1:5173

# Terminal 3 — alternative full-system UI (from the project root)
python -m streamlit run aquasentinel/dashboard.py

# Terminal 4 — tests (from the project root)
python -m pytest -q
```

The backend and frontend are separate processes. The Vite development server proxies API requests to port 8010. For a standalone full-system UI, run the Streamlit command instead. `AQUASENTINEL_API_KEY` is optional for local use; when configured, enter the same key in the React dashboard's staff-key field. For environment variables and deployments, see [frontend/README.md](frontend/README.md).

<!-- Add dashboard screenshot here: docs/images/dashboard.png -->

## Data and Limitations

The demand-forecasting model and the anomaly-detection benchmark use synthetic data: five zones × 365 days covering 2023, generated with seed 42. They are not trained or evaluated on real utility-consumption data. The bundled CSVs support reproducible development and evaluation only.

Live external feeds cover rainfall and reservoir levels. Live consumption is reported only when real meter readings are ingested; the application does not fabricate missing usage. The live operational anomaly rules have not been evaluated against ground-truth labels. The project is a decision-support demo, not a system validated for operational use. All alerts require human review.

## Architecture and Components

The application separates the five operational agents into individual folders. Shared infrastructure stays in `aquasentinel/`; the saved forecasting/anomaly model and its reproducible pipeline are in `ml_engine/`.

```text
aquasentinel/
├── agents/
│   ├── collector/        # public feeds, sensor validation and ingest
│   ├── analysis/         # saved model and live/historical analysis adapters
│   ├── alert/            # complaint classification and persistent incidents
│   ├── summarizer/       # grounded operational reports
│   └── router/           # LangGraph routing and orchestration
├── api.py                # FastAPI REST/JSON boundary
├── dashboard.py          # full-system Streamlit UI
├── llm.py                # optional LangChain/Groq integration and fallback
├── memory.py             # durable SQLite records
├── nlp.py                # deterministic intent/entity extraction
├── retrieval.py          # local lexical information retrieval
├── scheduler.py          # scheduled live anomaly scans
└── security.py           # validation and privacy redaction

ml_engine/                 # training pipeline, saved model and model dashboard
```

Each main agent supervises bounded subagents for routing, collection/validation, analysis, incident lifecycle, and grounded reporting. Results expose both `agents_used` and `subagents_used`. See [the architecture document](docs/ARCHITECTURE.md) for the workflow and component responsibilities.

## Operating Modes

The default `AQUASENTINEL_DATA_MODE=live` uses public Sri Lanka Irrigation Department reservoir and hydrometric rainfall sources; it requires internet access but no water-data API key. Set `AQUASENTINEL_DATA_MODE=historical` for the bundled synthetic data and offline development. Live public consumption data is not available for the five project zones, so usage remains unavailable until a real meter posts a validated reading through the Collector's `ingest` task.

Shell variables take precedence over `.env`. `GROQ_API_KEY` enables the optional LLM integration; without it, routing and summaries use transparent deterministic fallbacks. `AQUASENTINEL_API_KEY` enables staff API authentication and is recommended whenever the API is shared. The scheduler uses `AQUASENTINEL_AUTO_SCAN_ENABLED`, `AQUASENTINEL_AUTO_SCAN_TIMES`, and `AQUASENTINEL_AUTO_SCAN_TIMEZONE` (defaults: enabled, 06:00/14:00/22:00, `Asia/Colombo`).

The current anomaly scan labels unavailable official station days rather than treating them as normal. Multi-year scans use Open-Meteo historical ERA5-family rainfall reanalysis at five Sri Lankan zone coordinates, with separate robust baselines by zone and calendar month. They do not provide historical reservoir or consumption anomaly scans.

The development server binds to localhost. For encrypted sensor/API transport, terminate TLS at a deployment reverse proxy or configure both `AQUASENTINEL_TLS_CERTFILE` and `AQUASENTINEL_TLS_KEYFILE`. Do not expose the development Uvicorn server directly to the internet.

## CLI and REST API

Run a one-shot request or interactive chat:

```bash
python -m aquasentinel "forecast Central for 2024-01-01"
python -m aquasentinel
```

Run the REST service with the portfolio backend port and open its generated API documentation:

```bash
python -m aquasentinel --serve --port 8010
# http://127.0.0.1:8010/docs
```

On-demand anomaly requests include:

```bash
python -m aquasentinel "Show anomalies from the first 13 days of this month"
python -m aquasentinel "Scan today's anomalies across all zones"
python -m aquasentinel "Show rainfall anomalies in Sri Lanka for the last 5 years"
```

The React and Streamlit dashboards provide anomaly archives filterable by zone, severity, and scan type. Detected events are persisted idempotently in SQLite and opened as incidents for human review.

When `AQUASENTINEL_API_KEY` is set, staff requests pass it in the `X-API-Key` header:

```bash
curl -X POST http://127.0.0.1:8010/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: a-long-random-demo-secret' \
  -d '{"message":"weekly report for North","thread_id":"portfolio-demo"}'
```

The public interface is narrower and cannot run staff/model tools:

```bash
curl -X POST http://127.0.0.1:8010/v1/public/complaints \
  -H 'Content-Type: application/json' \
  -d '{"message":"Burst pipe near sensor S7","zone":"East"}'
```

`POST /v1/public/chat` additionally allows aggregate zone usage/readings and issue reporting, but blocks forecasts, staff incident data, memory, and direct agent dispatch.

## Model Context Protocol

AquaSentinel exposes validated workflows through MCP tools, resources, and a review prompt. VS Code discovers the local stdio server from `.vscode/mcp.json`; the config uses the cross-platform `python` command. Ensure that `python` resolves to the project environment when launching VS Code (for example, launch VS Code from an activated environment).

Run the MCP server manually over stdio:

```bash
python -m aquasentinel.mcp_server
```

For a separately deployed MCP endpoint, use Streamable HTTP:

```bash
python -m aquasentinel.mcp_server --transport streamable-http --port 8020
# MCP endpoint: http://127.0.0.1:8020/mcp
```

The stdio server is intended for trusted local clients. Before exposing Streamable HTTP beyond localhost, add TLS and client authentication at the deployment boundary. Tools that scan anomalies or submit complaints can write incidents to SQLite; read-only tools are labelled through MCP annotations.

Run the smoke evaluation report with `python scripts/evaluate_aquasentinel.py`. It uses deterministic fallback mode and is not a production benchmark.

## ML Engine — Forecasting and Anomaly Model

This model component originated in an IT 3041 Information Retrieval and Web Analytics
project. The following documents its current interfaces and reproducible pipeline.

The Analysis Agent is one of five agents in the water management system. It
receives zone-level water data from the Collector Agent and produces two
outputs consumed by the Alert and Summarizer Agents:

1. **Next-day demand forecast** — how much water each zone will use tomorrow
2. **Anomaly detection** — which zone-days look like leaks, faults, or cuts

---

## ML pipeline

Run the five pipeline scripts in order. Each is standalone and prints its findings.

### Setup from scratch

The trained model is already included. To reproduce it, run these commands from
inside `ml_engine/`:

```bash
cd ml_engine

python 00_generate_dataset.py     # creates data/raw/    (4 CSVs)
python 01_eda.py                  # creates reports/figures/
python 02_preprocess.py           # creates data/processed/
python 03_train_forecast.py       # creates model.pkl
python 04_anomaly_detection.py    # creates zone_baselines.json

python engine.py                        # standalone model demo
python engine.py --serve 8001           # optional model-only service
```

**Always run the training scripts from inside `ml_engine/`.** They use paths relative
to their own location (`../data/raw`), so running them from the project root
will not find the data.

```
project/
├── ml_engine/
│   ├── 00_generate_dataset.py     dataset generator (documented, seeded)
│   ├── 01_eda.py                  Stage 1 — EDA
│   ├── 02_preprocess.py           Stage 2 — cleaning + feature engineering
│   ├── 03_train_forecast.py       Stage 3 — forecasting
│   ├── 04_anomaly_detection.py    Stage 4 — anomaly detection
│   ├── engine.py                  callable trained-model interface
│   ├── dashboard.py               optional model-only dashboard
│   ├── model.pkl                  trained forecaster (generated)
│   └── zone_baselines.json        per-zone baselines (generated)
├── data/
│   ├── raw/                       INPUT — 4 CSVs (generated by stage 00)
│   │   ├── water_consumption_with_anomalies.csv
│   │   ├── water_consumption_forecasting.csv
│   │   ├── rainfall.csv
│   │   └── reservoir_levels.csv
│   └── processed/                 generated by stage 02
│       ├── cleaned.csv
│       ├── train.csv
│       ├── test.csv
│       └── preprocess_metadata.json
└── reports/                       generated by stages 01, 03, 04
    ├── figures/                   7 PNGs for the report
    ├── eda_summary.json
    ├── forecast_evaluation.json
    ├── anomaly_evaluation.json
    ├── anomaly_results.csv
    ├── anomaly_manifest.csv       ground-truth list of injected anomalies
    └── dataset_metadata.json      generator parameters (cite in the report)
```

The contents of `data/` and the ML evaluation files in `reports/` are reproducible
outputs of these scripts.

---

## Data

1,825 rows per file = **5 zones × 365 days** (2023-01-01 → 2023-12-31).

| File | Contents |
|---|---|
| `water_consumption_with_anomalies.csv` | daily litres per zone + anomaly labels |
| `water_consumption_forecasting.csv` | daily litres per zone for forecasting |
| `rainfall.csv` | daily rainfall mm per zone |
| `reservoir_levels.csv` | daily reservoir % full per zone |

Split chronologically 80/20: **train 1,455 rows** (to 2023-10-19),
**test 365 rows** (from 2023-10-20).

**12 anomaly events / 24 anomalous days**, injected only into the test
period so the training baselines stay clean:

| Type | Events | Pattern |
|---|---|---|
| `burst_pipe` | 4 | single-day spike ×2.2–3.0 |
| `supply_cut` | 3 | single-day drop ×0.25–0.40 |
| `meter_fault` | 3 | reading of exactly 0 |
| `slow_leak` | 2 | +18% sustained over 7 days |

---

## Results — Forecasting

One-day-ahead, per zone.

| Metric | Normal days | All test days |
|---|---|---|
| R² | **0.925** | 0.564 |
| MAE | **543.0 L** | 889.6 L |
| RMSE | **745.2 L** | 2,417.0 L |
| MAPE | **5.3%** | 7.7% |

The test period includes injected anomalies, which a model trained on normal
behaviour is not intended to predict.

**Training health:**

| Check | Value | Verdict |
|---|---|---|
| Train R² | 0.986 | high, but consumption is strongly autocorrelated |
| Gap vs normal test days | **0.061** | healthy (under 0.10) |
| Gap vs all test days | 0.422 | misleading — training has no anomalies |
| CV folds 2–5 | 0.869 ± 0.048 | stable |
| CV fold 1 | −1.05 | only ~49 days of history; expected |

Report the normal-day figure as the forecasting result. The all-days figure
is lower *because the test period deliberately contains anomalies* — a burst
pipe **should** surprise a model trained on normal behaviour.

**Why the all-days figure is lower:** the test period contains injected anomaly
rows. A model trained on normal behaviour cannot predict a burst pipe — and
should not.

**Baseline comparison (all test days):**

| Predictor | R² |
|---|---|
| Mean only | −0.13 |
| Naive: repeat yesterday | 0.150 |
| Naive: same day last week | 0.463 |
| **Our model (HistGradientBoosting)** | **0.564** |

On normal days the model scores 0.925 against naive-yesterday's 0.117.

**Model selection:** Ridge 0.504, RandomForest 0.547,
GradientBoosting 0.563, HistGradientBoosting 0.564 — HistGB deployed for its
speed and near-identical accuracy.

**Top features** (permutation importance): `consumption_lag_1` (0.665),
`consumption_rolling_28` (0.1932), `day_of_week` (0.0415),
`rainfall_mm` (0.0412), `consumption_rolling_7` (0.032).

**Per-zone fairness (normal days):** MAPE ranges 4.7% (West) to 6.5%
(Central) — a **1.8 percentage-point gap**. Measured on normal days because
anomalies are randomly placed, so a zone that happened to receive three
events would look unfairly bad. Every zone has identical training rows, so
any residual gap is a model property, not a data-coverage problem.

---

## Results — Anomaly Detection

Three detectors, each covering a different failure mode.

| Detector | Precision | Recall | F1 | False-alarm rate |
|---|---|---|---|---|
| A. Spike (z-score) | **1.000** | 0.417 | 0.588 | 0.0000 |
| B. Drift (trailing median) | 0.643 | 0.375 | 0.474 | 0.0147 |
| C. Residual (vs forecast) | 0.632 | 0.500 | 0.558 | 0.0205 |
| **Combined (any detector)** | 0.645 | **0.833** | **0.727** | 0.0323 |
| **HIGH-CONF (2+ agree)** | **0.909** | 0.417 | 0.571 | 0.0029 |

**Confidence tiers.** Detector agreement separates real events from noise
almost perfectly — of 11 false positives, 10 were flagged by only *one*
detector, while every high-confidence alert but one was real. Alerts are
therefore tiered:

| Tier | Alerts | Real | False | Precision | Action |
|---|---|---|---|---|---|
| **HIGH** (2+ detectors agree) | 11 | 10 | 1 | **0.909** | dispatch a crew |
| **REVIEW** (1 detector) | 20 | 10 | 10 | 0.5 | watch-list, confirm next reading |

Nothing is discarded, so recall is unchanged at 0.833 — but the tier operators
act on is trustworthy, which is what stops them from ignoring the system.

**Event-level: 12/12 events detected.**

**Recall by anomaly type (days caught):**

| Type | A spike | B drift | C residual | Combined |
|---|---|---|---|---|
| burst_pipe | 4/4 | 1/4 | 4/4 | **4/4** |
| supply_cut | 3/3 | 0/3 | 3/3 | **3/3** |
| meter_fault | 3/3 | 0/3 | 3/3 | **3/3** |
| slow_leak | **0/14** | 8/14 | 2/14 | **10/14** |

---

## Findings from Pipeline Development

**1. Target leakage was found and fixed.**
The original feature `consumption_rolling_7` used `s.rolling(7).mean()`,
which includes the current day — handing the model 1/7 of the answer as an
input. Corrected to `s.shift(1).rolling(7).mean()`. Every accuracy figure
before that fix was inflated.

**2. The z-score detector is structurally blind to slow leaks.**
It catches 10/10 sudden events at perfect precision and **0/14 slow-leak
days**. An 18% sustained rise never breaches 3σ on any single day. This is
not a tuning problem — it is a property of the method, and no threshold
fixes it. Detector B exists specifically to close that gap, and uses a
**7-day gap** before its reference window: without the gap, an ongoing leak
inflates its own baseline and hides itself.

**3. Causal features and train-fitted clipping limit leakage and anomaly spillover.**
*Deviation ratios* (`lag1_dev` = yesterday ÷ its own 7-day mean) are scale-free,
so one tree split serves all five zones instead of needing a different litre
threshold for each. *Train-fitted lag clipping* stops a burst-pipe value sitting
in `consumption_lag_1` from wrecking the NEXT day's forecast too — one anomaly
should damage one day, not two.

**4. Residual thresholds are calibrated out-of-sample.**
The saved report records a held-out residual standard deviation of 643.5 L,
compared with 393.3 L in-sample; detector C uses the held-out estimate.

---

## Responsible AI evidence

| Principle | Where it appears |
|---|---|
| **Explainability** | Feature importances printed in Stage 3; every alert carries `detected_as`, `severity`, and `z_score` |
| **Fairness** | Per-zone metrics in both Stage 3 (MAPE gap) and Stage 4 (per-zone catch rate) — checks no community is under-served |
| **Transparency** | Known limitations reported, not hidden: slow-leak misses and false-alarm rate |
| **Privacy** | Model operates on zone-level aggregates only; no household-level data is used or stored |
| **Data integrity** | Assertions block training if anomalies contaminate the training split or if a merge changes row count |

---

## Analysis Agent Interface

`ml_engine/engine.py` is the model component. Import it, or run it as an HTTP
service — both go through the same `handle()` entry point.

```python
from ml_engine import AnalysisAgent
agent = AnalysisAgent()
response = agent.handle({"task": "forecast", "zone": "Central",
                         "date": "2024-01-01"})
```

```bash
cd ml_engine
python engine.py --serve 8001
curl -X POST http://localhost:8001/ -H 'Content-Type: application/json' \
     -d '{"task":"detect_anomaly","zone":"Central","date":"2023-10-23"}'
```

**Four supported tasks:** `forecast`, `detect_anomaly`, `forecast_batch`
(all zones at once, for the daily Summarizer report), `health_check`.

```json
// Router -> Analysis Agent
{ "task": "forecast", "zone": "Central", "date": "2024-01-01" }

// Analysis Agent -> Router
{ "success": true, "agent": "analysis_agent",
  "zone": "Central", "date": "2024-01-01",
  "predicted_liters": 7977.7, "zone_normal_liters": 9829.0,
  "pct_vs_normal": -18.8, "confidence": "high", "horizon_days": 1,
  "top_factors": ["consumption_lag_1", "consumption_rolling_28", "day_of_week"],
  "explanation": "Central is forecast to use 7,978 litres on 2024-01-01, 19% below this zone's normal of 9,829 litres." }
```

```json
// Router -> Analysis Agent
{ "task": "detect_anomaly", "zone": "Central", "date": "2023-10-23" }

// Analysis Agent -> Router
{ "success": true, "zone": "Central", "date": "2023-10-23",
  "is_anomaly": true, "detected_as": "sudden_spike", "severity": "high",
  "confidence": "high", "detectors_triggered": 3,
  "recommended_action": "dispatch_crew",
  "actual_liters": 25376.0, "expected_liters": 10450.2,
  "z_score": 7.91, "trailing_ratio": 2.61, "residual_z": 18.4,
  "explanation": "Central used 25,376 litres on 2023-10-23, 158% above its normal of 9,829 — consistent with a burst pipe." }
```

The `explanation` and `recommended_action` fields are consumed by the Alert and
Summarizer Agents directly.

### Security Controls

| Control | Implementation |
|---|---|
| **Input sanitisation** | Zone names matched against `^[A-Za-z][A-Za-z0-9 _-]{0,31}$`; injection strings such as `'; DROP TABLE zones;--` are rejected before any lookup |
| **Whitelisting** | Zone must exist in the trained set; task must be one of four known values |
| **Strict date parsing** | `%Y-%m-%d` only — no ambiguous or locale-dependent formats |
| **Request-size limit** | HTTP bodies over 10 KB rejected with 413 |
| **Fail-closed errors** | Every failure returns structured JSON with `success: false`; no stack traces reach the caller, and one bad request cannot crash the Router's event loop |
| **Horizon guard** | Forecasts beyond 14 days are refused rather than silently returning an unvalidated number |


---

---

## Dashboard

```bash
streamlit run ml_engine/dashboard.py
```

Six tabs:

| Tab | Shows |
|---|---|
| **Forecast** | Next-day demand per zone or all zones, plus CSV batch forecasting with downloadable results |
| **Anomaly detection** | Run the detector on any past date or upload a CSV for batch scoring and downloadable alerts |
| **XAI** | Explain one forecast with local SHAP contributions and show the anomaly detector evidence/reason |
| **Evaluation** | All Stage 3 and 4 metrics, baseline comparison, per-zone fairness table, and the 7 figures |
| **Data** | Browse and filter the underlying data, download as CSV |
| **API inspector** | Send live JSON requests against the agent, including rejected inputs, to inspect input validation |

Single-date dashboard actions call `agent.handle()` — the same method the Router
Agent uses. CSV uploads apply the same saved model, zone baselines, causal
features, and detector thresholds in batch mode.

### CSV uploads

Open the upload panel near the bottom of either the **Forecast** or **Anomaly
detection** tab. Both panels provide a downloadable sample CSV and an input
preview before processing.

The minimum format is:

```csv
zone,date,consumption
Central,2024-01-01,9250
Central,2024-01-02,9480
```

Common aliases such as `region` and `consumption_liters` are also accepted.
`rainfall_mm` and `reservoir_pct_full` are recommended because they were used
when training the model.

For forecasting, users may add one final row per zone with blank consumption;
that row is treated as the next day to predict. For anomaly detection, every
row needs an actual consumption value. Supply at least 29 consecutive daily
rows per zone so all lag and drift features have enough history. If the upload
contains an `is_anomaly` column with 0/1 labels, the UI also displays precision,
recall, and F1 for that file.

### Explainable AI

The **XAI** tab combines both branches of the Analysis Agent:

- Forecasts use local SHAP values measured in litres. The display starts from
  the model's base value, shows which features raised or lowered the selected
  prediction, and verifies that the contributions reconstruct the forecast.
- Anomaly results show the spike, sustained-drift, and forecast-residual scores,
  their thresholds, which detectors fired, and a plain-language reason.
- Uploaded forecast and anomaly result files include `xai_top_factors` and
  `xai_reason` columns, so explanations remain attached to downloaded results.
- Router/API forecast responses include a structured `xai` object; anomaly
  responses include `forecast_xai` alongside the detector reason.

The XAI tab also retains global permutation importance for the whole test set.
Global importance answers "what usually matters?" while local SHAP answers
"why did this particular row receive this result?"

The Anomaly tab includes a "Try a known anomaly" expander listing injected
events and dates for repeatable exploration.

## Known limitations

- **Slow-leak day-level recall is 0.71 (10/14 days)** in the saved synthetic benchmark.
- **Combined precision is 0.645** — 11 of 31 combined alerts are false positives
  in this benchmark.
  Raising `Z_THRESHOLD` or `DRIFT_RATIO` trades recall for precision; the
  sweep in Stage 4 Step 7 shows the trade-off.
- **Same-day rainfall is used as a feature**, assuming a met-office forecast
  is available. Real deployment would need to confirm that feed exists.
- **Data is synthetic.** Parameters are documented in `00_generate_dataset.py`
  and results would need revalidation on real utility data.
