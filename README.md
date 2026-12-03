<h1 align="center">💧 AquaSentinel AI</h1>

<h3 align="center">A Multi-Agent Water Operations System</h3>

<p align="center">
  <strong>Public rainfall and reservoir data, validated meter readings, forecasting, anomaly detection and incident handling, coordinated by five cooperating AI agents.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/LangGraph-Agents-1C3C3C?style=for-the-badge" alt="LangGraph">
  <img src="https://img.shields.io/badge/React-Dashboard-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/tests-18%20passing-brightgreen?style=flat-square" alt="Tests">
  <img src="https://img.shields.io/badge/agents-5-0077B6?style=flat-square" alt="Agents">
  <img src="https://img.shields.io/badge/interfaces-API%20%7C%20CLI%20%7C%20MCP%20%7C%20Streamlit%20%7C%20React-blueviolet?style=flat-square" alt="Interfaces">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square" alt="License">
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#features">Features</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#results">Results</a> •
  <a href="#tech-stack">Tech Stack</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#limitations">Limitations</a>
</p>

<!-- LIVE DEMO: when the app is hosted, uncomment and fix the link below
<p align="center">
  <a href="https://YOUR-LIVE-DEMO-LINK"><img src="https://img.shields.io/badge/🚀%20Live%20Demo-Open%20App-success?style=for-the-badge" alt="Live Demo"></a>
</p>
-->

<!-- SCREENSHOT: save an image as docs/images/dashboard.png, then uncomment
<p align="center">
  <img src="docs/images/dashboard.png" alt="AquaSentinel dashboard" width="90%">
</p>
-->

---

<a id="overview"></a>
## 🌊 Overview

**AquaSentinel AI** is a decision-support platform for water boards and utility staff, with limited complaint and reading features for citizens. It combines official Sri Lankan rainfall and reservoir observations, validated meter readings, anomaly detection, demand forecasting, incident handling and operational reports.

Instead of one monolithic app, it is a **five-agent system** coordinated by a LangGraph router. Every answer comes with an agent and sub-agent trace, and the system **never invents missing consumption values**: usage is reported only when real meter readings have been ingested.

> **Honest scope note:** the forecasting model and anomaly benchmark are trained and evaluated on **synthetic data** (5 zones × 365 days of 2023). Live feeds cover rainfall and reservoir levels. See [Limitations](#limitations).

### 📊 At a Glance

| 🤖 Agents | 🔍 Anomaly detectors | 🖥️ Interfaces | 🧪 Tests | 🎯 Synthetic events caught |
| :---: | :---: | :---: | :---: | :---: |
| **5** | **3** | **5** | **18 passing** | **12 / 12** |

---

<a id="features"></a>
## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 🧭 Multi-Agent Orchestration

- LangGraph router sends requests to Collector, Analysis, Alert, Summarizer, Memory or System functions
- Deterministic NLP routing rules, optionally augmented by a structured Groq LLM call
- Labelled deterministic fallback when no LLM key is set
- Agent and sub-agent traces in every response

</td>
<td width="50%" valign="top">

### 📥 Live Public Data

- Reservoir levels from published Irrigation Department data
- Rainfall observations from an ArcGIS FeatureServer
- Historical rainfall reanalysis from Open-Meteo
- Five operating zones mapped to districts and nearby rain gauges

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📈 Forecasting and Explainability

- `HistGradientBoostingRegressor` compared against Ridge, Random Forest, Gradient Boosting and naive baselines
- Causal lag, rolling, calendar and weather features
- Local **SHAP** explanations per forecast
- Global permutation importance

</td>
<td width="50%" valign="top">

### 🚨 Anomaly Detection

- Per-zone z-score, trailing-median drift and forecast-residual detectors
- Live rules: rainfall median/MAD, reservoir level thresholds, consumption versus period median
- Historical rainfall baselines per zone and calendar month
- Results flagged for human review

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🧾 Incidents and Reports

- Complaints classified with transparent keyword rules
- Deduplicated incidents for human review
- Evidence-grounded operations summaries
- Conversations, incidents, readings and anomaly events stored in SQLite

</td>
<td width="50%" valign="top">

### 🔐 Security and Privacy

- Schema validation and zone allowlists
- Optional API-key protection for staff endpoints
- Parameterised SQLite queries
- Email addresses and phone numbers redacted from saved text

</td>
</tr>
</table>

---

<a id="architecture"></a>
## 🏗️ Architecture

```mermaid
flowchart TD
    U([👤 User]) --> UI[React Dashboard / Streamlit UI / CLI / MCP]
    UI --> API[FastAPI Service]
    API --> R{{🧭 Router Agent<br/>LangGraph}}

    R --> C[📥 Collector Agent]
    R --> A[📊 Analysis Agent]
    R --> AL[🚨 Alert Agent]
    R --> S[📝 Summarizer Agent]

    C --> EXT[(Public feeds:<br/>reservoirs, rainfall,<br/>Open-Meteo)]
    C --> DB[(SQLite:<br/>readings, incidents,<br/>conversations)]
    A --> ML[ML Engine:<br/>model.pkl + SHAP]
    AL --> DB
    S --> LLM[Groq LLM<br/>optional]

    C --> R
    A --> R
    AL --> R
    S --> R
    R --> API

    style U fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style R fill:#fef3c7,stroke:#d97706,color:#78350f
    style API fill:#d1fae5,stroke:#059669,color:#064e3b
```

### 🔄 How a Request Flows

```mermaid
flowchart LR
    Q["💬 Natural-language request"] --> N["NLP rules<br/>+ optional LLM"]
    N --> G{"Router"}
    G --> AG["Specialist agent<br/>+ sub-agents"]
    AG --> V["Validation and<br/>evidence check"]
    V --> RESP["✅ Response with<br/>agent trace"]

    style Q fill:#dbeafe,stroke:#2563eb
    style G fill:#fef3c7,stroke:#d97706
    style RESP fill:#d1fae5,stroke:#059669
```

### 🧩 The Five Agents

| Agent | Responsibility |
| --- | --- |
| 🧭 **Router** | LangGraph routing and coordination of the other agents |
| 📥 **Collector** | Public feeds, sensor validation and data quality checks |
| 📊 **Analysis** | Model adapter, live and historical anomaly rules, explainability |
| 🚨 **Alert** | Complaint classification and incident lifecycle |
| 📝 **Summarizer** | Evidence-grounded operations reports |

---

<a id="results"></a>
## 📈 Results

All numbers below come from the saved evaluation reports in [`reports/`](reports/) and were measured on the **synthetic test set** (365 rows from 2023-10-20 onward, chronological split).

### Forecasting

| Test slice | MAE | RMSE | R² | MAPE |
| --- | ---: | ---: | ---: | ---: |
| **Normal days** | 543.0 L | 745.2 L | **0.925** | **5.3%** |
| All days (incl. injected anomalies) | 889.6 L | 2,417.0 L | 0.564 | 7.7% |

The all-days score is lower because the test period contains injected anomalies that a demand forecast should not predict.

### Top Forecast Drivers

```mermaid
pie showData title Global feature importance
    "Lag-1 consumption" : 66.5
    "Rolling 28-day mean" : 19.3
    "Day of week" : 4.2
    "Rainfall" : 4.1
    "Rolling 7-day mean" : 3.2
    "Other features" : 2.7
```

### Anomaly Detection (any of 3 detectors)

```mermaid
xychart-beta
    title "Combined detector performance (synthetic test set)"
    x-axis ["Precision", "Recall", "F1"]
    y-axis "Score" 0 --> 1
    bar [0.645, 0.833, 0.727]
```

| Setting | Precision | Recall | Notes |
| --- | ---: | ---: | --- |
| Any detector | 0.645 | 0.833 | F1 0.727, false-alarm rate 3.23% |
| Two or more detectors agree | 0.909 | 0.417 | High-confidence tier |

- ✅ **12 of 12** injected events detected at event level
- ⚠️ **10 of 14** slow-leak days detected (recall 0.71), the hardest case

### System Smoke Evaluation

| Check | Result |
| --- | :---: |
| Routing cases | **6 / 6** |
| Entity extraction cases | **3 / 3** |
| Security validation cases | **2 / 2** |
| Automated tests (`pytest`) | **18 passed** |

> The smoke evaluation is a small engineering check, not a production benchmark.

---

<a id="tech-stack"></a>
## 🛠️ Tech Stack

| Layer | Technologies |
| --- | --- |
| **Language** | Python 3.10+, JavaScript |
| **Data and ML** | pandas, NumPy, scikit-learn, SHAP, Matplotlib, joblib |
| **Agents and LLM** | LangGraph, LangChain Core, LangChain Groq (optional), MCP |
| **Backend** | FastAPI, Uvicorn, Pydantic, HTTPX |
| **Frontends** | React + Vite, Streamlit |
| **Storage** | SQLite |
| **Testing** | pytest |

---

## 📁 Project Structure

```text
aquasentinel-multi-agent-water-ops/
├── aquasentinel/
│   ├── agents/
│   │   ├── collector/     # public feeds, sensor validation, data quality
│   │   ├── analysis/      # model adapter, live and historical anomaly rules
│   │   ├── alert/         # complaint classification, incident lifecycle
│   │   ├── summarizer/    # evidence-grounded reports
│   │   └── router/        # LangGraph routing and coordination
│   ├── api.py             # FastAPI service
│   ├── dashboard.py       # full-system Streamlit UI
│   ├── mcp_server.py      # MCP tools and resources
│   ├── memory.py          # SQLite persistence
│   ├── security.py        # validation and access control
│   └── ...
├── ml_engine/             # data generation, EDA, training, anomaly evaluation
├── data/                  # raw and processed synthetic datasets
├── reports/               # evaluation JSON/CSV and figures
├── frontend/              # React + Vite dashboard
├── tests/                 # system tests
├── scripts/               # evaluation script
└── docs/                  # architecture and detailed notes
```

---

<a id="quick-start"></a>
## ⚙️ Quick Start

### 1. Clone and install

```bash
git clone https://github.com/pimashi22/aquasentinel-multi-agent-water-ops.git
cd aquasentinel-multi-agent-water-ops
python -m venv .venv
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

```bash
python -m pip install -e ".[dev]"
```

### 2. Configure environment (optional)

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

- `GROQ_API_KEY`: optional, enables the LLM path. Without it, a labelled deterministic fallback is used.
- `AQUASENTINEL_DATA_MODE=live` is the default and needs internet access.
- `AQUASENTINEL_API_KEY`: optional locally, **set it before exposing staff endpoints**.

### 3. Run it

**REST API and React dashboard** (two terminals)

```bash
# Terminal 1, from the project root
python -m aquasentinel --serve --port 8010

# Terminal 2
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173**. API docs are at **http://127.0.0.1:8010/docs**.

**Full-system Streamlit UI**

```bash
python -m streamlit run aquasentinel/dashboard.py
```

**Command line**

```bash
python -m aquasentinel "forecast Central for 2024-01-01"
```

**Reproduce the ML pipeline** (from `ml_engine/`)

```bash
python 00_generate_dataset.py
python 01_eda.py
python 02_preprocess.py
python 03_train_forecast.py
python 04_anomaly_detection.py
```

---

## 🧪 Testing

```bash
python -m pytest -q
```

18 system tests cover routing, validation, anomaly rules, incident handling and security checks.

---

<a id="limitations"></a>
## ⚠️ Limitations

- Forecasting and the anomaly benchmark were validated on **one year of synthetic data**, not real utility consumption.
- Live feeds cover **rainfall and reservoir levels only**. Live consumption appears only when real meter readings are ingested.
- The live rule-based detector has **no ground-truth evaluation** on live data.
- Staff API authentication is **optional**; production use needs stronger access control, TLS, rate limiting, monitoring and backups.
- SQLite is single-instance local storage.
- This is a decision-support demo and is **not validated for operational use**.

---

## 🚀 Roadmap

- [ ] Hosted live demo
- [ ] CI workflow running `pytest` on every push
- [ ] Docker setup for one-command start-up
- [ ] Evaluation on real consumption data
- [ ] PostgreSQL option for multi-instance deployment

---

## 📚 Documentation

| Resource | Description |
| --- | --- |
| [Architecture](docs/ARCHITECTURE.md) | System design and evaluation snapshot |
| [Detailed technical notes](docs/DETAILED_README.md) | Full project write-up |
| [Evaluation reports](reports/) | Forecast, anomaly and system evaluation outputs |

---

<p align="center">
  Built by <a href="https://github.com/pimashi22"><strong>Pimashi</strong></a>
  <br><br>
  <strong>💧 AquaSentinel AI</strong>
  <br>
  <em>Coordinated agents. Explainable models. Honest data.</em>
</p><h1 align="center">💧 AquaSentinel AI</h1>

<h3 align="center">A Multi-Agent Water Operations System</h3>

<p align="center">
  <strong>Public rainfall and reservoir data, validated meter readings, forecasting, anomaly detection and incident handling, coordinated by five cooperating AI agents.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/LangGraph-Agents-1C3C3C?style=for-the-badge" alt="LangGraph">
  <img src="https://img.shields.io/badge/React-Dashboard-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/tests-18%20passing-brightgreen?style=flat-square" alt="Tests">
  <img src="https://img.shields.io/badge/agents-5-0077B6?style=flat-square" alt="Agents">
  <img src="https://img.shields.io/badge/interfaces-API%20%7C%20CLI%20%7C%20MCP%20%7C%20Streamlit%20%7C%20React-blueviolet?style=flat-square" alt="Interfaces">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square" alt="License">
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#features">Features</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#results">Results</a> •
  <a href="#tech-stack">Tech Stack</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#limitations">Limitations</a>
</p>

<!-- LIVE DEMO: when the app is hosted, uncomment and fix the link below
<p align="center">
  <a href="https://YOUR-LIVE-DEMO-LINK"><img src="https://img.shields.io/badge/🚀%20Live%20Demo-Open%20App-success?style=for-the-badge" alt="Live Demo"></a>
</p>
-->

<!-- SCREENSHOT: save an image as docs/images/dashboard.png, then uncomment
<p align="center">
  <img src="docs/images/dashboard.png" alt="AquaSentinel dashboard" width="90%">
</p>
-->

---

<a id="overview"></a>
## 🌊 Overview

**AquaSentinel AI** is a decision-support platform for water boards and utility staff, with limited complaint and reading features for citizens. It combines official Sri Lankan rainfall and reservoir observations, validated meter readings, anomaly detection, demand forecasting, incident handling and operational reports.

Instead of one monolithic app, it is a **five-agent system** coordinated by a LangGraph router. Every answer comes with an agent and sub-agent trace, and the system **never invents missing consumption values**: usage is reported only when real meter readings have been ingested.

> **Honest scope note:** the forecasting model and anomaly benchmark are trained and evaluated on **synthetic data** (5 zones × 365 days of 2023). Live feeds cover rainfall and reservoir levels. See [Limitations](#limitations).

### 📊 At a Glance

| 🤖 Agents | 🔍 Anomaly detectors | 🖥️ Interfaces | 🧪 Tests | 🎯 Synthetic events caught |
| :---: | :---: | :---: | :---: | :---: |
| **5** | **3** | **5** | **18 passing** | **12 / 12** |

---

<a id="features"></a>
## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 🧭 Multi-Agent Orchestration

- LangGraph router sends requests to Collector, Analysis, Alert, Summarizer, Memory or System functions
- Deterministic NLP routing rules, optionally augmented by a structured Groq LLM call
- Labelled deterministic fallback when no LLM key is set
- Agent and sub-agent traces in every response

</td>
<td width="50%" valign="top">

### 📥 Live Public Data

- Reservoir levels from published Irrigation Department data
- Rainfall observations from an ArcGIS FeatureServer
- Historical rainfall reanalysis from Open-Meteo
- Five operating zones mapped to districts and nearby rain gauges

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📈 Forecasting and Explainability

- `HistGradientBoostingRegressor` compared against Ridge, Random Forest, Gradient Boosting and naive baselines
- Causal lag, rolling, calendar and weather features
- Local **SHAP** explanations per forecast
- Global permutation importance

</td>
<td width="50%" valign="top">

### 🚨 Anomaly Detection

- Per-zone z-score, trailing-median drift and forecast-residual detectors
- Live rules: rainfall median/MAD, reservoir level thresholds, consumption versus period median
- Historical rainfall baselines per zone and calendar month
- Results flagged for human review

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🧾 Incidents and Reports

- Complaints classified with transparent keyword rules
- Deduplicated incidents for human review
- Evidence-grounded operations summaries
- Conversations, incidents, readings and anomaly events stored in SQLite

</td>
<td width="50%" valign="top">

### 🔐 Security and Privacy

- Schema validation and zone allowlists
- Optional API-key protection for staff endpoints
- Parameterised SQLite queries
- Email addresses and phone numbers redacted from saved text

</td>
</tr>
</table>

---

<a id="architecture"></a>
## 🏗️ Architecture

```mermaid
flowchart TD
    U([👤 User]) --> UI[React Dashboard / Streamlit UI / CLI / MCP]
    UI --> API[FastAPI Service]
    API --> R{{🧭 Router Agent<br/>LangGraph}}

    R --> C[📥 Collector Agent]
    R --> A[📊 Analysis Agent]
    R --> AL[🚨 Alert Agent]
    R --> S[📝 Summarizer Agent]

    C --> EXT[(Public feeds:<br/>reservoirs, rainfall,<br/>Open-Meteo)]
    C --> DB[(SQLite:<br/>readings, incidents,<br/>conversations)]
    A --> ML[ML Engine:<br/>model.pkl + SHAP]
    AL --> DB
    S --> LLM[Groq LLM<br/>optional]

    C --> R
    A --> R
    AL --> R
    S --> R
    R --> API

    style U fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style R fill:#fef3c7,stroke:#d97706,color:#78350f
    style API fill:#d1fae5,stroke:#059669,color:#064e3b
```

### 🔄 How a Request Flows

```mermaid
flowchart LR
    Q["💬 Natural-language request"] --> N["NLP rules<br/>+ optional LLM"]
    N --> G{"Router"}
    G --> AG["Specialist agent<br/>+ sub-agents"]
    AG --> V["Validation and<br/>evidence check"]
    V --> RESP["✅ Response with<br/>agent trace"]

    style Q fill:#dbeafe,stroke:#2563eb
    style G fill:#fef3c7,stroke:#d97706
    style RESP fill:#d1fae5,stroke:#059669
```

### 🧩 The Five Agents

| Agent | Responsibility |
| --- | --- |
| 🧭 **Router** | LangGraph routing and coordination of the other agents |
| 📥 **Collector** | Public feeds, sensor validation and data quality checks |
| 📊 **Analysis** | Model adapter, live and historical anomaly rules, explainability |
| 🚨 **Alert** | Complaint classification and incident lifecycle |
| 📝 **Summarizer** | Evidence-grounded operations reports |

---

<a id="results"></a>
## 📈 Results

All numbers below come from the saved evaluation reports in [`reports/`](reports/) and were measured on the **synthetic test set** (365 rows from 2023-10-20 onward, chronological split).

### Forecasting

| Test slice | MAE | RMSE | R² | MAPE |
| --- | ---: | ---: | ---: | ---: |
| **Normal days** | 543.0 L | 745.2 L | **0.925** | **5.3%** |
| All days (incl. injected anomalies) | 889.6 L | 2,417.0 L | 0.564 | 7.7% |

The all-days score is lower because the test period contains injected anomalies that a demand forecast should not predict.

### Top Forecast Drivers

```mermaid
pie showData title Global feature importance
    "Lag-1 consumption" : 66.5
    "Rolling 28-day mean" : 19.3
    "Day of week" : 4.2
    "Rainfall" : 4.1
    "Rolling 7-day mean" : 3.2
    "Other features" : 2.7
```

### Anomaly Detection (any of 3 detectors)

```mermaid
xychart-beta
    title "Combined detector performance (synthetic test set)"
    x-axis ["Precision", "Recall", "F1"]
    y-axis "Score" 0 --> 1
    bar [0.645, 0.833, 0.727]
```

| Setting | Precision | Recall | Notes |
| --- | ---: | ---: | --- |
| Any detector | 0.645 | 0.833 | F1 0.727, false-alarm rate 3.23% |
| Two or more detectors agree | 0.909 | 0.417 | High-confidence tier |

- ✅ **12 of 12** injected events detected at event level
- ⚠️ **10 of 14** slow-leak days detected (recall 0.71), the hardest case

### System Smoke Evaluation

| Check | Result |
| --- | :---: |
| Routing cases | **6 / 6** |
| Entity extraction cases | **3 / 3** |
| Security validation cases | **2 / 2** |
| Automated tests (`pytest`) | **18 passed** |

> The smoke evaluation is a small engineering check, not a production benchmark.

---

<a id="tech-stack"></a>
## 🛠️ Tech Stack

| Layer | Technologies |
| --- | --- |
| **Language** | Python 3.10+, JavaScript |
| **Data and ML** | pandas, NumPy, scikit-learn, SHAP, Matplotlib, joblib |
| **Agents and LLM** | LangGraph, LangChain Core, LangChain Groq (optional), MCP |
| **Backend** | FastAPI, Uvicorn, Pydantic, HTTPX |
| **Frontends** | React + Vite, Streamlit |
| **Storage** | SQLite |
| **Testing** | pytest |

---

## 📁 Project Structure

```text
aquasentinel-multi-agent-water-ops/
├── aquasentinel/
│   ├── agents/
│   │   ├── collector/     # public feeds, sensor validation, data quality
│   │   ├── analysis/      # model adapter, live and historical anomaly rules
│   │   ├── alert/         # complaint classification, incident lifecycle
│   │   ├── summarizer/    # evidence-grounded reports
│   │   └── router/        # LangGraph routing and coordination
│   ├── api.py             # FastAPI service
│   ├── dashboard.py       # full-system Streamlit UI
│   ├── mcp_server.py      # MCP tools and resources
│   ├── memory.py          # SQLite persistence
│   ├── security.py        # validation and access control
│   └── ...
├── ml_engine/             # data generation, EDA, training, anomaly evaluation
├── data/                  # raw and processed synthetic datasets
├── reports/               # evaluation JSON/CSV and figures
├── frontend/              # React + Vite dashboard
├── tests/                 # system tests
├── scripts/               # evaluation script
└── docs/                  # architecture and detailed notes
```

---

<a id="quick-start"></a>
## ⚙️ Quick Start

### 1. Clone and install

```bash
git clone https://github.com/pimashi22/aquasentinel-multi-agent-water-ops.git
cd aquasentinel-multi-agent-water-ops
python -m venv .venv
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

```bash
python -m pip install -e ".[dev]"
```

### 2. Configure environment (optional)

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

- `GROQ_API_KEY`: optional, enables the LLM path. Without it, a labelled deterministic fallback is used.
- `AQUASENTINEL_DATA_MODE=live` is the default and needs internet access.
- `AQUASENTINEL_API_KEY`: optional locally, **set it before exposing staff endpoints**.

### 3. Run it

**REST API and React dashboard** (two terminals)

```bash
# Terminal 1, from the project root
python -m aquasentinel --serve --port 8010

# Terminal 2
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173**. API docs are at **http://127.0.0.1:8010/docs**.

**Full-system Streamlit UI**

```bash
python -m streamlit run aquasentinel/dashboard.py
```

**Command line**

```bash
python -m aquasentinel "forecast Central for 2024-01-01"
```

**Reproduce the ML pipeline** (from `ml_engine/`)

```bash
python 00_generate_dataset.py
python 01_eda.py
python 02_preprocess.py
python 03_train_forecast.py
python 04_anomaly_detection.py
```

---

## 🧪 Testing

```bash
python -m pytest -q
```

18 system tests cover routing, validation, anomaly rules, incident handling and security checks.

---

<a id="limitations"></a>
## ⚠️ Limitations

- Forecasting and the anomaly benchmark were validated on **one year of synthetic data**, not real utility consumption.
- Live feeds cover **rainfall and reservoir levels only**. Live consumption appears only when real meter readings are ingested.
- The live rule-based detector has **no ground-truth evaluation** on live data.
- Staff API authentication is **optional**; production use needs stronger access control, TLS, rate limiting, monitoring and backups.
- SQLite is single-instance local storage.
- This is a decision-support demo and is **not validated for operational use**.

---

## 🚀 Roadmap

- [ ] Hosted live demo
- [ ] CI workflow running `pytest` on every push
- [ ] Docker setup for one-command start-up
- [ ] Evaluation on real consumption data
- [ ] PostgreSQL option for multi-instance deployment

---

## 📚 Documentation

| Resource | Description |
| --- | --- |
| [Architecture](docs/ARCHITECTURE.md) | System design and evaluation snapshot |
| [Detailed technical notes](docs/DETAILED_README.md) | Full project write-up |
| [Evaluation reports](reports/) | Forecast, anomaly and system evaluation outputs |

---

<p align="center">
  Built by <a href="https://github.com/pimashi22"><strong>Pimashi</strong></a>
  <br><br>
  <strong>💧 AquaSentinel AI</strong>
  <br>
  <em>Coordinated agents. Explainable models. Honest data.</em>
</p>
