"""Streamlit dashboard for the complete five-agent system."""

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

REPOSITORY_ROOT = str(Path(__file__).resolve().parents[1])
if REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, REPOSITORY_ROOT)

import streamlit as st

from aquasentinel.agents.router import AquaSentinelSystem


st.set_page_config(page_title="AquaSentinel AI", page_icon="💧", layout="wide")


@st.cache_resource
def load_system() -> AquaSentinelSystem:
    return AquaSentinelSystem()


def authorised() -> bool:
    expected = os.getenv("AQUASENTINEL_API_KEY")
    if not expected:
        st.sidebar.warning("Demo mode: staff authentication is not configured.")
        return True
    supplied = st.sidebar.text_input("Staff API key", type="password")
    return bool(supplied and secrets.compare_digest(supplied, expected))


st.title("💧 AquaSentinel AI")
st.caption("Collector · Analysis · Alert · Summarizer · Router")

AGENT_DISPLAY = {
    "router_agent": ("🧭", "Router"),
    "collector_agent": ("📡", "Collector"),
    "analysis_agent": ("🧠", "Analysis"),
    "alert_agent": ("🚨", "Alert"),
    "summarizer_agent": ("📝", "Summarizer"),
}


def show_agent_usage(result: dict) -> None:
    """Make routing and collaboration visible for the demo and viva."""
    used = result.get("agents_used", ["router_agent"])
    labels = [f"{AGENT_DISPLAY[key][0]} {AGENT_DISPLAY[key][1]}" for key in used]
    st.info("**Communication flow:** " + " → ".join(labels))
    st.markdown("**Agents used for this request**")
    columns = st.columns(len(AGENT_DISPLAY))
    for column, (key, (icon, label)) in zip(columns, AGENT_DISPLAY.items()):
        with column:
            if key in used:
                st.success(f"{icon} **{label}**\n\nUsed")
            else:
                st.caption(f"○ {label}\n\nNot used")
    st.caption(f"Final destination: {result.get('routed_to', 'router')} · "
               f"intent: {result.get('intent', 'unknown')}")
    subagents = result.get("subagents_used", [])
    if subagents:
        grouped: dict[str, list[str]] = {}
        for name in subagents:
            main, _, child = name.partition(".")
            grouped.setdefault(main.title(), []).append(
                child.replace("_", " ").title() if child else name
            )
        st.markdown("**Subagents executed**")
        st.caption("  ·  ".join(
            f"{main}: {', '.join(children)}" for main, children in grouped.items()
        ))


def show_structured_result(result: dict) -> None:
    show_agent_usage(result)
    analysis = result.get("data", {}).get("analysis", {})
    if analysis.get("task") == "daily_anomaly_scan":
        st.markdown("**Daily live anomaly scan**")
        first, second, third = st.columns(3)
        first.metric("Period", f"{analysis.get('start_date')} → {analysis.get('end_date')}")
        second.metric("Anomalies", analysis.get("anomaly_count", 0))
        third.metric("Unavailable zone-days", analysis.get("unavailable_zone_days", 0))
        daily_rows = analysis.get("daily_results", [])
        if daily_rows:
            st.dataframe(
                [{
                    "date": item.get("date"),
                    "zone": item.get("zone"),
                    "status": item.get("data_status"),
                    "rainfall_mm": item.get("rainfall_mm"),
                    "reservoir_pct": item.get("reservoir_pct_full"),
                    "consumption_liters": item.get("consumption_liters"),
                    "anomaly": item.get("is_anomaly"),
                    "severity": item.get("severity"),
                    "reason": "; ".join(item.get("reasons", [])),
                } for item in daily_rows],
                use_container_width=True,
                hide_index=True,
            )
        if analysis.get("unavailable_zone_days"):
            st.warning(
                "Some dates are unavailable in the public source and were not classified as normal."
            )
    elif analysis.get("task") == "historical_anomaly_scan":
        st.markdown("**Historical Sri Lankan rainfall anomaly scan**")
        first, second, third = st.columns(3)
        first.metric("Period", f"{analysis.get('start_date')} → {analysis.get('end_date')}")
        second.metric("Days evaluated", f"{analysis.get('evaluated_zone_days', 0):,}")
        third.metric("Anomalies", analysis.get("anomaly_count", 0))
        st.caption(analysis.get("data_note", ""))
        anomalies = analysis.get("anomalies", [])
        if anomalies:
            st.dataframe(anomalies, use_container_width=True, hide_index=True)
        else:
            st.info("No historical rainfall anomalies crossed the disclosed threshold.")
        with st.expander("Annual rainfall and anomaly totals"):
            st.dataframe(
                analysis.get("annual_summary", []),
                use_container_width=True,
                hide_index=True,
            )
        st.warning(analysis.get("limitations", ""))
    with st.expander("Decision trace and structured result"):
        st.write(result["trace"])
        st.json(result["data"])

if not authorised():
    st.info("Enter the staff API key in the sidebar to open the operations dashboard.")
    st.stop()

system = load_system()
thread_id = st.sidebar.text_input("Conversation thread", value="dashboard-demo", max_chars=64)
if st.sidebar.button("Clear visible chat", use_container_width=True):
    st.session_state.chat_messages = []
    st.rerun()
health = system.health_check()
st.sidebar.success("System ready")
st.sidebar.write("LLM", "Enabled" if health["llm"]["enabled"] else "Fallback mode")
collector_health = health["agents"]["collector_agent"]
st.sidebar.write(
    "Collector data",
    "Live official feeds" if collector_health.get("data_mode") == "live"
    else "Offline historical demo",
)
st.sidebar.caption(health["llm"].get("setup") or health["llm"]["model"])

chat_tab, anomalies_tab, incidents_tab, agents_tab = st.tabs(
    ["Assistant", "All anomalies", "Incident queue", "Agent status"]
)

with chat_tab:
    st.write("Ask for readings, forecasts, anomaly checks, reports, or submit a complaint.")
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    for item in st.session_state.chat_messages:
        with st.chat_message(item["role"]):
            st.write(item["content"])
            if item["role"] == "assistant" and item.get("result"):
                show_structured_result(item["result"])
    if prompt := st.chat_input("Example: forecast Central for 2024-01-01"):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        result = system.invoke(prompt, thread_id=thread_id)
        st.session_state.chat_messages.append({
            "role": "assistant", "content": result["answer"], "result": result
        })
        with st.chat_message("assistant"):
            st.write(result["answer"])
            show_structured_result(result)

with anomalies_tab:
    st.subheader("Anomaly explorer")
    st.caption(
        "Run a scan or review every anomaly previously detected and stored in SQLite."
    )
    today_col, month_col, history_col = st.columns(3)
    scan_prompt = None
    if today_col.button("Scan today", use_container_width=True):
        scan_prompt = "Scan today's anomalies across all zones"
    if month_col.button("Scan first 13 days", use_container_width=True):
        scan_prompt = "Show anomalies from the first 13 days of this month"
    if history_col.button("Scan last 5 years", use_container_width=True):
        scan_prompt = "Show rainfall anomalies in Sri Lanka for the last 5 years"
    if scan_prompt:
        with st.spinner("Collector and Analysis agents are scanning the selected period..."):
            scan_result = system.invoke(
                scan_prompt, thread_id=f"{thread_id[:53]}-anomalies"
            )
        st.session_state.last_anomaly_scan = scan_result

    last_scan = st.session_state.get("last_anomaly_scan")
    if last_scan:
        if last_scan.get("success"):
            st.success(last_scan["answer"])
        else:
            st.error(last_scan.get("answer", "The scan could not be completed."))
        show_agent_usage(last_scan)

    events = system.memory.list_anomaly_events(limit=50_000)
    filter_one, filter_two, filter_three = st.columns(3)
    selected_zones = filter_one.multiselect(
        "Zones", sorted({item["zone"] for item in events})
    )
    selected_severities = filter_two.multiselect(
        "Severities", sorted({item["severity"] for item in events})
    )
    selected_scans = filter_three.multiselect(
        "Scan types", sorted({item["scan_type"] for item in events})
    )
    filtered = [
        item for item in events
        if (not selected_zones or item["zone"] in selected_zones)
        and (not selected_severities or item["severity"] in selected_severities)
        and (not selected_scans or item["scan_type"] in selected_scans)
    ]
    metric_one, metric_two, metric_three, metric_four = st.columns(4)
    metric_one.metric("Stored anomalies", len(filtered))
    metric_two.metric("Critical", sum(item["severity"] == "critical" for item in filtered))
    metric_three.metric("High", sum(item["severity"] == "high" for item in filtered))
    metric_four.metric("Zones affected", len({item["zone"] for item in filtered}))
    if filtered:
        st.dataframe(
            [{
                "date": item["observed_date"],
                "zone": item["zone"],
                "severity": item["severity"],
                "category": item["category"],
                "rainfall_mm": item["metrics"].get("rainfall_mm"),
                "threshold_mm": item["metrics"].get(
                    "rainfall_threshold_mm", item["metrics"].get("threshold_mm")
                ),
                "reservoir_pct": item["metrics"].get("reservoir_pct_full"),
                "consumption_liters": item["metrics"].get("consumption_liters"),
                "scan_type": item["scan_type"],
                "source": item["source"],
                "reason": item["reason"],
                "review_required": item["human_review_required"],
            } for item in filtered],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No stored anomalies match the filters. Run one of the scans above.")

with incidents_tab:
    incidents = system.memory.list_incidents(limit=100)
    st.metric("Open incidents", len(incidents))
    if incidents:
        st.dataframe(
            [{key: item.get(key) for key in (
                "incident_id", "severity", "category", "zone", "sensor_id",
                "source", "status", "created_at", "summary")}
             for item in incidents],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No incidents have been created yet.")

with agents_tab:
    st.json(health)
    st.info("The Analysis Agent model is loaded lazily. Use the health chat request for a full model check.")
