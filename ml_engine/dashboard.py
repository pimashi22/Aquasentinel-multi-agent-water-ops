"""
dashboard.py
======
Streamlit dashboard for the Analysis Agent (Person B).

A UI over engine.py. Single-date requests use the same `agent.handle()`
call as the Router Agent. CSV uploads use the saved model and baselines through
the reusable causal feature pipeline in inference.py.

Six tabs:
  Forecast     one-day-ahead demand, per zone or all zones
  Anomalies    run the detector on any historical date
  XAI          local SHAP contributions and anomaly reason codes
  Evaluation   the model metrics from Stages 3 and 4
  Data         browse and download the underlying data
  API          live request/response inspector for the Router interface

Run:
    pip install streamlit
    streamlit run ml_engine/dashboard.py

Run from the project root with `streamlit run ml_engine/dashboard.py`.
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st

from ml_engine import AnalysisAgent, AgentError
from ml_engine.inference import InferenceError, anomaly_csv, forecast_csv
from ml_engine.xai import explain_one

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(THIS_DIR, "..", "reports")
FIG_DIR = os.path.join(REPORT_DIR, "figures")
RAW_DIR = os.path.join(THIS_DIR, "..", "data", "raw")

st.set_page_config(page_title="Water Analysis Agent", page_icon="💧", layout="wide")


# ----------------------------------------------------------------------
# Cached loaders — the model is ~MBs, so loading it per interaction would
# make every click take seconds.
# ----------------------------------------------------------------------
@st.cache_resource
def load_agent():
    return AnalysisAgent(verbose=False)


@st.cache_data
def load_report(name):
    path = os.path.join(REPORT_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_history():
    return pd.read_csv(os.path.join(THIS_DIR, "..", "data", "processed", "cleaned.csv"),
                       parse_dates=["date"])


@st.cache_data
def load_manifest():
    path = os.path.join(REPORT_DIR, "anomaly_manifest.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data
def load_upload_sample():
    """Raw, user-facing sample with enough history for every detector."""
    consumption = pd.read_csv(
        os.path.join(RAW_DIR, "water_consumption_with_anomalies.csv")
    ).rename(columns={"region": "zone", "consumption_liters": "consumption"})
    rainfall = pd.read_csv(os.path.join(RAW_DIR, "rainfall.csv")).rename(
        columns={"region": "zone"}
    )
    reservoir = pd.read_csv(os.path.join(RAW_DIR, "reservoir_levels.csv")).rename(
        columns={"region": "zone"}
    )
    data = consumption.merge(
        rainfall[["zone", "date", "rainfall_mm"]], on=["zone", "date"], how="left"
    ).merge(
        reservoir[["zone", "date", "reservoir_pct_full"]],
        on=["zone", "date"],
        how="left",
    )
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["zone", "date"]).groupby("zone", as_index=False).tail(45)
    data["date"] = data["date"].dt.strftime("%Y-%m-%d")
    return data.reset_index(drop=True)


def read_upload(upload):
    if upload.size > 5_000_000:
        raise InferenceError("CSV is larger than the 5 MB upload limit.")
    try:
        return pd.read_csv(upload)
    except Exception as error:
        raise InferenceError(f"Could not read the CSV: {error}") from error


def show_upload_warnings(warnings):
    for warning in warnings:
        st.warning(warning)


# ----------------------------------------------------------------------
try:
    agent = load_agent()
except FileNotFoundError as e:
    st.error(f"**Artefacts missing.** {e}")
    st.code("python 02_preprocess.py\npython 03_train_forecast.py\n"
            "python 04_anomaly_detection.py", language="bash")
    st.stop()

forecast_eval = load_report("forecast_evaluation.json")
anomaly_eval = load_report("anomaly_evaluation.json")
history = load_history()
manifest = load_manifest()

st.title("💧 Water Management — Analysis Agent")
st.caption(f"Agent v{agent.VERSION} · {len(agent.zones)} zones · "
           f"history to {agent.last_date.date()} · forecasting 1 day ahead")

with st.sidebar:
    st.header("Agent status")
    health = agent.handle({"task": "health_check"})
    st.success("Ready" if health["success"] else "Error")
    st.write("**Zones**")
    for z in agent.zones:
        st.write(f"· {z}")
    st.write("**Capabilities**")
    for c in health["capabilities"]:
        st.code(c, language=None)
    st.caption("Single requests call the Router's `handle()` method. CSV uploads "
               "use the same saved model and detector settings in batch mode.")

tab_forecast, tab_anomaly, tab_xai, tab_eval, tab_data, tab_api = st.tabs(
    ["Forecast", "Anomaly detection", "XAI", "Evaluation", "Data", "API inspector"])


# ======================================================================
# TAB 1 — FORECAST
# ======================================================================
with tab_forecast:
    st.subheader("Next-day demand forecast")

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        zone = st.selectbox("Zone", ["All zones"] + agent.zones)
    with col2:
        default_date = (agent.last_date + pd.Timedelta(days=1)).date()
        date = st.date_input("Date", value=default_date,
                             min_value=history["date"].min().date(),
                             max_value=(agent.last_date + pd.Timedelta(days=14)).date())
    with col3:
        st.write("")
        st.write("")
        go = st.button("Forecast", type="primary", use_container_width=True)

    if go or zone:
        if zone == "All zones":
            resp = agent.handle({"task": "forecast_batch", "date": str(date)})
            if resp["success"]:
                st.metric("System-wide demand",
                          f"{resp['total_predicted_liters']:,.0f} L",
                          help="Sum across all zones for the selected day")
                st.info(resp["explanation"])

                rows = [{
                    "Zone": f["zone"],
                    "Forecast (L)": round(f["predicted_liters"]),
                    "Zone normal (L)": round(f["zone_normal_liters"]),
                    "vs normal": f"{f['pct_vs_normal']:+.1f}%",
                    "Confidence": f["confidence"],
                } for f in resp["forecasts"]]
                st.dataframe(pd.DataFrame(rows), use_container_width=True,
                             hide_index=True)

                chart = pd.DataFrame({
                    "zone": [f["zone"] for f in resp["forecasts"]],
                    "forecast": [f["predicted_liters"] for f in resp["forecasts"]],
                    "normal": [f["zone_normal_liters"] for f in resp["forecasts"]],
                }).set_index("zone")
                st.bar_chart(chart)
            else:
                st.error(resp["error"])
        else:
            resp = agent.handle({"task": "forecast", "zone": zone, "date": str(date)})
            if resp["success"]:
                c1, c2, c3 = st.columns(3)
                c1.metric("Forecast", f"{resp['predicted_liters']:,.0f} L")
                c2.metric("Zone normal", f"{resp['zone_normal_liters']:,.0f} L",
                          delta=f"{resp['pct_vs_normal']:+.1f}%")
                c3.metric("Confidence", resp["confidence"].title(),
                          help=f"Horizon: {resp['horizon_days']} day(s) ahead. "
                               f"Only the 1-day horizon is validated.")
                st.info(resp["explanation"])

                if resp["horizon_days"] > 1:
                    st.warning(
                        f"This is {resp['horizon_days']} days ahead. Accuracy was "
                        f"measured for 1-day-ahead forecasts only (5.3% MAPE); "
                        f"longer horizons compound the model's own predictions and "
                        f"are not validated.")

                st.write("**Recent history and this forecast**")
                zh = history[history["zone"] == zone].sort_values("date").tail(60)
                series = pd.DataFrame({
                    "date": list(zh["date"]) + [pd.Timestamp(date)],
                    "consumption": list(zh["consumption"]) + [None],
                    "forecast": [None] * len(zh) + [resp["predicted_liters"]],
                }).set_index("date")
                st.line_chart(series)

                with st.expander("Why this number? (explainability)"):
                    if resp.get("xai"):
                        st.write(resp["xai_reason"])
                        st.dataframe(pd.DataFrame(resp["xai"]["top_factors"]),
                                     use_container_width=True, hide_index=True)
                        st.caption("Local SHAP contributions are measured in litres "
                                   "and add to the model's base prediction.")
                    else:
                        st.write("Strongest drivers, in order:")
                        for f in resp["top_factors"]:
                            st.write(f"· `{f}`")
            else:
                st.error(resp["error"])

    st.divider()
    with st.expander("Upload CSV for batch forecasting", expanded=False):
        st.caption(
            "Required: zone, date, consumption. Rainfall and reservoir level are "
            "recommended. Leave consumption blank only on the final row for a "
            "next-day forecast."
        )
        sample = load_upload_sample()
        st.download_button(
            "Download sample CSV",
            sample.to_csv(index=False).encode("utf-8"),
            "forecast_input_sample.csv",
            "text/csv",
            key="forecast_sample_download",
        )
        forecast_upload = st.file_uploader(
            "Forecast input CSV", type=["csv"], key="forecast_csv_upload"
        )
        if forecast_upload is not None:
            try:
                uploaded_forecast = read_upload(forecast_upload)
            except InferenceError as error:
                st.error(str(error))
            else:
                st.write("**Input preview**")
                st.dataframe(uploaded_forecast.head(50), use_container_width=True,
                             hide_index=True)
                if st.button("Run uploaded forecast", type="primary",
                             key="run_uploaded_forecast"):
                    try:
                        result, metrics, warnings = forecast_csv(uploaded_forecast)
                    except InferenceError as error:
                        st.error(str(error))
                    except Exception as error:
                        st.error(f"Forecast failed: {type(error).__name__}: {error}")
                    else:
                        show_upload_warnings(warnings)
                        if metrics["evaluated_rows"]:
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Rows evaluated", f"{metrics['evaluated_rows']:,}")
                            m2.metric("MAE", f"{metrics['mae']:,.1f} L")
                            m3.metric(
                                "MAPE",
                                "n/a" if metrics["mape_pct"] is None
                                else f"{metrics['mape_pct']:.1f}%",
                            )
                            m4.metric(
                                "R²",
                                "n/a" if metrics["r2"] is None
                                else f"{metrics['r2']:.3f}",
                            )

                        future = result[result["row_type"] == "future"]
                        if len(future):
                            st.success(f"Created {len(future)} next-day forecast(s).")
                            st.dataframe(
                                future[["zone", "date", "predicted_consumption"]],
                                use_container_width=True,
                                hide_index=True,
                            )
                        explained = future if len(future) else result.tail(10)
                        st.write("**XAI — why these forecasts?**")
                        st.dataframe(
                            explained[[
                                "zone", "date", "predicted_consumption",
                                "xai_top_factors", "xai_reason",
                            ]],
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.write("**Forecast results**")
                        st.dataframe(result, use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download forecast results",
                            result.to_csv(index=False).encode("utf-8"),
                            "forecast_results.csv",
                            "text/csv",
                            key="forecast_results_download",
                        )


# ======================================================================
# TAB 2 — ANOMALY DETECTION
# ======================================================================
with tab_anomaly:
    st.subheader("Anomaly detection")
    st.caption("Runs on measured readings only — detection needs an actual "
               "meter value, so future dates are refused.")

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        a_zone = st.selectbox("Zone ", agent.zones, key="a_zone")
    with col2:
        a_date = st.date_input("Date ", value=agent.last_date.date(),
                               min_value=history["date"].min().date(),
                               max_value=agent.last_date.date(), key="a_date")
    with col3:
        st.write("")
        st.write("")
        check = st.button("Check", type="primary", use_container_width=True)

    if manifest is not None and len(manifest):
        with st.expander("Try a known anomaly (ground truth from the injected set)"):
            st.caption("These dates contain deliberately injected events, used to "
                       "measure detector accuracy.")
            show = manifest[["event_id", "region", "date", "anomaly_type",
                             "original_liters", "injected_liters"]]
            st.dataframe(show, use_container_width=True, hide_index=True)

    resp = agent.handle({"task": "detect_anomaly", "zone": a_zone, "date": str(a_date)})

    if resp["success"]:
        if resp["is_anomaly"]:
            if resp["confidence"] == "high":
                st.error(f"**ANOMALY — high confidence** · {resp['detected_as']}")
            else:
                st.warning(f"**Possible anomaly — review** · {resp['detected_as']}")
        else:
            st.success("**Normal** — no action needed")

        st.write(resp["explanation"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Actual", f"{resp['actual_liters']:,.0f} L")
        c2.metric("Expected", f"{resp['expected_liters']:,.0f} L")
        c3.metric("Severity", resp["severity"].title())
        c4.metric("Action", resp["recommended_action"].replace("_", " ").title())

        st.write("**Detector breakdown**")
        z, ratio, rz = resp["z_score"], resp["trailing_ratio"], resp["residual_z"]
        detector_rows = [
            {"Detector": "A · Spike (z-score)", "Value": f"{z:+.2f} σ",
             "Threshold": "±3.00 σ", "Fired": "Yes" if abs(z) > 3 else "No",
             "Catches": "burst pipes, supply cuts, meter faults"},
            {"Detector": "B · Drift (trailing median)",
             "Value": "n/a" if ratio is None else f"{ratio:.3f}×",
             "Threshold": "1.100×",
             "Fired": "Yes" if (ratio or 0) > 1.10 else "No",
             "Catches": "slow leaks"},
            {"Detector": "C · Residual (vs forecast)", "Value": f"{rz:+.2f} σ",
             "Threshold": "±3.00 σ", "Fired": "Yes" if abs(rz) > 3 else "No",
             "Catches": "values wrong for the day/season"},
        ]
        st.dataframe(pd.DataFrame(detector_rows), use_container_width=True,
                     hide_index=True)

        with st.expander("XAI — forecast context for this anomaly"):
            if resp.get("forecast_xai"):
                st.write(resp["forecast_xai"]["reason"])
                st.dataframe(pd.DataFrame(resp["forecast_xai"]["top_factors"]),
                             use_container_width=True, hide_index=True)
                st.caption("The anomaly reason explains the alert; SHAP explains "
                           "the expected forecast used by the residual detector.")

        st.caption(f"**{resp['detectors_triggered']} of 3 detectors fired.** "
                   f"Two or more agreeing gives a high-confidence alert "
                   f"(precision 0.91); a single detector goes to the review "
                   f"watch-list (precision 0.50).")

        st.write("**Context — surrounding 45 days**")
        zh = history[history["zone"] == a_zone].sort_values("date")
        window = zh[(zh["date"] >= pd.Timestamp(a_date) - pd.Timedelta(days=30)) &
                    (zh["date"] <= pd.Timestamp(a_date) + pd.Timedelta(days=15))]
        st.line_chart(window.set_index("date")[["consumption"]])
    else:
        st.error(resp["error"])

    st.divider()
    with st.expander("Upload CSV for batch anomaly detection", expanded=False):
        st.caption(
            "Required: zone, date, consumption. Provide at least 29 consecutive "
            "daily rows per zone so the trailing and residual detectors have context."
        )
        sample = load_upload_sample()
        st.download_button(
            "Download sample CSV",
            sample.to_csv(index=False).encode("utf-8"),
            "anomaly_input_sample.csv",
            "text/csv",
            key="anomaly_sample_download",
        )
        anomaly_upload = st.file_uploader(
            "Anomaly input CSV", type=["csv"], key="anomaly_csv_upload"
        )
        if anomaly_upload is not None:
            try:
                uploaded_anomaly = read_upload(anomaly_upload)
            except InferenceError as error:
                st.error(str(error))
            else:
                st.write("**Input preview**")
                st.dataframe(uploaded_anomaly.head(50), use_container_width=True,
                             hide_index=True)
                if st.button("Run uploaded anomaly detection", type="primary",
                             key="run_uploaded_anomaly"):
                    try:
                        result, metrics, warnings = anomaly_csv(uploaded_anomaly)
                    except InferenceError as error:
                        st.error(str(error))
                    except Exception as error:
                        st.error(f"Detection failed: {type(error).__name__}: {error}")
                    else:
                        show_upload_warnings(warnings)
                        alerts = result[result["is_flagged"] == 1]
                        a1, a2, a3, a4 = st.columns(4)
                        a1.metric("Rows scanned", f"{len(result):,}")
                        a2.metric("Alerts", f"{len(alerts):,}")
                        a3.metric("High confidence",
                                  f"{(alerts['confidence'] == 'high').sum():,}")
                        a4.metric("Alert rate", f"{100 * len(alerts) / len(result):.1f}%")

                        if metrics is not None:
                            st.write("**Evaluation from uploaded labels**")
                            e1, e2, e3, e4 = st.columns(4)
                            e1.metric("Precision", f"{metrics['precision']:.3f}")
                            e2.metric("Recall", f"{metrics['recall']:.3f}")
                            e3.metric("F1", f"{metrics['f1']:.3f}")
                            e4.metric("TP / FP / FN",
                                      f"{metrics['tp']} / {metrics['fp']} / {metrics['fn']}")

                        if len(alerts):
                            st.write("**Detected alerts**")
                            st.dataframe(
                                alerts[[
                                    "zone", "date", "consumption",
                                    "expected_consumption", "detected_as",
                                    "severity", "confidence", "recommended_action",
                                    "deviation_pct", "explanation", "xai_top_factors",
                                ]],
                                use_container_width=True,
                                hide_index=True,
                            )
                        else:
                            st.success("No uploaded rows crossed the alert thresholds.")

                        with st.expander("All scored rows", expanded=False):
                            st.dataframe(result, use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download anomaly results",
                            result.to_csv(index=False).encode("utf-8"),
                            "anomaly_results.csv",
                            "text/csv",
                            key="anomaly_results_download",
                        )


# ======================================================================
# TAB 3 — EXPLAINABLE AI
# ======================================================================
with tab_xai:
    st.subheader("Explainable AI (XAI)")
    st.caption(
        "SHAP explains the forecasting model; detector evidence explains anomaly alerts. "
        "Together they show both what the system decided and why."
    )

    flow_left, flow_right = st.columns(2)
    with flow_left:
        st.info("**Demand forecasting**\n\nML regression → prediction → SHAP contributions")
    with flow_right:
        st.info("**Anomaly detection**\n\nThree detectors → anomaly score → reason codes")
    st.markdown("#### Combined explanation → analysis result")

    x1, x2 = st.columns(2)
    with x1:
        xai_zone = st.selectbox("Explain zone", agent.zones, key="xai_zone")
    with x2:
        xai_date = st.date_input(
            "Explain date",
            value=agent.last_date.date(),
            min_value=history["date"].min().date(),
            max_value=agent.last_date.date(),
            key="xai_date",
        )

    selected = history[
        (history["zone"] == xai_zone)
        & (history["date"] == pd.Timestamp(xai_date))
    ]
    if selected.empty:
        st.error(f"No reading exists for {xai_zone} on {xai_date}.")
    else:
        row = selected.iloc[[-1]].copy()
        model_input = agent._make_X(row)
        xai_summary, contribution_table = explain_one(agent.model, model_input)
        actual = float(row["consumption"].iloc[0])
        prediction = float(xai_summary["prediction"])

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Actual", f"{actual:,.0f} L")
        s2.metric("Forecast", f"{prediction:,.0f} L")
        s3.metric("SHAP base value", f"{xai_summary['xai_base_value']:,.0f} L")
        s4.metric("Forecast residual", f"{actual - prediction:+,.0f} L")
        st.info(xai_summary["xai_reason"])

        st.write("**Local SHAP contributions**")
        st.caption(
            "Positive values raise the forecast; negative values lower it. The base value "
            "plus every contribution reconstructs the final prediction."
        )
        top_contributions = contribution_table.head(10).copy()
        st.bar_chart(
            top_contributions.set_index("meaning")[["shap_contribution_liters"]]
        )
        st.dataframe(
            top_contributions.rename(columns={
                "meaning": "Meaning",
                "feature_value": "Input value",
                "shap_contribution_liters": "SHAP contribution (L)",
                "effect": "Effect",
            })[["Meaning", "Input value", "SHAP contribution (L)", "Effect"]],
            use_container_width=True,
            hide_index=True,
        )

        anomaly_reason = agent.handle({
            "task": "detect_anomaly", "zone": xai_zone, "date": str(xai_date)
        })
        st.write("**Anomaly reason**")
        if anomaly_reason["success"]:
            if anomaly_reason["is_anomaly"]:
                st.warning(anomaly_reason["explanation"])
            else:
                st.success(anomaly_reason["explanation"])
            detector_evidence = pd.DataFrame([
                {
                    "Detector": "Spike vs baseline",
                    "Score": f"{anomaly_reason['z_score']:+.2f} σ",
                    "Threshold": "±3.00 σ",
                    "Triggered": abs(anomaly_reason["z_score"]) > 3,
                },
                {
                    "Detector": "Sustained drift",
                    "Score": "n/a" if anomaly_reason["trailing_ratio"] is None
                    else f"{anomaly_reason['trailing_ratio']:.3f}×",
                    "Threshold": "1.100×",
                    "Triggered": (anomaly_reason["trailing_ratio"] or 0) > 1.10,
                },
                {
                    "Detector": "Forecast residual",
                    "Score": f"{anomaly_reason['residual_z']:+.2f} σ",
                    "Threshold": "±3.00 σ",
                    "Triggered": abs(anomaly_reason["residual_z"]) > 3,
                },
            ])
            st.dataframe(detector_evidence, use_container_width=True, hide_index=True)
        else:
            st.error(anomaly_reason["error"])

    if forecast_eval and forecast_eval.get("feature_importance"):
        with st.expander("Global model importance", expanded=False):
            global_importance = pd.DataFrame(
                forecast_eval["feature_importance"].items(),
                columns=["Feature", "Relative importance"],
            ).set_index("Feature")
            st.bar_chart(global_importance)
            st.caption(
                "Global permutation importance summarizes the complete test set; local SHAP "
                "above explains one specific forecast."
            )


# ======================================================================
# TAB 4 — EVALUATION
# ======================================================================
with tab_eval:
    st.subheader("Model evaluation")

    if forecast_eval:
        st.write("### Forecasting")
        n = forecast_eval.get("on_normal_rows", {})
        a = forecast_eval.get("test", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy (normal days)", f"{100 - n.get('mape_pct', 0):.1f}%",
                  help="100% − MAPE. Regression has no 'accuracy' as such; "
                       "the underlying metric is MAPE.")
        c2.metric("R² (normal days)", f"{n.get('r2', 0):.3f}")
        c3.metric("MAE", f"{n.get('mae', 0):,.0f} L")
        c4.metric("MAPE", f"{n.get('mape_pct', 0):.1f}%")

        st.caption(f"Including the injected anomalies, R² falls to "
                   f"{a.get('r2', 0):.3f} / MAPE {a.get('mape_pct', 0):.1f}% — "
                   f"those 24 rows are 6.6% of the test set but hold 48% of its "
                   f"variance. A model trained on normal behaviour cannot predict "
                   f"a burst pipe, and should not.")

        st.write("**Compared against naive baselines** (all test days)")
        bl = pd.DataFrame([
            {"Predictor": "Mean only",
             "R²": forecast_eval.get("baseline_mean", {}).get("r2")},
            {"Predictor": "Naive: repeat yesterday",
             "R²": forecast_eval.get("baseline_lag", {}).get("r2")},
            {"Predictor": "Naive: same day last week",
             "R²": forecast_eval.get("baseline_lag7", {}).get("r2")},
            {"Predictor": "Our model", "R²": a.get("r2")},
        ])
        st.dataframe(bl, use_container_width=True, hide_index=True)

        st.write("**Training health**")
        h1, h2, h3 = st.columns(3)
        h1.metric("Overfitting gap", f"{forecast_eval.get('overfitting_gap_normal', 0):.3f}",
                  help="Train R² minus normal-day test R². Under 0.10 is healthy.")
        cv = forecast_eval.get("cv", {})
        h2.metric("CV R² (folds 2–5)", f"{cv.get('mean_excl_fold1', 0):.3f}",
                  help=f"std {cv.get('std_excl_fold1', 0):.3f}")
        fair = forecast_eval.get("fairness", {})
        h3.metric("Fairness gap", f"{fair.get('mape_gap_pp', 0):.1f} pp",
                  help="Difference in MAPE between best- and worst-served zone")

        pz = forecast_eval.get("per_zone_normal") or forecast_eval.get("per_zone", {})
        if pz:
            st.write("**Per-zone performance** (normal days — fairness check)")
            st.dataframe(pd.DataFrame([
                {"Zone": k, "n": v.get("n"), "MAE (L)": v.get("mae"),
                 "R²": v.get("r2"), "MAPE": f"{v.get('mape_pct')}%"}
                for k, v in pz.items()]), use_container_width=True, hide_index=True)

    if anomaly_eval:
        st.divider()
        st.write("### Anomaly detection")
        dl = anomaly_eval.get("day_level", {})
        rows = [{"Detector": k, "Precision": v["precision"], "Recall": v["recall"],
                 "F1": v["f1"], "False alarm rate": f"{v['false_alarm_rate']:.1%}"}
                for k, v in dl.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        ev = anomaly_eval.get("event_level", {})
        tiers = anomaly_eval.get("confidence_tiers", {})
        e1, e2, e3 = st.columns(3)
        e1.metric("Events detected", f"{ev.get('caught')}/{ev.get('total')}")
        if tiers:
            e2.metric("High-conf precision",
                      f"{tiers.get('high', {}).get('precision', 0):.2f}",
                      help="Alerts where 2+ detectors agree — dispatch on these")
            e3.metric("Review-tier precision",
                      f"{tiers.get('review', {}).get('precision', 0):.2f}",
                      help="Single-detector alerts — watch-list")

        bt = anomaly_eval.get("by_type", {})
        if bt:
            st.write("**Recall by anomaly type**")
            st.dataframe(pd.DataFrame([
                {"Type": k, "Days": v.get("total_days"),
                 "Caught (combined)":
                     v.get("COMBINED (any detector)", {}).get("caught"),
                 "Recall": v.get("COMBINED (any detector)", {}).get("recall")}
                for k, v in bt.items()]), use_container_width=True, hide_index=True)
            st.warning("**Known limitation:** the z-score detector catches every "
                       "sudden event but is structurally blind to slow leaks — an "
                       "18% sustained rise never breaches 3σ on any single day. "
                       "The trailing-median detector recovers them, typically a "
                       "few days into the event.")

    if os.path.isdir(FIG_DIR):
        st.divider()
        st.write("### Figures")
        figs = sorted(f for f in os.listdir(FIG_DIR) if f.endswith(".png"))
        pick = st.selectbox("Figure", figs)
        st.image(os.path.join(FIG_DIR, pick), use_container_width=True)


# ======================================================================
# TAB 4 — DATA
# ======================================================================
with tab_data:
    st.subheader("Underlying data")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Rows", f"{len(history):,}")
    d2.metric("Zones", len(agent.zones))
    d3.metric("Days", history["date"].nunique())
    d4.metric("Range", f"{history['date'].min().date()} → "
                       f"{history['date'].max().date()}")

    view_zone = st.multiselect("Filter zones", agent.zones, default=agent.zones)
    filtered = history[history["zone"].isin(view_zone)]

    st.write("**Consumption over time**")
    pivot = filtered.pivot_table(index="date", columns="zone", values="consumption")
    st.line_chart(pivot)

    if "rainfall_mm" in filtered.columns:
        st.write("**Rainfall**")
        st.line_chart(filtered.pivot_table(index="date", columns="zone",
                                           values="rainfall_mm"))

    st.write("**Table**")
    st.dataframe(filtered.tail(300), use_container_width=True, hide_index=True)
    st.download_button("Download filtered CSV",
                       filtered.to_csv(index=False).encode(),
                       "water_data.csv", "text/csv")


# ======================================================================
# TAB 5 — API INSPECTOR
# ======================================================================
with tab_api:
    st.subheader("API inspector")
    st.caption("The exact request/response contract the Router Agent uses. "
               "Edit the JSON and send it.")

    samples = {
        "forecast": {"task": "forecast", "zone": "Central",
                     "date": str((agent.last_date + pd.Timedelta(days=1)).date())},
        "detect_anomaly": {"task": "detect_anomaly", "zone": "Central",
                           "date": str(agent.last_date.date())},
        "forecast_batch": {"task": "forecast_batch",
                           "date": str((agent.last_date + pd.Timedelta(days=1)).date())},
        "health_check": {"task": "health_check"},
        "bad zone (rejected)": {"task": "forecast", "zone": "Atlantis",
                                "date": "2024-01-01"},
        "injection attempt (rejected)": {"task": "forecast",
                                         "zone": "'; DROP TABLE zones;--",
                                         "date": "2024-01-01"},
        "bad date format (rejected)": {"task": "forecast", "zone": "Central",
                                       "date": "01-01-2024"},
    }
    choice = st.selectbox("Sample request", list(samples.keys()))
    payload = st.text_area("Request JSON", json.dumps(samples[choice], indent=2),
                           height=140)

    if st.button("Send request", type="primary"):
        try:
            req = json.loads(payload)
        except json.JSONDecodeError as e:
            st.error(f"Malformed JSON: {e}")
        else:
            out = agent.handle(req)
            if out.get("success"):
                st.success("200 OK")
            else:
                st.error(f"400 Bad Request · {out.get('error_type')}")
            st.json(out)

    st.divider()
    st.write("**Equivalent HTTP call**")
    st.code("python engine.py --serve 8000\n\n"
            "curl -X POST http://localhost:8000/ \\\n"
            "  -H 'Content-Type: application/json' \\\n"
            f"  -d '{json.dumps(samples['forecast'])}'", language="bash")

    st.write("**Security controls applied to every request**")
    st.dataframe(pd.DataFrame([
        {"Control": "Zone whitelist + regex", "Blocks": "injection, unknown zones"},
        {"Control": "Strict %Y-%m-%d parsing", "Blocks": "ambiguous/locale dates"},
        {"Control": "Task whitelist", "Blocks": "undefined operations"},
        {"Control": "10 KB body limit", "Blocks": "oversized payloads"},
        {"Control": "Structured errors", "Blocks": "stack-trace leakage"},
        {"Control": "14-day horizon guard", "Blocks": "unvalidated long forecasts"},
    ]), use_container_width=True, hide_index=True)
