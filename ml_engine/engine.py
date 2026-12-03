"""
engine.py
=================
STAGE 5 — The callable Analysis Agent.

Stages 01–04 are offline experiments. THIS file is the deliverable: the
component the Router Agent (Person D) actually talks to.

It loads the trained artefacts once at start-up and answers two task types:

    {"task": "forecast",        "zone": "Central", "date": "2024-01-01"}
    {"task": "detect_anomaly",  "zone": "South",   "date": "2023-12-14"}

plus two extras the Summarizer Agent (Person C) will want:

    {"task": "forecast_batch",  "date": "2024-01-01"}          # all zones
    {"task": "health_check"}                                    # readiness probe

DESIGN NOTES FOR THE VIVA
-------------------------
* Loads model.pkl and zone_baselines.json ONCE, not per request. Reloading a
  300-tree model on every call would make the agent unusably slow.
* Every response carries an `explanation` string in plain English. Person C's
  Alert and Summarizer Agents consume that field directly, and it satisfies
  the explainability requirement — an operator can always ask "why?".
* Every response carries `success`. Failures return a structured error rather
  than raising, so one bad request cannot crash the Router's event loop.
* INPUT SANITISATION runs on every request (see `_validate`). Zone names are
  checked against a whitelist and dates are parsed strictly, because the
  public complaint interface eventually feeds this same agent.

Run as a library:
    from ml_engine import AnalysisAgent
    agent = AnalysisAgent()
    agent.handle({"task": "forecast", "zone": "Central", "date": "2024-01-01"})

Run as a demo:
    python engine.py

Run as an HTTP service (for the MCP / REST layer):
    python engine.py --serve 8000
"""

import os
import re
import sys
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

try:  # package import from project root
    from .xai import explain_feature_matrix, feature_label
except ImportError:  # direct execution from inside ml_engine/
    from xai import explain_feature_matrix, feature_label

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(THIS_DIR, "..", "data", "processed")
MODEL_PATH = os.path.join(THIS_DIR, "model.pkl")
BASELINES_PATH = os.path.join(THIS_DIR, "zone_baselines.json")

Z_THRESHOLD = 3.0
DRIFT_RATIO = 1.10
DRIFT_WINDOW = 21
DRIFT_GAP = 8
RESIDUAL_SIGMA = 3.0

# Input sanitisation: zone names must look like plain words. Anything with
# punctuation, path separators or SQL/script fragments is rejected outright.
SAFE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9 _-]{0,31}$")
MAX_HORIZON_DAYS = 14


class AgentError(Exception):
    """Raised for bad requests; converted to a structured error response."""


class AnalysisAgent:
    """Stateless request handler over pre-trained artefacts."""

    VERSION = "1.1.0"
    AGENT_NAME = "analysis_agent"

    def __init__(self, verbose=True):
        missing = [p for p in (MODEL_PATH, BASELINES_PATH) if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                "Missing artefacts: " + ", ".join(os.path.basename(m) for m in missing)
                + ". Run 03_train_forecast.py and 04_anomaly_detection.py first.")

        bundle = joblib.load(MODEL_PATH)
        self.model = bundle["model"]
        self.feature_columns = bundle["feature_columns"]
        self.base_features = bundle["base_features"]

        with open(BASELINES_PATH) as f:
            self.baselines = json.load(f)

        # History is needed to build lag features for any requested date and to
        # compute the trailing-median reference used by the drift detector.
        self.history = pd.read_csv(
            os.path.join(PROCESSED_DIR, "cleaned.csv"), parse_dates=["date"]
        ).sort_values(["zone", "date"]).reset_index(drop=True)

        self.zones = sorted(self.history["zone"].unique())
        self.last_date = self.history["date"].max()

        # residual scale for detector C, measured on data the model didn't fit
        self.residual_std = self._calibrate_residual_std()

        if verbose:
            print(f"[{self.AGENT_NAME} v{self.VERSION}] ready — "
                  f"{len(self.zones)} zones, history to {self.last_date.date()}")

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _calibrate_residual_std(self) -> float:
        """Honest residual scale from the final 15% of history."""
        parts = []
        for _, g in self.history.groupby("zone"):
            g = g.sort_values("date")
            parts.append(g.iloc[int(len(g) * 0.85):])
        hold = pd.concat(parts)
        preds = self.model.predict(self._make_X(hold))
        return float(np.std(hold["consumption"].values - preds)) or 1e-6

    def _make_X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.concat([
            df[self.base_features].reset_index(drop=True),
            pd.get_dummies(df["zone"].reset_index(drop=True), prefix="zone"),
        ], axis=1)
        return X.reindex(columns=self.feature_columns, fill_value=0)

    def _validate(self, request: dict) -> dict:
        """Sanitise and normalise an incoming request."""
        if not isinstance(request, dict):
            raise AgentError("Request must be a JSON object.")

        task = request.get("task")
        if task not in {"forecast", "detect_anomaly", "forecast_batch", "health_check"}:
            raise AgentError(f"Unknown task '{task}'. Valid: forecast, "
                             f"detect_anomaly, forecast_batch, health_check.")

        clean = {"task": task}

        if task in {"forecast", "detect_anomaly"}:
            zone = request.get("zone")
            if not isinstance(zone, str) or not SAFE_NAME.match(zone.strip()):
                raise AgentError("Invalid 'zone': must be a plain alphanumeric name.")
            zone = zone.strip()
            if zone not in self.zones:
                raise AgentError(f"Unknown zone '{zone}'. Known: {self.zones}")
            clean["zone"] = zone

        if task in {"forecast", "detect_anomaly", "forecast_batch"}:
            raw_date = request.get("date")
            if not isinstance(raw_date, str):
                raise AgentError("Missing 'date' (expected YYYY-MM-DD).")
            try:
                date = pd.Timestamp(datetime.strptime(raw_date.strip(), "%Y-%m-%d"))
            except ValueError:
                raise AgentError(f"Invalid date '{raw_date}'. Expected YYYY-MM-DD.")
            clean["date"] = date

        return clean

    def _row_for(self, zone: str, date: pd.Timestamp):
        """Return the feature row for (zone, date), building it if the date is
        in the future. Returns (row, is_future)."""
        zone_hist = self.history[self.history["zone"] == zone].sort_values("date")
        exact = zone_hist[zone_hist["date"] == date]
        if len(exact):
            return exact.iloc[[-1]].copy(), False

        if date <= zone_hist["date"].max():
            raise AgentError(f"No record for {zone} on {date.date()} — gap in history.")

        horizon = (date - zone_hist["date"].max()).days
        if horizon > MAX_HORIZON_DAYS:
            raise AgentError(
                f"Requested date is {horizon} days beyond available history. "
                f"This model forecasts one day ahead; accuracy is not validated "
                f"beyond {MAX_HORIZON_DAYS} days.")

        # Build a future row by rolling the most recent known values forward.
        # Beyond one day this compounds its own predictions, so confidence is
        # downgraded accordingly in `_confidence`.
        row = zone_hist.iloc[[-1]].copy()
        row["date"] = date
        row["day_of_week"] = date.dayofweek
        row["month"] = date.month
        row["is_weekend"] = int(date.dayofweek >= 5)
        row["doy_sin"] = np.sin(2 * np.pi * date.dayofyear / 365.25)
        row["doy_cos"] = np.cos(2 * np.pi * date.dayofyear / 365.25)
        return row, True

    def _confidence(self, zone: str, horizon: int) -> str:
        if horizon > 3:
            return "low"
        if horizon > 1:
            return "medium"
        return "high"

    def _top_factors(self, k=3):
        return ["consumption_lag_1", "consumption_rolling_28", "day_of_week"][:k]

    def _explain_forecast(self, row: pd.DataFrame, prediction: float) -> dict:
        """Local SHAP explanation in JSON-safe values for Router/UI consumers."""
        features = self._make_X(row)
        explained = explain_feature_matrix(
            self.model, features, np.array([prediction]), top_k=3
        ).iloc[0]
        factors = []
        for rank in range(1, 4):
            name = str(explained[f"xai_feature_{rank}"])
            contribution = float(explained[f"xai_contribution_{rank}"])
            factors.append({
                "feature": name,
                "meaning": feature_label(name),
                "contribution_liters": round(contribution, 1),
                "effect": "raises_forecast" if contribution >= 0 else "lowers_forecast",
            })
        return {
            "method": "SHAP TreeExplainer",
            "base_value_liters": round(float(explained["xai_base_value"]), 1),
            "top_factors": factors,
            "reason": str(explained["xai_reason"]),
        }

    # ------------------------------------------------------------------
    # tasks
    # ------------------------------------------------------------------
    def forecast(self, zone: str, date: pd.Timestamp) -> dict:
        row, is_future = self._row_for(zone, date)
        pred = float(self.model.predict(self._make_X(row))[0])
        xai = self._explain_forecast(row, pred)
        horizon = max(0, (date - self.last_date).days)
        base = self.baselines[zone]
        pct_vs_normal = (pred - base["mean"]) / base["mean"] * 100

        direction = "above" if pct_vs_normal >= 0 else "below"
        return {
            "success": True,
            "agent": self.AGENT_NAME,
            "task": "forecast",
            "zone": zone,
            "date": str(date.date()),
            "predicted_liters": round(pred, 1),
            "zone_normal_liters": round(base["mean"], 1),
            "pct_vs_normal": round(pct_vs_normal, 1),
            "confidence": self._confidence(zone, horizon),
            "horizon_days": horizon,
            "top_factors": [factor["feature"] for factor in xai["top_factors"]],
            "xai": xai,
            "xai_reason": xai["reason"],
            "explanation": (
                f"{zone} is forecast to use {pred:,.0f} litres on "
                f"{date.date()}, {abs(pct_vs_normal):.0f}% {direction} this zone's "
                f"normal of {base['mean']:,.0f} litres. The strongest driver is "
                f"recent consumption, adjusted for day of week and rainfall."
            ),
            "model_version": self.VERSION,
        }

    def detect_anomaly(self, zone: str, date: pd.Timestamp) -> dict:
        zone_hist = self.history[self.history["zone"] == zone].sort_values("date")
        match = zone_hist[zone_hist["date"] == date]
        if not len(match):
            raise AgentError(
                f"No measured reading for {zone} on {date.date()}. Anomaly "
                f"detection needs an ACTUAL reading — it cannot run on a "
                f"forecast. Use task 'forecast' for future dates.")

        row = match.iloc[[-1]].copy()
        actual = float(row["consumption"].iloc[0])
        base = self.baselines[zone]

        # detector A — spike
        z = (actual - base["mean"]) / base["std"]
        flag_spike = abs(z) > Z_THRESHOLD

        # detector B — drift (gapped trailing median)
        upto = zone_hist[zone_hist["date"] < date].tail(DRIFT_GAP + DRIFT_WINDOW)
        window = upto.iloc[:-DRIFT_GAP] if len(upto) > DRIFT_GAP else upto
        reference = float(window["consumption"].median()) if len(window) >= 10 else np.nan
        ratio = actual / reference if reference and not np.isnan(reference) else np.nan
        flag_drift = bool(ratio > DRIFT_RATIO) if not np.isnan(ratio) else False

        # detector C — forecast residual
        expected = float(self.model.predict(self._make_X(row))[0])
        forecast_xai = self._explain_forecast(row, expected)
        residual_z = (actual - expected) / self.residual_std
        flag_residual = abs(residual_z) > RESIDUAL_SIGMA

        n_flags = int(flag_spike) + int(flag_drift) + int(flag_residual)
        is_anomaly = n_flags >= 1
        confidence = "high" if n_flags >= 2 else "review" if n_flags == 1 else "none"

        if flag_spike:
            detected_as = "sudden_spike" if z > 0 else "sudden_drop"
        elif flag_drift:
            detected_as = "sustained_drift"
        elif flag_residual:
            detected_as = "unexpected_for_context"
        else:
            detected_as = "normal"

        severity = ("high" if abs(z) > 4 else "medium" if abs(z) > 3
                    else "low" if is_anomaly else "none")

        if actual == 0:
            explanation = (f"{zone} reported zero consumption on {date.date()} — "
                           f"likely a meter or telemetry fault rather than real usage.")
        elif detected_as == "sudden_spike":
            explanation = (f"{zone} used {actual:,.0f} litres on {date.date()}, "
                           f"{(actual / base['mean'] - 1) * 100:.0f}% above its normal "
                           f"of {base['mean']:,.0f} — consistent with a burst pipe.")
        elif detected_as == "sudden_drop":
            explanation = (f"{zone} used only {actual:,.0f} litres on {date.date()}, "
                           f"{(1 - actual / base['mean']) * 100:.0f}% below normal — "
                           f"consistent with a supply interruption.")
        elif detected_as == "sustained_drift":
            explanation = (f"{zone} has run {(ratio - 1) * 100:.0f}% above its recent "
                           f"trailing normal — consistent with a slow leak, which "
                           f"typically takes several days to confirm.")
        elif detected_as == "unexpected_for_context":
            explanation = (f"{zone} used {actual:,.0f} litres on {date.date()} against "
                           f"a forecast of {expected:,.0f}. The absolute level is not "
                           f"extreme, but it is wrong for this day of week and season.")
        else:
            explanation = (f"{zone} used {actual:,.0f} litres on {date.date()}, within "
                           f"normal range for this zone. No action needed.")

        action = ("dispatch_crew" if confidence == "high"
                  else "add_to_watchlist" if confidence == "review" else "none")

        return {
            "success": True,
            "agent": self.AGENT_NAME,
            "task": "detect_anomaly",
            "zone": zone,
            "date": str(date.date()),
            "is_anomaly": bool(is_anomaly),
            "detected_as": detected_as,
            "severity": severity,
            "confidence": confidence,
            "detectors_triggered": n_flags,
            "recommended_action": action,
            "actual_liters": round(actual, 1),
            "expected_liters": round(expected, 1),
            "zone_normal_liters": round(base["mean"], 1),
            "z_score": round(float(z), 2),
            "trailing_ratio": None if np.isnan(ratio) else round(float(ratio), 3),
            "residual_z": round(float(residual_z), 2),
            "explanation": explanation,
            "forecast_xai": forecast_xai,
            "xai_reason": (
                explanation + " Forecast context: " + forecast_xai["reason"]
            ),
            "model_version": self.VERSION,
        }

    def forecast_batch(self, date: pd.Timestamp) -> dict:
        forecasts, errors = [], []
        for zone in self.zones:
            try:
                forecasts.append(self.forecast(zone, date))
            except AgentError as e:
                errors.append({"zone": zone, "error": str(e)})

        total = sum(f["predicted_liters"] for f in forecasts)
        # the zone furthest from its own normal, in EITHER direction — saying
        # "largest rise" when every zone is below normal reads as a bug
        notable = max(forecasts, key=lambda f: abs(f["pct_vs_normal"])) if forecasts else None
        return {
            "success": True,
            "agent": self.AGENT_NAME,
            "task": "forecast_batch",
            "date": str(date.date()),
            "zone_count": len(forecasts),
            "total_predicted_liters": round(total, 1),
            "forecasts": forecasts,
            "errors": errors,
            "explanation": (
                f"System-wide demand for {date.date()} is forecast at "
                f"{total:,.0f} litres across {len(forecasts)} zones."
                + (f" {notable['zone']} deviates most from its own normal at "
                   f"{notable['pct_vs_normal']:+.0f}%." if notable else "")
            ),
            "model_version": self.VERSION,
        }

    def health_check(self) -> dict:
        return {
            "success": True,
            "agent": self.AGENT_NAME,
            "task": "health_check",
            "status": "ready",
            "model_version": self.VERSION,
            "zones": self.zones,
            "history_end": str(self.last_date.date()),
            "max_forecast_horizon_days": MAX_HORIZON_DAYS,
            "capabilities": ["forecast", "detect_anomaly", "forecast_batch",
                             "health_check"],
            "xai_method": "SHAP TreeExplainer + detector reason codes",
            "explanation": "Analysis Agent is loaded and ready to serve requests.",
        }

    # ------------------------------------------------------------------
    # single entry point — this is what the Router calls
    # ------------------------------------------------------------------
    def handle(self, request: dict) -> dict:
        try:
            clean = self._validate(request)
            task = clean["task"]
            if task == "forecast":
                return self.forecast(clean["zone"], clean["date"])
            if task == "detect_anomaly":
                return self.detect_anomaly(clean["zone"], clean["date"])
            if task == "forecast_batch":
                return self.forecast_batch(clean["date"])
            return self.health_check()
        except AgentError as e:
            return {"success": False, "agent": self.AGENT_NAME,
                    "task": request.get("task") if isinstance(request, dict) else None,
                    "error": str(e), "error_type": "bad_request"}
        except Exception as e:  # never let one request kill the agent
            return {"success": False, "agent": self.AGENT_NAME,
                    "error": f"Internal error: {type(e).__name__}: {e}",
                    "error_type": "internal"}


# ----------------------------------------------------------------------
# Optional HTTP wrapper — gives Person D a REST endpoint with no extra deps
# ----------------------------------------------------------------------
def serve(port=8000):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    agent = AnalysisAgent()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload, code=200):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") in ("", "/health"):
                self._send(agent.health_check())
            else:
                self._send({"success": False, "error": "POST JSON to /"}, 404)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > 10_000:          # crude request-size guard
                    self._send({"success": False, "error": "Request too large"}, 413)
                    return
                body = json.loads(self.rfile.read(length) or "{}")
            except Exception:
                self._send({"success": False, "error": "Malformed JSON"}, 400)
                return
            response = agent.handle(body)
            self._send(response, 200 if response.get("success") else 400)

        def log_message(self, *args):
            pass   # silence per-request console spam

    print(f"Analysis Agent listening on http://localhost:{port}")
    print(f"  GET  /health")
    print(f"  POST /        {{\"task\": \"forecast\", \"zone\": \"Central\", "
          f"\"date\": \"2024-01-01\"}}")
    HTTPServer(("", port), Handler).serve_forever()


# ----------------------------------------------------------------------
def _demo():
    agent = AnalysisAgent()
    last = str(agent.last_date.date())
    next_day = str((agent.last_date + pd.Timedelta(days=1)).date())

    requests = [
        {"task": "health_check"},
        {"task": "forecast", "zone": "Central", "date": next_day},
        {"task": "detect_anomaly", "zone": "Central", "date": last},
        {"task": "forecast_batch", "date": next_day},
        {"task": "forecast", "zone": "Atlantis", "date": next_day},          # bad zone
        {"task": "forecast", "zone": "Central", "date": "01-01-2024"},       # bad date
        {"task": "forecast", "zone": "'; DROP TABLE zones;--", "date": next_day},
        {"task": "predict_lottery", "zone": "Central", "date": next_day},    # bad task
    ]

    for req in requests:
        print("\n" + "-" * 70)
        print("REQUEST :", json.dumps(req))
        resp = agent.handle(req)
        if resp.get("task") == "forecast_batch":
            resp = {k: v for k, v in resp.items() if k != "forecasts"}
            resp["forecasts"] = f"<{len(agent.zones)} zone forecasts omitted>"
        print("RESPONSE:", json.dumps(resp, indent=2)[:900])


if __name__ == "__main__":
    if "--serve" in sys.argv:
        i = sys.argv.index("--serve")
        port = int(sys.argv[i + 1]) if len(sys.argv) > i + 1 else 8000
        serve(port)
    else:
        _demo()
