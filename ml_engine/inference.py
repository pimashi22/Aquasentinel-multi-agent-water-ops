"""Reusable CSV inference helpers for the forecasting and anomaly UI.

The training scripts remain standalone.  This module only loads their saved
artifacts and applies the same causal feature definitions to user-supplied
CSV data.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

try:  # package import from project root
    from .xai import explain_feature_matrix
except ImportError:  # direct execution from inside ml_engine/
    from xai import explain_feature_matrix


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
MODEL_PATH = os.path.join(THIS_DIR, "model.pkl")
BASELINES_PATH = os.path.join(THIS_DIR, "zone_baselines.json")
TRAIN_PATH = os.path.join(ROOT_DIR, "data", "processed", "train.csv")
ANOMALY_REPORT_PATH = os.path.join(ROOT_DIR, "reports", "anomaly_evaluation.json")

Z_THRESHOLD = 3.0
DRIFT_RATIO = 1.10
DRIFT_WINDOW = 21
DRIFT_GAP = 8
DRIFT_SUSTAIN = (3, 4)
RESIDUAL_SIGMA = 3.0
MAX_UPLOAD_ROWS = 10_000

XAI_COLUMNS = [
    "xai_base_value",
    "xai_top_factors",
    "xai_reason",
    "xai_feature_1",
    "xai_contribution_1",
    "xai_feature_2",
    "xai_contribution_2",
    "xai_feature_3",
    "xai_contribution_3",
]

CLIP_COLS = [
    "consumption_lag_1",
    "consumption_lag_2",
    "consumption_lag_7",
    "lag1_dev",
    "lag1_over_28",
]

ALIASES = {
    "zone": ["zone", "region", "area", "district", "location"],
    "date": ["date", "timestamp", "time", "day"],
    "consumption": ["consumption", "usage", "liters", "litres", "demand", "flow"],
    "rainfall_mm": ["rainfall_mm", "rainfall", "precipitation", "rain_mm", "rain"],
    "reservoir_pct_full": [
        "reservoir_pct_full",
        "pct_full",
        "reservoir_level",
        "tank_level",
    ],
}


class InferenceError(ValueError):
    """A user-facing validation failure."""


def _find_column(columns: list[str], patterns: list[str]) -> str | None:
    lowered = {str(column).strip().lower(): column for column in columns}
    for pattern in patterns:
        if pattern in lowered:
            return lowered[pattern]
    for pattern in patterns:
        for lowered_name, original in lowered.items():
            if pattern in lowered_name:
                return original
    return None


@lru_cache(maxsize=1)
def load_model_bundle() -> dict:
    if not os.path.exists(MODEL_PATH):
        raise InferenceError("Trained model not found. Run 03_train_forecast.py first.")
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_baselines() -> dict:
    if not os.path.exists(BASELINES_PATH):
        raise InferenceError("Zone baselines not found. Run 04_anomaly_detection.py first.")
    with open(BASELINES_PATH, encoding="utf-8") as file:
        return json.load(file)


@lru_cache(maxsize=1)
def load_residual_std() -> float:
    if not os.path.exists(ANOMALY_REPORT_PATH):
        raise InferenceError(
            "Residual calibration not found. Run 04_anomaly_detection.py first."
        )
    with open(ANOMALY_REPORT_PATH, encoding="utf-8") as file:
        report = json.load(file)
    value = float(report.get("residual_std_holdout", 0))
    if value <= 0:
        raise InferenceError("The saved residual calibration is invalid.")
    return value


@lru_cache(maxsize=1)
def load_clip_bounds() -> dict:
    if not os.path.exists(TRAIN_PATH):
        raise InferenceError("Processed training data not found. Run 02_preprocess.py first.")
    train = pd.read_csv(TRAIN_PATH)
    available = [column for column in CLIP_COLS if column in train.columns]
    bounds: dict[str, dict] = {}
    for zone, group in train.groupby("zone"):
        bounds[str(zone)] = {
            column: {
                "lo": float(group[column].quantile(0.01)),
                "hi": float(group[column].quantile(0.99)),
            }
            for column in available
        }
    return bounds


def known_zones() -> list[str]:
    return sorted(load_baselines())


def prepare_upload(frame: pd.DataFrame, *, require_consumption: bool) -> tuple[pd.DataFrame, list[str]]:
    """Normalize common column aliases and validate a raw upload."""
    if frame.empty:
        raise InferenceError("The uploaded CSV is empty.")
    if len(frame) > MAX_UPLOAD_ROWS:
        raise InferenceError(
            f"The CSV contains {len(frame):,} rows; the interactive XAI limit is "
            f"{MAX_UPLOAD_ROWS:,} rows per upload."
        )

    columns = [str(column).strip() for column in frame.columns]
    frame = frame.copy()
    frame.columns = columns
    selected: dict[str, str] = {}
    for canonical, patterns in ALIASES.items():
        match = _find_column(columns, patterns)
        if match is not None:
            selected[canonical] = match

    missing = [column for column in ("zone", "date", "consumption") if column not in selected]
    if missing:
        raise InferenceError(
            "Missing required column(s): "
            + ", ".join(missing)
            + ". Accepted aliases are shown in the CSV guide."
        )

    raw_consumption = frame[selected["consumption"]]
    numeric_consumption = pd.to_numeric(raw_consumption, errors="coerce")
    nonblank_consumption = raw_consumption.notna() & raw_consumption.astype(str).str.strip().ne("")
    invalid_consumption = numeric_consumption.isna() & nonblank_consumption
    if invalid_consumption.any():
        raise InferenceError(
            f"{int(invalid_consumption.sum())} row(s) contain non-numeric consumption."
        )

    out = pd.DataFrame(
        {
            "zone": frame[selected["zone"]].astype("string").str.strip(),
            "date": pd.to_datetime(frame[selected["date"]], errors="coerce"),
            "consumption": numeric_consumption,
        }
    )
    for optional in ("rainfall_mm", "reservoir_pct_full"):
        if optional in selected:
            out[optional] = pd.to_numeric(frame[selected[optional]], errors="coerce")
        else:
            out[optional] = np.nan

    for label in ("is_anomaly", "anomaly_type", "anomaly_event_id"):
        match = _find_column(columns, [label])
        if match is not None:
            out[label] = frame[match]

    if out["zone"].isna().any() or (out["zone"] == "").any():
        raise InferenceError("Every row must contain a zone.")
    if out["date"].isna().any():
        bad_count = int(out["date"].isna().sum())
        raise InferenceError(f"{bad_count} row(s) contain an invalid date.")

    canonical = {zone.casefold(): zone for zone in known_zones()}
    unknown = sorted({zone for zone in out["zone"].astype(str) if zone.casefold() not in canonical})
    if unknown:
        raise InferenceError(
            "Unknown zone(s): "
            + ", ".join(unknown)
            + ". This model supports: "
            + ", ".join(known_zones())
            + "."
        )
    out["zone"] = out["zone"].astype(str).map(lambda zone: canonical[zone.casefold()])

    if out.duplicated(["zone", "date"]).any():
        duplicate_count = int(out.duplicated(["zone", "date"], keep=False).sum())
        raise InferenceError(f"Found {duplicate_count} rows with duplicate zone/date keys.")

    out = out.sort_values(["zone", "date"]).reset_index(drop=True)
    if (out["consumption"].dropna() < 0).any():
        raise InferenceError("Consumption cannot be negative.")
    if require_consumption and out["consumption"].isna().any():
        raise InferenceError("Anomaly detection requires consumption on every row.")

    if not require_consumption:
        for zone, group in out.groupby("zone", sort=False):
            missing_positions = np.flatnonzero(group["consumption"].isna().to_numpy())
            if len(missing_positions) > 1 or (
                len(missing_positions) == 1 and missing_positions[0] != len(group) - 1
            ):
                raise InferenceError(
                    f"{zone}: consumption may be blank only on the final row, "
                    "representing the next day to forecast."
                )
            if group["consumption"].notna().sum() < 2:
                raise InferenceError(f"{zone}: provide at least two historical consumption rows.")

    warnings: list[str] = []
    for optional, description in (
        ("rainfall_mm", "rainfall"),
        ("reservoir_pct_full", "reservoir level"),
    ):
        if out[optional].isna().all():
            warnings.append(
                f"No {description} column was found. Predictions will use missing values for that signal."
            )

    short_zones = [zone for zone, group in out.groupby("zone") if len(group) < 29]
    if short_zones:
        warnings.append(
            "Fewer than 29 rows were supplied for "
            + ", ".join(short_zones)
            + "; early forecasts and the drift detector have limited history."
        )

    gapped_zones: list[str] = []
    for zone, group in out.groupby("zone"):
        gaps = group["date"].sort_values().diff().dropna().dt.days
        if len(gaps) and (gaps != 1).any():
            gapped_zones.append(zone)
    if gapped_zones:
        warnings.append(
            "Non-daily date gaps were found for "
            + ", ".join(gapped_zones)
            + "; lag features use the previous CSV row, not an interpolated calendar day."
        )

    return out, warnings


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create features using only observations before the row being scored."""
    out = frame.sort_values(["zone", "date"]).copy()
    out["day_of_week"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    day_of_year = out["date"].dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    consumption = out.groupby("zone", sort=False)["consumption"]
    out["consumption_lag_1"] = consumption.shift(1)
    out["consumption_lag_2"] = consumption.shift(2)
    out["consumption_lag_7"] = consumption.shift(7)
    out["consumption_rolling_7"] = consumption.transform(
        lambda values: values.shift(1).rolling(7, min_periods=1).mean()
    )
    out["consumption_rolling_28"] = consumption.transform(
        lambda values: values.shift(1).rolling(28, min_periods=5).mean()
    )
    out["consumption_rolling_std_7"] = consumption.transform(
        lambda values: values.shift(1).rolling(7, min_periods=2).std()
    )
    out["lag1_dev"] = out["consumption_lag_1"] / out["consumption_rolling_7"]
    out["lag1_over_28"] = out["consumption_lag_1"] / out["consumption_rolling_28"]
    out["lag_momentum"] = out["consumption_lag_1"] - out["consumption_lag_2"]

    rainfall = out.groupby("zone", sort=False)["rainfall_mm"]
    out["rainfall_lag_1"] = rainfall.shift(1)
    out["rainfall_rolling_7"] = rainfall.transform(
        lambda values: values.shift(1).rolling(7, min_periods=1).sum()
    )
    out["reservoir_lag_1"] = out.groupby("zone", sort=False)[
        "reservoir_pct_full"
    ].shift(1)

    bounds = load_clip_bounds()
    for column in CLIP_COLS:
        if column not in out.columns:
            continue
        for zone, index in out.groupby("zone", sort=False).groups.items():
            if column in bounds[zone]:
                limit = bounds[zone][column]
                out.loc[index, column] = out.loc[index, column].clip(
                    limit["lo"], limit["hi"]
                )

    return out.replace([np.inf, -np.inf], np.nan)


def _predict_engineered(engineered: pd.DataFrame) -> pd.DataFrame:
    bundle = load_model_bundle()
    eligible = engineered["consumption_lag_1"].notna()
    engineered = engineered.copy()
    engineered["predicted_consumption"] = np.nan
    if not eligible.any():
        return engineered

    score_rows = engineered.loc[eligible]
    features = pd.concat(
        [
            score_rows[bundle["base_features"]].reset_index(drop=True),
            pd.get_dummies(score_rows["zone"].reset_index(drop=True), prefix="zone"),
        ],
        axis=1,
    ).reindex(columns=bundle["feature_columns"], fill_value=0)
    predictions = bundle["model"].predict(features)
    engineered.loc[eligible, "predicted_consumption"] = predictions
    explanations = explain_feature_matrix(bundle["model"], features, predictions)
    for column in XAI_COLUMNS:
        engineered[column] = (
            np.nan if column == "xai_base_value" or "contribution" in column else None
        )
        engineered.loc[eligible, column] = explanations[column].to_numpy()
    return engineered


def forecast_csv(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict, list[str]]:
    prepared, warnings = prepare_upload(frame, require_consumption=False)
    scored = _predict_engineered(engineer_features(prepared))
    output_columns = [
        "zone", "date", "consumption", "predicted_consumption", *XAI_COLUMNS
    ]
    output = scored[output_columns].copy()
    output = output.rename(columns={"consumption": "actual_consumption"})
    output["row_type"] = np.where(output["actual_consumption"].isna(), "future", "historical")
    output["error"] = output["actual_consumption"] - output["predicted_consumption"]
    output["absolute_error"] = output["error"].abs()
    output["ape_pct"] = np.where(
        output["actual_consumption"].notna() & (output["actual_consumption"] != 0),
        output["absolute_error"] / output["actual_consumption"] * 100,
        np.nan,
    )
    output = output[output["predicted_consumption"].notna()].reset_index(drop=True)
    if output.empty:
        raise InferenceError("Not enough history to create a forecast. Add earlier rows per zone.")

    evaluated = output[output["actual_consumption"].notna()]
    metrics: dict[str, float | int | None] = {"evaluated_rows": len(evaluated)}
    if len(evaluated):
        errors = evaluated["error"].to_numpy()
        actual = evaluated["actual_consumption"].to_numpy()
        metrics["mae"] = float(np.mean(np.abs(errors)))
        metrics["rmse"] = float(np.sqrt(np.mean(errors**2)))
        nonzero = actual != 0
        metrics["mape_pct"] = (
            float(np.mean(np.abs(errors[nonzero] / actual[nonzero])) * 100)
            if nonzero.any()
            else None
        )
        denominator = float(np.sum((actual - actual.mean()) ** 2))
        metrics["r2"] = (
            float(1 - np.sum(errors**2) / denominator) if denominator > 0 else None
        )
    else:
        metrics.update({"mae": None, "rmse": None, "mape_pct": None, "r2": None})

    numeric = output.select_dtypes(include="number").columns
    output[numeric] = output[numeric].round(2)
    return output, metrics, warnings


def _confusion(y_true: pd.Series, y_pred: pd.Series) -> dict:
    truth = y_true.astype(int).to_numpy()
    prediction = y_pred.astype(int).to_numpy()
    tp = int(((prediction == 1) & (truth == 1)).sum())
    fp = int(((prediction == 1) & (truth == 0)).sum())
    fn = int(((prediction == 0) & (truth == 1)).sum())
    tn = int(((prediction == 0) & (truth == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def anomaly_csv(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict | None, list[str]]:
    prepared, warnings = prepare_upload(frame, require_consumption=True)
    scored = _predict_engineered(engineer_features(prepared))
    baselines = load_baselines()

    scored["baseline_mean"] = scored["zone"].map(lambda zone: baselines[zone]["mean"])
    scored["baseline_std"] = scored["zone"].map(lambda zone: baselines[zone]["std"])
    scored["z_score"] = (
        scored["consumption"] - scored["baseline_mean"]
    ) / scored["baseline_std"]

    trailing_parts = []
    for _, group in scored.groupby("zone", sort=False):
        values = group["consumption"]
        reference = values.shift(DRIFT_GAP).rolling(DRIFT_WINDOW, min_periods=10).median()
        trailing_parts.append(pd.Series(reference.to_numpy(), index=group.index))
    scored["trailing_reference"] = pd.concat(trailing_parts).sort_index()
    scored["trailing_ratio"] = scored["consumption"] / scored["trailing_reference"]

    scored["flag_spike"] = (scored["z_score"].abs() > Z_THRESHOLD).astype(int)
    drift = pd.Series(0, index=scored.index, dtype=int)
    need, window = DRIFT_SUSTAIN
    for _, group in scored.groupby("zone", sort=False):
        index = group.sort_values("date").index
        elevated = (scored.loc[index, "trailing_ratio"] > DRIFT_RATIO).astype(int)
        drift.loc[index] = (
            elevated.rolling(window, min_periods=need).sum() >= need
        ).fillna(False).astype(int)
    scored["flag_drift"] = drift

    residual_std = load_residual_std()
    scored["residual_z"] = (
        scored["consumption"] - scored["predicted_consumption"]
    ) / residual_std
    scored["flag_residual"] = (
        scored["residual_z"].abs() > RESIDUAL_SIGMA
    ).fillna(False).astype(int)
    scored["detectors_triggered"] = (
        scored["flag_spike"] + scored["flag_drift"] + scored["flag_residual"]
    )
    scored["is_flagged"] = (
        scored["flag_spike"] | scored["flag_drift"] | scored["flag_residual"]
    ).astype(int)
    scored["confidence"] = np.where(
        scored["detectors_triggered"] >= 2,
        "high",
        np.where(scored["detectors_triggered"] == 1, "review", "none"),
    )
    scored["recommended_action"] = np.where(
        scored["confidence"] == "high",
        "dispatch_crew",
        np.where(scored["confidence"] == "review", "add_to_watchlist", "none"),
    )

    def classify(row: pd.Series) -> str:
        if row["flag_spike"]:
            return "sudden_spike" if row["z_score"] > 0 else "sudden_drop"
        if row["flag_drift"]:
            return "sustained_drift"
        if row["flag_residual"]:
            return "unexpected_for_context"
        return "normal"

    scored["detected_as"] = scored.apply(classify, axis=1)
    scored["severity"] = np.select(
        [
            scored["is_flagged"] == 0,
            scored["z_score"].abs() > 4,
            scored["z_score"].abs() > 3,
        ],
        ["none", "high", "medium"],
        default="low",
    )
    scored["expected_consumption"] = scored["predicted_consumption"].fillna(
        scored["baseline_mean"]
    )
    scored["deviation_pct"] = (
        (scored["consumption"] - scored["expected_consumption"])
        / scored["expected_consumption"]
        * 100
    )

    def explain(row: pd.Series) -> str:
        if row["detected_as"] == "sudden_spike":
            return "Consumption is far above this zone's trained baseline."
        if row["detected_as"] == "sudden_drop":
            return "Consumption is far below this zone's trained baseline."
        if row["detected_as"] == "sustained_drift":
            return "Consumption has remained above its trailing reference."
        if row["detected_as"] == "unexpected_for_context":
            return "Consumption differs strongly from the one-day forecast."
        return "No detector crossed its alert threshold."

    scored["explanation"] = scored.apply(explain, axis=1)
    output_columns = [
        "zone",
        "date",
        "consumption",
        "expected_consumption",
        "is_flagged",
        "detected_as",
        "severity",
        "confidence",
        "detectors_triggered",
        "recommended_action",
        "z_score",
        "trailing_ratio",
        "residual_z",
        "deviation_pct",
        "flag_spike",
        "flag_drift",
        "flag_residual",
        "explanation",
        *XAI_COLUMNS,
    ]
    for label in ("is_anomaly", "anomaly_type", "anomaly_event_id"):
        if label in scored.columns:
            output_columns.append(label)
    output = scored[output_columns].copy()

    evaluation = None
    if "is_anomaly" in output.columns:
        labels = pd.to_numeric(output["is_anomaly"], errors="coerce")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            warnings.append("The is_anomaly column was ignored because it must contain only 0 or 1.")
        else:
            evaluation = _confusion(labels, output["is_flagged"])

    numeric = output.select_dtypes(include="number").columns
    output[numeric] = output[numeric].round(2)
    return output, evaluation, warnings
