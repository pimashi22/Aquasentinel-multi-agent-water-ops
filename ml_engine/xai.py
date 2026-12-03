"""SHAP explanations for the saved demand-forecasting model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


FEATURE_LABELS = {
    "consumption_lag_1": "yesterday's consumption",
    "consumption_lag_2": "consumption two days ago",
    "consumption_lag_7": "consumption one week ago",
    "consumption_rolling_7": "7-day demand average",
    "consumption_rolling_28": "28-day demand trend",
    "consumption_rolling_std_7": "recent demand volatility",
    "lag1_dev": "yesterday versus the 7-day average",
    "lag1_over_28": "yesterday versus the 28-day average",
    "lag_momentum": "recent demand momentum",
    "day_of_week": "day of week",
    "month": "month",
    "is_weekend": "weekend pattern",
    "doy_sin": "annual seasonality",
    "doy_cos": "annual seasonality",
    "rainfall_mm": "today's rainfall",
    "rainfall_lag_1": "yesterday's rainfall",
    "rainfall_rolling_7": "recent rainfall",
    "reservoir_lag_1": "recent reservoir level",
}

_EXPLAINERS: dict[int, shap.TreeExplainer] = {}


def feature_label(name: str) -> str:
    if name.startswith("zone_"):
        return f"zone is {name.removeprefix('zone_')}"
    return FEATURE_LABELS.get(name, name.replace("_", " "))


def _explainer(model) -> shap.TreeExplainer:
    key = id(model)
    if key not in _EXPLAINERS:
        _EXPLAINERS[key] = shap.TreeExplainer(model)
    return _EXPLAINERS[key]


def shap_values(model, features: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Return row/feature contributions and the scalar expected prediction."""
    explainer = _explainer(model)
    values = np.asarray(explainer.shap_values(features), dtype=float)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]
    if values.ndim == 1:
        values = values.reshape(1, -1)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    return values, base_value


def _reason(base_value: float, prediction: float, names: list[str], values: np.ndarray) -> str:
    clauses = []
    for name, contribution in zip(names, values):
        direction = "raised" if contribution >= 0 else "lowered"
        clauses.append(
            f"{feature_label(name).capitalize()} {direction} it by "
            f"{abs(contribution):,.0f} L"
        )
    details = "; ".join(clauses)
    return (
        f"The model starts from its average prediction of {base_value:,.0f} L. "
        f"{details}. The resulting forecast is {prediction:,.0f} L."
    )


def explain_feature_matrix(
    model,
    features: pd.DataFrame,
    predictions: np.ndarray | None = None,
    *,
    top_k: int = 3,
) -> pd.DataFrame:
    """Create compact local SHAP explanations for several prediction rows."""
    values, base_value = shap_values(model, features)
    if predictions is None:
        predictions = np.asarray(model.predict(features), dtype=float)
    else:
        predictions = np.asarray(predictions, dtype=float)

    records = []
    feature_names = list(features.columns)
    for row_number, row_values in enumerate(values):
        order = np.argsort(np.abs(row_values))[::-1][:top_k]
        names = [feature_names[index] for index in order]
        contributions = row_values[order]
        factors = "; ".join(
            f"{feature_label(name)} ({contribution:+,.0f} L)"
            for name, contribution in zip(names, contributions)
        )
        record = {
            "xai_base_value": base_value,
            "xai_top_factors": factors,
            "xai_reason": _reason(
                base_value, float(predictions[row_number]), names, contributions
            ),
        }
        for rank, (name, contribution) in enumerate(zip(names, contributions), 1):
            record[f"xai_feature_{rank}"] = name
            record[f"xai_contribution_{rank}"] = float(contribution)
        records.append(record)
    return pd.DataFrame(records, index=features.index)


def explain_one(model, features: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Return a summary and a full contribution table for one prediction."""
    if len(features) != 1:
        raise ValueError("explain_one expects exactly one feature row.")
    prediction = float(model.predict(features)[0])
    values, base_value = shap_values(model, features)
    row_values = values[0]
    order = np.argsort(np.abs(row_values))[::-1]
    names = [str(features.columns[index]) for index in order]
    contributions = row_values[order]
    summary_frame = explain_feature_matrix(
        model, features, np.array([prediction]), top_k=3
    )
    summary = summary_frame.iloc[0].to_dict()
    summary["prediction"] = prediction
    summary["reconstructed_prediction"] = base_value + float(row_values.sum())

    contribution_table = pd.DataFrame(
        {
            "feature": names,
            "meaning": [feature_label(name) for name in names],
            "feature_value": [features.iloc[0, index] for index in order],
            "shap_contribution_liters": contributions,
            "effect": np.where(contributions >= 0, "raises forecast", "lowers forecast"),
        }
    )
    return summary, contribution_table
