"""
generate_dataset.py
-------------------
Generates the synthetic water-management dataset used by the Analysis Agent
(Person B) of the Agentic Water Management System.

WHY THIS EXISTS
---------------
The original mock CSVs were statistically flat: lag-1 autocorrelation was
only 0.16-0.58, weekends looked identical to weekdays, and there were no
labelled anomalies. That bounded forecasting accuracy at R2 ~ 0.11 and made
anomaly-detection accuracy impossible to measure.

This generator produces data with *documented* structure, so both tasks can
be evaluated honestly:

  1. FORECASTING signal
     - weekly cycle        (weekends higher: household/garden use)
     - annual seasonality  (summer peak, winter trough)
     - AR(1) persistence   (yesterday influences today)
     - rainfall response   (rain suppresses irrigation demand, with lag)
     - slow upward trend   (population growth)

  2. ANOMALY labels
     - four anomaly types injected ONLY into the final 20% of dates
       (the test period), so the training baselines stay clean
     - every injected row is labelled in `is_anomaly` / `anomaly_type`

All parameters are constants below so the report can state exactly how the
data was produced. Seed is fixed for reproducibility.

Run:
    python generate_dataset.py
"""

import os
import json
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
START_DATE = "2023-01-01"
N_DAYS = 365                      # full year -> model can learn seasonality
TEST_FRACTION = 0.2               # anomalies land only in this final slice

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")
# The manifest and metadata are DOCUMENTATION, not input data. They live in
# reports/ so that the raw folder contains only files the pipeline should read
# — otherwise the preprocessor's filename matching can pick one up by mistake.
META_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")

# Per-region profile. base_liters keeps continuity with the original file's
# regional means so nothing downstream is surprised by the scale.
REGIONS = {
    #  region:   base_liters, reservoir_name,   weekend_lift, rain_sensitivity, wet_season_peak_month
    "Central": dict(base=9300,  reservoir="Flathead Lake",  weekend=0.14, rain_sens=0.9, wet_peak=11),
    "East":    dict(base=13900, reservoir="Lake Mohave",    weekend=0.10, rain_sens=0.6, wet_peak=5),
    "North":   dict(base=11900, reservoir="Fort Peck Lake",  weekend=0.12, rain_sens=1.2, wet_peak=4),
    "South":   dict(base=7750,  reservoir="Lake Powell",     weekend=0.16, rain_sens=1.5, wet_peak=10),
    "West":    dict(base=14560, reservoir="Lake Mead",       weekend=0.09, rain_sens=0.7, wet_peak=2),
}

# Signal strengths (documented in the report)
SEASONAL_AMPLITUDE = 0.18     # +/-18% swing between summer peak and winter trough
SEASONAL_PEAK_DOY = 196       # ~mid-July, northern-hemisphere summer peak
AR1_PHI = 0.55                # yesterday's deviation carries into today
NOISE_SD = 0.045              # 4.5% irreducible noise -> caps achievable R2 ~0.85
ANNUAL_GROWTH = 0.03          # 3% per year population growth

# Anomaly injection plan: (type, count, description)
ANOMALY_PLAN = [
    ("burst_pipe",  4),   # single-day spike, x2.2-x3.0
    ("supply_cut",  3),   # single-day collapse, x0.25-x0.40
    ("meter_fault", 3),   # sensor reports zero
    ("slow_leak",   2),   # +18% sustained over 7 consecutive days (HARD to catch)
]

rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------------------
# Rainfall — seasonal wet/dry pattern, gamma-distributed daily totals
# ---------------------------------------------------------------------------
def generate_rainfall(dates: pd.DatetimeIndex, cfg: dict) -> np.ndarray:
    doy = dates.dayofyear.values
    # probability of rain peaks in that region's wet season
    wet_peak_doy = (cfg["wet_peak"] - 1) * 30.4 + 15
    seasonal_wetness = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - wet_peak_doy) / 365.25)
    rain_prob = 0.15 + 0.35 * seasonal_wetness

    rains = rng.random(len(dates)) < rain_prob
    amounts = rng.gamma(shape=1.6, scale=4.5, size=len(dates))
    rainfall = np.where(rains, amounts, 0.0)
    return np.round(rainfall, 1)


# ---------------------------------------------------------------------------
# Consumption — the signal the forecasting model must learn
# ---------------------------------------------------------------------------
def generate_consumption(dates: pd.DatetimeIndex, cfg: dict, rainfall: np.ndarray) -> np.ndarray:
    n = len(dates)
    doy = dates.dayofyear.values
    dow = dates.dayofweek.values

    # 1. annual seasonality (summer peak)
    seasonal = 1.0 + SEASONAL_AMPLITUDE * np.cos(2 * np.pi * (doy - SEASONAL_PEAK_DOY) / 365.25)

    # 2. weekly cycle — weekends higher (people at home, gardens, washing)
    weekly = np.where(dow >= 5, 1.0 + cfg["weekend"], 1.0)
    weekly = np.where(dow == 4, 1.0 + cfg["weekend"] * 0.35, weekly)   # Friday partial lift

    # 3. slow growth trend
    trend = 1.0 + ANNUAL_GROWTH * (np.arange(n) / 365.25)

    # 4. rainfall suppression — rain today and yesterday reduce irrigation demand.
    #    Saturating (log) so a 40mm downpour isn't 4x the effect of 10mm.
    rain_lag1 = np.concatenate([[0.0], rainfall[:-1]])
    rain_effect = 1.0 - cfg["rain_sens"] * 0.032 * (
        np.log1p(rainfall) + 0.6 * np.log1p(rain_lag1)
    )
    rain_effect = np.clip(rain_effect, 0.72, 1.0)

    deterministic = cfg["base"] * seasonal * weekly * trend * rain_effect

    # 5. AR(1) noise — makes yesterday genuinely informative about today
    eps = rng.normal(0, NOISE_SD, n)
    ar = np.zeros(n)
    ar[0] = eps[0]
    for i in range(1, n):
        ar[i] = AR1_PHI * ar[i - 1] + eps[i]

    consumption = deterministic * (1.0 + ar)
    return np.round(np.maximum(consumption, 100.0), 2)


# ---------------------------------------------------------------------------
# Reservoir — physical water balance: rain in, consumption + evaporation out
# ---------------------------------------------------------------------------
def generate_reservoir(dates: pd.DatetimeIndex, cfg: dict,
                       rainfall: np.ndarray, consumption: np.ndarray) -> np.ndarray:
    n = len(dates)
    doy = dates.dayofyear.values
    level = np.zeros(n)
    level[0] = rng.uniform(45, 65)

    # evaporation is higher in summer
    evap = 0.28 * (1.0 + 0.8 * np.cos(2 * np.pi * (doy - SEASONAL_PEAK_DOY) / 365.25))
    draw = consumption / cfg["base"]          # normalised demand pressure

    # Inflow and outflow are scaled so their long-run means roughly cancel;
    # without this the level random-walks straight to the 100% ceiling and
    # carries no information. A weak pull toward TARGET represents operator
    # management (releases when full, restrictions when low).
    TARGET = 55.0
    PULL = 0.015

    for i in range(1, n):
        inflow = 0.40 * rainfall[i - 1]        # yesterday's rain reaches the reservoir
        outflow = 0.75 * draw[i] + evap[i]
        level[i] = level[i - 1] + inflow - outflow + PULL * (TARGET - level[i - 1])
        level[i] = float(np.clip(level[i], 3.0, 100.0))

    return np.round(level, 1)


# ---------------------------------------------------------------------------
# Anomaly injection — test period only, fully labelled
# ---------------------------------------------------------------------------
def inject_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_anomaly"] = 0
    df["anomaly_type"] = "normal"
    df["anomaly_event_id"] = ""

    all_dates = np.sort(df["date"].unique())
    split_idx = int(len(all_dates) * (1 - TEST_FRACTION))
    test_dates = all_dates[split_idx:]

    # keep a margin so a 7-day slow leak fits inside the test window
    eligible = test_dates[2:-8]
    regions = list(REGIONS.keys())

    used = set()   # (region, date) pairs already modified

    def pick_slot(span=1):
        """Find a free (region, start_date) slot with `span` free consecutive days."""
        for _ in range(300):
            region = regions[rng.integers(len(regions))]
            start_i = int(rng.integers(0, len(eligible) - span))
            window = eligible[start_i:start_i + span]
            if all((region, d) not in used for d in window):
                for d in window:
                    used.add((region, d))
                return region, window
        raise RuntimeError("Could not place anomaly — widen the test window.")

    records = []
    event_counter = 0

    for atype, count in ANOMALY_PLAN:
        for _ in range(count):
            event_counter += 1
            event_id = f"EVT{event_counter:03d}"
            span = 7 if atype == "slow_leak" else 1
            region, window = pick_slot(span)

            for d in window:
                mask = (df["region"] == region) & (df["date"] == d)
                original = float(df.loc[mask, "consumption_liters"].iloc[0])

                if atype == "burst_pipe":
                    new_val = original * rng.uniform(2.2, 3.0)
                elif atype == "supply_cut":
                    new_val = original * rng.uniform(0.25, 0.40)
                elif atype == "meter_fault":
                    new_val = 0.0
                elif atype == "slow_leak":
                    new_val = original * 1.18
                else:
                    raise ValueError(atype)

                df.loc[mask, "consumption_liters"] = round(new_val, 2)
                df.loc[mask, "is_anomaly"] = 1
                df.loc[mask, "anomaly_type"] = atype
                df.loc[mask, "anomaly_event_id"] = event_id

                records.append({
                    "event_id": event_id,
                    "region": region,
                    "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                    "anomaly_type": atype,
                    "original_liters": round(original, 2),
                    "injected_liters": round(new_val, 2),
                })

    return df, pd.DataFrame(records).sort_values(["date", "region"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dates = pd.date_range(START_DATE, periods=N_DAYS, freq="D")

    consumption_rows, rainfall_rows, reservoir_rows = [], [], []

    for region, cfg in REGIONS.items():
        rainfall = generate_rainfall(dates, cfg)
        consumption = generate_consumption(dates, cfg, rainfall)
        reservoir = generate_reservoir(dates, cfg, rainfall, consumption)

        consumption_rows.append(pd.DataFrame({
            "region": region,
            "date": dates,
            "consumption_liters": consumption,
        }))
        rainfall_rows.append(pd.DataFrame({
            "date": dates,
            "region": region,
            "reservoir_name": cfg["reservoir"],
            "rainfall_mm": rainfall,
        }))
        reservoir_rows.append(pd.DataFrame({
            "date": dates,
            "region": region,
            "reservoir_name": cfg["reservoir"],
            "reservoir_pct_full": reservoir,
        }))

    consumption_df = pd.concat(consumption_rows, ignore_index=True)
    rainfall_df = pd.concat(rainfall_rows, ignore_index=True)
    reservoir_df = pd.concat(reservoir_rows, ignore_index=True)

    anomaly_df, manifest = inject_anomalies(consumption_df)

    # ---- write files (same schema as the original CSVs: drop-in replacement) ----
    def w(df, name):
        path = os.path.join(OUT_DIR, name)
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        out.to_csv(path, index=False)
        return path

    w(consumption_df, "water_consumption_forecasting.csv")
    w(rainfall_df, "rainfall.csv")
    w(reservoir_df, "reservoir_levels.csv")
    w(anomaly_df, "water_consumption_with_anomalies.csv")
    os.makedirs(META_DIR, exist_ok=True)
    manifest.to_csv(os.path.join(META_DIR, "anomaly_manifest.csv"), index=False)

    meta = {
        "seed": SEED,
        "start_date": START_DATE,
        "n_days": N_DAYS,
        "regions": list(REGIONS.keys()),
        "rows_per_file": len(consumption_df),
        "test_fraction": TEST_FRACTION,
        "signal_parameters": {
            "seasonal_amplitude": SEASONAL_AMPLITUDE,
            "ar1_phi": AR1_PHI,
            "noise_sd": NOISE_SD,
            "annual_growth": ANNUAL_GROWTH,
        },
        "anomaly_plan": {t: c for t, c in ANOMALY_PLAN},
        "anomaly_rows_injected": int(anomaly_df["is_anomaly"].sum()),
        "note": "Anomalies injected only into the final 20% of dates so that "
                "training-set baselines (mean/std per zone) remain uncontaminated.",
    }
    with open(os.path.join(META_DIR, "dataset_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Rows per file: {len(consumption_df)}  ({len(REGIONS)} regions x {N_DAYS} days)")
    print(f"Anomaly rows injected: {anomaly_df['is_anomaly'].sum()}")
    print(f"Anomaly events: {len(ANOMALY_PLAN)} types, {sum(c for _, c in ANOMALY_PLAN)} events")
    print(f"\nWritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
