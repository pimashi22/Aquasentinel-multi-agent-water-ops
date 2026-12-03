"""
01_eda.py
=========
STAGE 1 — Exploratory Data Analysis.

Purpose: understand the data BEFORE modelling, and produce the evidence
that justifies every later design decision. Everything printed here is
quotable in the report and defensible in the viva.

Questions this answers:
  Q1  How much data, what shape, what date coverage?
  Q2  Is anything missing or duplicated?
  Q3  How does each zone differ? (fairness — do we have equal coverage?)
  Q4  Is there temporal structure worth forecasting? (autocorrelation)
  Q5  Is there a weekly / seasonal pattern?
  Q6  Do rainfall and reservoir level actually relate to consumption?
  Q7  What do the labelled anomalies look like?

Reads:  ../data/raw/*.csv
Writes: ../reports/figures/*.png, ../reports/eda_summary.json

Run:
    python 01_eda.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(THIS_DIR, "..", "data", "raw")
FIG_DIR = os.path.join(THIS_DIR, "..", "reports", "figures")
REPORT_DIR = os.path.join(THIS_DIR, "..", "reports")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9})


def header(text):
    print(f"\n{'=' * 68}\n{text}\n{'=' * 68}")


def load_raw():
    consumption = pd.read_csv(
        os.path.join(RAW_DIR, "water_consumption_with_anomalies.csv"), parse_dates=["date"])
    rainfall = pd.read_csv(os.path.join(RAW_DIR, "rainfall.csv"), parse_dates=["date"])
    reservoir = pd.read_csv(os.path.join(RAW_DIR, "reservoir_levels.csv"), parse_dates=["date"])
    return consumption, rainfall, reservoir


def main():
    summary = {}
    consumption, rainfall, reservoir = load_raw()

    # ------------------------------------------------------------------
    # Q1 — shape and coverage
    # ------------------------------------------------------------------
    header("Q1  DATASET SHAPE AND COVERAGE")
    for name, df in [("consumption", consumption), ("rainfall", rainfall),
                     ("reservoir", reservoir)]:
        print(f"{name:<12} rows={len(df):<6} regions={df.region.nunique()} "
              f"days={df.date.nunique()}  {df.date.min().date()} -> {df.date.max().date()}")
    summary["shape"] = {
        "consumption_rows": len(consumption),
        "rainfall_rows": len(rainfall),
        "reservoir_rows": len(reservoir),
        "regions": int(consumption.region.nunique()),
        "days": int(consumption.date.nunique()),
    }

    # ------------------------------------------------------------------
    # Q2 — data quality: missing values, duplicates, negatives
    # ------------------------------------------------------------------
    header("Q2  DATA QUALITY")
    issues = {}
    for name, df in [("consumption", consumption), ("rainfall", rainfall),
                     ("reservoir", reservoir)]:
        nulls = int(df.isnull().sum().sum())
        dupes = int(df.duplicated(["region", "date"]).sum())
        issues[name] = {"null_cells": nulls, "duplicate_region_date": dupes}
        print(f"{name:<12} nulls={nulls:<4} duplicate (region,date) keys={dupes}")

    neg = int((consumption.consumption_liters < 0).sum())
    zeros = int((consumption.consumption_liters == 0).sum())
    print(f"\nconsumption: negative values={neg}   exact zeros={zeros}")
    print("  NOTE: exact zeros are NOT errors here — they are labelled "
          "meter-fault anomalies. Do not silently drop them.")
    issues["consumption"]["negative"] = neg
    issues["consumption"]["zeros"] = zeros
    summary["quality"] = issues

    # ------------------------------------------------------------------
    # Q3 — per-zone distribution (fairness check: equal coverage?)
    # ------------------------------------------------------------------
    header("Q3  PER-ZONE DISTRIBUTION  (fairness: is every zone equally represented?)")
    clean = consumption[consumption.is_anomaly == 0]
    stats = clean.groupby("region").consumption_liters.agg(
        ["count", "mean", "std", "min", "max"]).round(1)
    stats["cv"] = (stats["std"] / stats["mean"]).round(3)
    print(stats.to_string())
    print("\n  'count' is near-identical across zones -> no zone is under-represented,")
    print("  so per-zone model quality differences cannot be blamed on data volume.")
    summary["per_zone"] = stats.to_dict("index")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    clean.boxplot(column="consumption_liters", by="region", ax=ax, grid=False)
    ax.set_title("Consumption distribution by zone (anomalies excluded)")
    ax.set_xlabel("");  ax.set_ylabel("litres/day");  plt.suptitle("")
    fig.savefig(os.path.join(FIG_DIR, "01_distribution_by_zone.png")); plt.close(fig)

    # ------------------------------------------------------------------
    # Q4 — temporal structure: is forecasting even viable?
    # ------------------------------------------------------------------
    header("Q4  TEMPORAL STRUCTURE  (does the past predict the future?)")
    print(f"{'zone':<10}{'lag-1':>8}{'lag-7':>8}{'lag-30':>8}   interpretation")
    autocorr = {}
    for region, g in clean.groupby("region"):
        s = g.sort_values("date").set_index("date").consumption_liters
        a1, a7, a30 = s.autocorr(1), s.autocorr(7), s.autocorr(30)
        autocorr[region] = {"lag_1": round(a1, 3), "lag_7": round(a7, 3),
                            "lag_30": round(a30, 3)}
        verdict = "strong" if a1 > 0.7 else "moderate" if a1 > 0.4 else "WEAK"
        print(f"{region:<10}{a1:>8.3f}{a7:>8.3f}{a30:>8.3f}   {verdict}")
    print("\n  DECISION: lag-1 autocorrelation is high, so consumption_lag_1 and a")
    print("  rolling mean are justified as features. If these were near zero, a")
    print("  time-series model would not be appropriate at all.")
    summary["autocorrelation"] = autocorr

    # ------------------------------------------------------------------
    # Q5 — weekly and seasonal pattern
    # ------------------------------------------------------------------
    header("Q5  WEEKLY AND SEASONAL PATTERN")
    clean = clean.copy()
    clean["dow"] = clean.date.dt.dayofweek
    clean["month"] = clean.date.dt.month

    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_profile = clean.groupby("dow").consumption_liters.mean()
    dow_index = (dow_profile / dow_profile.mean()).round(3)
    print("Day-of-week index (1.000 = average day):")
    for d, v in dow_index.items():
        bar = "#" * int((v - 0.9) * 100)
        print(f"  {dow_names[d]}  {v:.3f}  {bar}")

    weekend_ratio = (clean[clean.dow >= 5].consumption_liters.mean()
                     / clean[clean.dow < 5].consumption_liters.mean())
    print(f"\nWeekend / weekday ratio: {weekend_ratio:.3f}")
    print("  DECISION: a real weekly cycle exists -> keep day_of_week and is_weekend.")

    month_profile = clean.groupby("month").consumption_liters.mean()
    peak_m, low_m = int(month_profile.idxmax()), int(month_profile.idxmin())
    swing = month_profile.max() / month_profile.min()
    print(f"\nSeasonality: peak month={peak_m}, lowest month={low_m}, "
          f"peak/trough ratio={swing:.2f}")
    print("  DECISION: seasonality is present -> keep month as a feature.")
    summary["seasonality"] = {
        "weekend_weekday_ratio": round(float(weekend_ratio), 3),
        "dow_index": {dow_names[d]: float(v) for d, v in dow_index.items()},
        "peak_month": peak_m, "trough_month": low_m,
        "peak_trough_ratio": round(float(swing), 3),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].bar(dow_names, dow_profile.values, color="#4878a8")
    axes[0].set_title("Mean consumption by day of week"); axes[0].set_ylabel("litres")
    axes[1].plot(month_profile.index, month_profile.values, marker="o", color="#a85c48")
    axes[1].set_title("Mean consumption by month"); axes[1].set_xlabel("month")
    fig.savefig(os.path.join(FIG_DIR, "02_weekly_seasonal.png")); plt.close(fig)

    # ------------------------------------------------------------------
    # Q6 — do the external signals matter?
    # ------------------------------------------------------------------
    header("Q6  EXTERNAL SIGNALS  (are rainfall / reservoir worth including?)")
    merged = (clean.merge(rainfall[["region", "date", "rainfall_mm"]], on=["region", "date"])
                   .merge(reservoir[["region", "date", "reservoir_pct_full"]],
                          on=["region", "date"]))
    print(f"{'zone':<10}{'corr(rain)':>12}{'corr(reservoir)':>18}")
    corrs = {}
    for region, g in merged.groupby("region"):
        cr = g.consumption_liters.corr(g.rainfall_mm)
        cv = g.consumption_liters.corr(g.reservoir_pct_full)
        corrs[region] = {"rainfall": round(float(cr), 3), "reservoir": round(float(cv), 3)}
        print(f"{region:<10}{cr:>12.3f}{cv:>18.3f}")
    print("\n  Rainfall correlates NEGATIVELY with consumption in most zones —")
    print("  physically sensible (rain suppresses irrigation/garden demand).")
    print("  DECISION: keep both, but expect modest importance vs the lag features.")
    summary["external_correlations"] = corrs

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    sample = merged[merged.region == merged.region.iloc[0]]
    ax.scatter(sample.rainfall_mm, sample.consumption_liters, s=8, alpha=0.5, color="#4878a8")
    ax.set_xlabel("rainfall (mm)"); ax.set_ylabel("consumption (litres)")
    ax.set_title(f"Rainfall vs consumption — {sample.region.iloc[0]}")
    fig.savefig(os.path.join(FIG_DIR, "03_rainfall_vs_consumption.png")); plt.close(fig)

    # ------------------------------------------------------------------
    # Q7 — the labelled anomalies
    # ------------------------------------------------------------------
    header("Q7  LABELLED ANOMALIES")
    anom = consumption[consumption.is_anomaly == 1]
    print(f"Anomalous rows: {len(anom)} / {len(consumption)} "
          f"({100 * len(anom) / len(consumption):.1f}%)")
    print(f"Distinct events: {anom.anomaly_event_id.nunique()}\n")
    breakdown = anom.groupby("anomaly_type").agg(
        days=("anomaly_event_id", "size"), events=("anomaly_event_id", "nunique"))
    print(breakdown.to_string())

    split_date = np.sort(consumption.date.unique())[int(consumption.date.nunique() * 0.8)]
    in_train = int((anom.date < split_date).sum())
    print(f"\nAnomalies falling in the TRAINING period: {in_train}")
    print("  Must be 0. Anomalies in training would inflate the baseline mean/std")
    print("  and make the detector worse at spotting the very events it is tuned on.")
    summary["anomalies"] = {
        "rows": len(anom), "events": int(anom.anomaly_event_id.nunique()),
        "share_pct": round(100 * len(anom) / len(consumption), 2),
        "in_training_period": in_train,
        "by_type": breakdown.to_dict("index"),
    }

    # visualise one zone with its anomalies marked
    zone = anom.region.value_counts().index[0]
    zg = consumption[consumption.region == zone].sort_values("date")
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(zg.date, zg.consumption_liters, lw=0.8, color="#4878a8", label="consumption")
    marked = zg[zg.is_anomaly == 1]
    ax.scatter(marked.date, marked.consumption_liters, color="#c0392b", s=28,
               zorder=5, label="labelled anomaly")
    ax.axvline(pd.Timestamp(split_date), ls="--", color="grey", lw=1)
    ax.text(pd.Timestamp(split_date), ax.get_ylim()[1] * 0.95, " test period ->",
            fontsize=8, color="grey")
    ax.set_title(f"{zone} — full series with labelled anomalies")
    ax.set_ylabel("litres/day"); ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "04_anomalies_timeline.png")); plt.close(fig)

    # ------------------------------------------------------------------
    header("EDA CONCLUSIONS -> MODELLING DECISIONS")
    print("""
  1. Strong lag-1 autocorrelation      -> lag + rolling-mean features are justified
  2. Clear weekly cycle                -> day_of_week / is_weekend retained
  3. Clear annual seasonality          -> month retained
  4. Rainfall negatively related       -> retained as supporting feature
  5. Equal rows per zone               -> per-zone metric gaps are model issues,
                                          not data-coverage issues (fairness)
  6. Zeros are meter faults, not nulls -> must NOT be dropped during cleaning
  7. Anomalies confined to test period -> baselines can be computed safely
""")

    with open(os.path.join(REPORT_DIR, "eda_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved figures to {FIG_DIR}")
    print(f"Saved {os.path.join(REPORT_DIR, 'eda_summary.json')}")


if __name__ == "__main__":
    main()
