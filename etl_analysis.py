# etl_analysis.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt  # use matplotlib (no seaborn)
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[0]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PLOTS_DIR = PROCESSED_DIR / "plots"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

# Fallback staged file (transform output)
STAGED_FILE = BASE_DIR / "data" / "staged" / "air_quality_transformed.csv"

# Output files
SUMMARY_CSV = PROCESSED_DIR / "summary_metrics.csv"
CITY_RISK_CSV = PROCESSED_DIR / "city_risk_distribution.csv"
POLLUTION_TRENDS_CSV = PROCESSED_DIR / "pollution_trends.csv"

# Plot files
PM25_HIST_PNG = PLOTS_DIR / "pm25_histogram.png"
RISK_BAR_PNG = PLOTS_DIR / "risk_flags_per_city.png"
PM25_HOURLY_LINE_PNG = PLOTS_DIR / "hourly_pm25_trends.png"
SEVERITY_SCATTER_PNG = PLOTS_DIR / "severity_vs_pm25.png"

TABLE_NAME = os.getenv("SUPABASE_TABLE", "air_quality_data")


def _fetch_from_supabase() -> Optional[pd.DataFrame]:
    """
    Attempt to read from Supabase. Returns DataFrame on success, None on failure.
    """
    if not SUPABASE_URL or not SUPABASE_KEY:
        print("Supabase credentials not set; skipping Supabase read.")
        return None

    try:
        client = create_client(SUPABASE_URL, SUPABASE_KEY)
        # request all rows; careful: large tables may require pagination — assume small for this ETL
        print("🔌 Querying Supabase table for loaded data...")
        resp = client.table(TABLE_NAME).select("*").execute()
        # Different supabase-py versions return different structures.
        data: Optional[List[Dict[str, Any]]] = None
        if hasattr(resp, "data"):
            data = resp.data  # some wrappers
        elif isinstance(resp, dict) and resp.get("data") is not None:
            data = resp.get("data")
        elif isinstance(resp, list):
            # some versions return list directly
            data = resp
        else:
            # try to treat resp as a simple object with possible 'result' attribute
            try:
                data = getattr(resp, "result", None)
            except Exception:
                data = None

        if not data:
            print("⚠️ Supabase returned no data or an unrecognized response. Falling back to CSV if available.")
            return None

        df = pd.DataFrame(data)
        print(f"✅ Fetched {len(df)} rows from Supabase.")
        return df
    except Exception as e:
        print(f"⚠️ Error fetching from Supabase: {e}")
        return None


def _read_local_staged() -> pd.DataFrame:
    if not STAGED_FILE.exists():
        raise FileNotFoundError(f"Staged file not found: {STAGED_FILE}")
    print(f"📄 Reading staged CSV: {STAGED_FILE}")
    df = pd.read_csv(STAGED_FILE, parse_dates=["time"], infer_datetime_format=True)
    return df


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names, types, and fill missing columns so downstream logic is stable.
    Expected columns:
    city, time, pm10, pm2_5, carbon_monoxide, nitrogen_dioxide, sulphur_dioxide, ozone,
    uv_index, AQI_PM2_5 / aqi_category, severity / severity_score, risk_class / risk_flag, hour
    """
    df = df.copy()
    # unify column names
    col_map = {
        "AQI_PM2_5": "aqi_category",
        "AQI_PM2.5": "aqi_category",
        "aqi": "aqi_category",
        "severity": "severity_score",
        "severity_score": "severity_score",
        "risk_class": "risk_flag",
        "risk_flag": "risk_flag",
    }
    df.rename(columns=col_map, inplace=True)

    # ensure time is datetime
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
    else:
        df["time"] = pd.NaT

    # ensure hour column exists
    if "hour" not in df.columns:
        df["hour"] = df["time"].dt.hour

    # ensure numeric pollutant columns exist
    numeric_cols = [
        "pm10",
        "pm2_5",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
        "uv_index",
        "severity_score",
    ]
    for c in numeric_cols:
        if c not in df.columns:
            df[c] = None
        # coerce to numeric
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # ensure text columns
    for t in ["city", "aqi_category", "risk_flag"]:
        if t not in df.columns:
            df[t] = None
        # cast city to str where present
        if t == "city":
            df["city"] = df["city"].astype("string")

    # drop rows which have no pollutant readings at all
    df = df.dropna(axis=0, how="all", subset=["pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone", "uv_index"])

    # reset index
    df = df.reset_index(drop=True)
    return df


def compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute KPIs:
    - City with highest average PM2.5
    - City with the highest average severity_score
    - Percentage of High/Moderate/Low risk hours (global)
    - Hour of day with worst AQI (avg pm2_5)
    """
    kpis: Dict[str, Any] = {}

    # City with highest average PM2.5
    pm25_by_city = df.groupby("city", dropna=True)["pm2_5"].mean().dropna()
    if not pm25_by_city.empty:
        city_max_pm25 = pm25_by_city.idxmax()
        kpis["city_highest_avg_pm2_5"] = city_max_pm25
        kpis["city_highest_avg_pm2_5_value"] = float(pm25_by_city.max())
    else:
        kpis["city_highest_avg_pm2_5"] = None
        kpis["city_highest_avg_pm2_5_value"] = None

    # City with highest severity_score (average)
    sev_by_city = df.groupby("city", dropna=True)["severity_score"].mean().dropna()
    if not sev_by_city.empty:
        city_max_sev = sev_by_city.idxmax()
        kpis["city_highest_avg_severity"] = city_max_sev
        kpis["city_highest_avg_severity_value"] = float(sev_by_city.max())
    else:
        kpis["city_highest_avg_severity"] = None
        kpis["city_highest_avg_severity_value"] = None

    # Percentage of High/Moderate/Low risk hours (global)
    # Normalize risk_flag values (title-case consistency)
    df["risk_flag_norm"] = df["risk_flag"].astype("string").str.strip().str.title().replace({"Nan": None})
    total_hours = len(df)
    if total_hours > 0:
        risk_counts = df["risk_flag_norm"].value_counts(dropna=True)
        def pct(label):
            return float(risk_counts.get(label, 0) / total_hours * 100.0)
        kpis["pct_high_risk_hours"] = pct("High Risk")
        kpis["pct_moderate_risk_hours"] = pct("Moderate Risk")
        kpis["pct_low_risk_hours"] = pct("Low Risk")
    else:
        kpis["pct_high_risk_hours"] = kpis["pct_moderate_risk_hours"] = kpis["pct_low_risk_hours"] = None

    # Hour of day with worst AQI (use average pm2_5 by hour)
    if "hour" in df.columns and not df["hour"].dropna().empty:
        hour_pm25 = df.groupby("hour")["pm2_5"].mean().dropna()
        if not hour_pm25.empty:
            worst_hour = int(hour_pm25.idxmax())
            kpis["worst_aqi_hour_of_day"] = worst_hour
            kpis["worst_aqi_hour_avg_pm2_5"] = float(hour_pm25.max())
        else:
            kpis["worst_aqi_hour_of_day"] = None
            kpis["worst_aqi_hour_avg_pm2_5"] = None
    else:
        kpis["worst_aqi_hour_of_day"] = None
        kpis["worst_aqi_hour_avg_pm2_5"] = None

    return kpis


def city_risk_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each city compute counts and percentages of risk_flag levels.
    Returns a tidy DataFrame: city, risk_flag, count, pct
    """
    df["risk_flag_norm"] = df["risk_flag"].astype("string").str.strip().str.title().replace({"Nan": None})
    # count by city and risk
    counts = df.groupby(["city", "risk_flag_norm"], dropna=False).size().reset_index(name="count")
    # compute city totals for percentage
    totals = df.groupby("city").size().reset_index(name="total_count")
    merged = counts.merge(totals, on="city", how="left")
    merged["pct"] = (merged["count"] / merged["total_count"] * 100).round(2)
    # replace missing risk_flag_norm with 'Unknown'
    merged["risk_flag_norm"] = merged["risk_flag_norm"].fillna("Unknown")
    merged = merged.rename(columns={"risk_flag_norm": "risk_flag"})
    return merged[["city", "risk_flag", "count", "pct"]].sort_values(["city", "risk_flag"])


def build_pollution_trends(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each city keep time, pm2_5, pm10, ozone
    """
    trends = df[["city", "time", "pm2_5", "pm10", "ozone"]].copy()
    # ensure ordering
    trends = trends.sort_values(["city", "time"]).reset_index(drop=True)
    return trends


def save_summary_metrics(kpis: Dict[str, Any], path: Path) -> None:
    # convert dict to single-row CSV (key, value) for easy reading
    summary_df = pd.DataFrame(list(kpis.items()), columns=["metric", "value"])
    summary_df.to_csv(path, index=False)
    print(f"Saved summary metrics to: {path}")


def save_city_risk_dist(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"Saved city risk distribution to: {path}")


def save_pollution_trends(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"Saved pollution trends to: {path}")


def make_plots(df: pd.DataFrame) -> None:
    # 1) Histogram of PM2.5
    plt.figure(figsize=(8, 5))
    pm25 = df["pm2_5"].dropna()
    if pm25.empty:
        print("No pm2_5 data for histogram.")
    else:
        plt.hist(pm25, bins=30)
        plt.xlabel("PM2.5 (µg/m³)")
        plt.ylabel("Frequency")
        plt.title("Histogram of PM2.5")
        plt.tight_layout()
        plt.savefig(PM25_HIST_PNG)
        plt.close()
        print(f"Saved PM2.5 histogram to: {PM25_HIST_PNG}")

    # 2) Bar chart of risk flags per city (stacked counts)
    plt.figure(figsize=(10, 6))
    risk_df = city_risk_distribution(df)
    # pivot for plotting
    pivot = risk_df.pivot(index="city", columns="risk_flag", values="count").fillna(0)
    if pivot.empty:
        print("No risk_flag data for bar chart.")
    else:
        # plot stacked bar manually
        bottom = None
        cities = pivot.index.tolist()
        for col in pivot.columns:
            vals = pivot[col].values
            if bottom is None:
                plt.bar(cities, vals, label=str(col))
                bottom = vals
            else:
                plt.bar(cities, vals, bottom=bottom, label=str(col))
                bottom = bottom + vals
        plt.xlabel("City")
        plt.ylabel("Count of hours")
        plt.title("Risk Flags per City (counts)")
        plt.xticks(rotation=45, ha="right")
        plt.legend(title="Risk Flag")
        plt.tight_layout()
        plt.savefig(RISK_BAR_PNG)
        plt.close()
        print(f"Saved risk flags bar chart to: {RISK_BAR_PNG}")

    # 3) Line chart of hourly PM2.5 trends (average per hour per city)
    plt.figure(figsize=(12, 6))
    # compute hourly average for each city
    if "hour" not in df.columns or df["hour"].isna().all():
        print("No 'hour' column present — cannot make hourly pm2_5 trends.")
    else:
        hourly_avg = df.groupby(["city", "hour"])["pm2_5"].mean().reset_index()
        # plot each city as a line
        for city in hourly_avg["city"].unique():
            dd = hourly_avg[hourly_avg["city"] == city].sort_values("hour")
            plt.plot(dd["hour"], dd["pm2_5"], marker="o", label=str(city))
        plt.xlabel("Hour of day")
        plt.ylabel("Average PM2.5 (µg/m³)")
        plt.title("Hourly PM2.5 Trends by City (average)")
        plt.xticks(range(0, 24))
        plt.legend(loc="best", fontsize="small")
        plt.tight_layout()
        plt.savefig(PM25_HOURLY_LINE_PNG)
        plt.close()
        print(f"Saved hourly PM2.5 trends line chart to: {PM25_HOURLY_LINE_PNG}")

    # 4) Scatter: severity_score vs pm2_5
    plt.figure(figsize=(8, 6))
    scatter_df = df.dropna(subset=["severity_score", "pm2_5"])
    if scatter_df.empty:
        print("No data for severity vs pm2_5 scatter plot.")
    else:
        plt.scatter(scatter_df["pm2_5"], scatter_df["severity_score"])
        plt.xlabel("PM2.5 (µg/m³)")
        plt.ylabel("Severity Score")
        plt.title("Severity Score vs PM2.5")
        plt.tight_layout()
        plt.savefig(SEVERITY_SCATTER_PNG)
        plt.close()
        print(f"Saved severity vs PM2.5 scatter to: {SEVERITY_SCATTER_PNG}")


def main():
    # 1) Read data (prefer Supabase)
    df = _fetch_from_supabase()
    if df is None:
        df = _read_local_staged()

    # 2) Normalize
    df = _normalize_df(df)

    if df.empty:
        print("No data available after normalization. Exiting.")
        return

    # 3) Compute KPIs
    kpis = compute_kpis(df)
    save_summary_metrics(kpis, SUMMARY_CSV)

    # 4) City risk distribution
    city_risk_df = city_risk_distribution(df)
    save_city_risk_dist(city_risk_df, CITY_RISK_CSV)

    # 5) Pollution trends
    trends_df = build_pollution_trends(df)
    save_pollution_trends(trends_df, POLLUTION_TRENDS_CSV)

    # 6) Visualizations
    make_plots(df)

    print("✅ ETL analysis complete.")


if __name__ == "__main__":
    main()
